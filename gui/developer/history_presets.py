# gui/developer/history_presets.py
from __future__ import annotations
import os
import gc
from typing import Optional, Dict, Any, List, Tuple
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QMessageBox, QDialog

from core.log_hub import log_hub
from core.developer_presets import (
    DeveloperPreset, get_builtin_presets, load_user_presets,
    SCOPE_ALL, SCOPE_TONE, SCOPE_COLOR, SCOPE_DETAILS
)
from gui.dialog_presets import SavePresetDialog, PresetManagerDialog
from gui.icons import get_icon
from gui.theme import (
    DOMAIN_AI, OVERLAY_GUIDE, STATUS_INFO, STATUS_WARNING, TEXT_SECONDARY
)


_SPECIAL_HISTORY_TYPES = frozenset({
    "crop",
    "bg_extract",
    "lens_correction",
    "starnet_separation",
    "starless",
    "mask",
    "preset",
})

# Mapeo compacto de claves de estado a (sección, etiqueta legible)
_PARAM_META: Dict[str, Tuple[str, str]] = {
    # Estirado
    "stretch_mode": ("Estirado", "Modo de estirado"),
    "ghs_color_mode": ("Estirado GHS", "Modo de color"),
    "ghs_sp_val": ("Estirado GHS", "Punto simetría"),
    "ghs_d_val": ("Estirado GHS", "Factor D"),
    "ghs_b_val": ("Estirado GHS", "Forma b"),
    "ghs_hp_val": ("Estirado GHS", "Protección luces"),
    "ghs_lp_val": ("Estirado GHS", "Protección sombras"),
    "ghs_bp_val": ("Estirado GHS", "Punto negro"),
    "bp_val": ("Estirado", "Punto negro"),
    "mtf_val": ("Estirado", "MTF"),
    "mtf_hp_val": ("Estirado", "Protección luces"),
    "contrast_val": ("Estirado", "Contraste"),
    "curve_scope_idx": ("Curvas", "Ámbito de curvas"),
    # Balance de blancos y color
    "temp_val": ("Balance", "Temperatura"),
    "tint_val": ("Balance", "Matiz"),
    "sat_sky_val": ("Color", "Saturación cielo"),
    "sat_gnd_val": ("Color", "Saturación suelo"),
    "vibrance_val": ("Color", "Intensidad"),
    "scnr_green_val": ("Color", "SCNR verde"),
    "unpurple_val": ("Color", "Halo púrpura"),
    "dualband_mode": ("Color", "Modo Dual-Band"),
    "dualband_oiii_boost": ("Color", "Realce OIII"),
    "unclip_stars_val": ("Color", "Recuperar estrellas"),
    "pcc_kr": ("Calibración PCC", "Ganancia R"),
    "pcc_kb": ("Calibración PCC", "Ganancia B"),
    # Polución lumínica
    "lp_val": ("Polución lumínica", "Reducción"),
    "lp_cx": ("Polución lumínica", "Centro X"),
    "lp_cy": ("Polución lumínica", "Centro Y"),
    "lp_w": ("Polución lumínica", "Ancho"),
    "lp_h": ("Polución lumínica", "Alto"),
    "lp_tint_idx": ("Polución lumínica", "Tinte"),
    "lp_custom_tint": ("Polución lumínica", "Color personalizado"),
    "lp_tint_strength": ("Polución lumínica", "Intensidad tinte"),
    "lp_mode_idx": ("Polución lumínica", "Modo"),
    "lp_legacy_1d": ("Polución lumínica", "Modo 1D"),
    "bg_model_idx": ("Fondo", "Modelo gradiente"),
    "rbf_mode_idx": ("Fondo", "Modo RBF"),
    "rbf_box_size": ("Fondo", "Tamaño muestra"),
    # Deconvolución
    "deconv_iterations": ("Deconvolución", "Iteraciones"),
    "deconv_fwhm": ("Deconvolución", "FWHM"),
    "deconv_deringing": ("Deconvolución", "Anti-anillos"),
    "deconv_damping": ("Deconvolución", "Amortiguación"),
    "deconv_aspect": ("Deconvolución", "Aspecto PSF"),
    "deconv_angle": ("Deconvolución", "Ángulo PSF"),
    "deconv_model_idx": ("Deconvolución", "Modelo PSF"),
    "deconv_scope_idx": ("Deconvolución", "Ámbito"),
    "deconv_luma_only": ("Deconvolución", "Solo luminancia"),
    # Enfoque y detalles
    "sharp_amount": ("Enfoque", "Cantidad"),
    "sharp_radius": ("Enfoque", "Radio"),
    "sharp_detail": ("Enfoque", "Detalle"),
    "sharp_masking": ("Enfoque", "Enmascarado"),
    "sharp_scope_idx": ("Enfoque", "Ámbito"),
    "sharp_mask_preview": ("Enfoque", "Vista máscara"),
    "clarity_log_val": ("Enfoque", "Claridad"),
    "texture_log_val": ("Enfoque", "Textura"),
    # StarNet y efectos
    "layer_idx": ("StarNet", "Capa visible"),
    "stars_val": ("Estrellas", "Presencia"),
    "contrast_starless_val": ("Fondo nebular", "Contraste"),
    "texture_clarity_val": ("Fondo nebular", "Claridad"),
    "dehaze_val": ("Fondo nebular", "Neblina"),
    "ond_est_val": ("Detalles", "Estructura wavelet"),
    "ond_bg_val": ("Detalles", "Fondo wavelet"),
    "denoise_val": ("Ruido", "Luminancia"),
    "denoise_color_val": ("Ruido", "Crominancia"),
    "denoise_mask_val": ("Ruido", "Protección"),
    "banding_val": ("Ruido", "Banding"),
    "banding_dir_idx": ("Ruido", "Dirección banding"),
    "orton_strength": ("Efecto Orton", "Intensidad"),
    "orton_radius": ("Efecto Orton", "Radio"),
    "orton_threshold": ("Efecto Orton", "Umbral"),
    "orton_tint_idx": ("Efecto Orton", "Tinte"),
    "orton_mode_idx": ("Efecto Orton", "Fusión"),
    "star_diff_strength": ("Difusión estelar", "Intensidad"),
    "star_diff_radius": ("Difusión estelar", "Radio"),
    "star_diff_threshold": ("Difusión estelar", "Umbral"),
    "star_diff_color": ("Difusión estelar", "Color"),
    "star_diff_mode_idx": ("Difusión estelar", "Fusión"),
    "bloom_strength": ("Óptica física", "Resplandor"),
    "halation_strength": ("Óptica física", "Halación"),
    "diffusion_strength": ("Óptica física", "Difusión"),
    "optical_fx_radius": ("Óptica física", "Radio óptico"),
    "optical_fx_threshold": ("Óptica física", "Umbral luces"),
    "halation_warmth": ("Óptica física", "Calidez halación"),
    "optical_fx_scope_idx": ("Óptica física", "Ámbito"),
    # Suelo / Paisaje
    "gnd_ev_val": ("Suelo", "Exposición"),
    "gnd_sh_val": ("Suelo", "Sombras"),
    "gnd_bp_val": ("Suelo", "Punto negro"),
    "gnd_dn_val": ("Suelo", "Reducción ruido"),
    "gnd_antihalo_val": ("Suelo", "Anti-halo"),
    "gnd_edge_shift_val": ("Suelo", "Desplazamiento borde"),
    "gnd_feather_val": ("Suelo", "Suavizado"),
    # Polvo del sensor
    "dust_sensitivity": ("Polvo", "Sensibilidad"),
    "dust_mode": ("Polvo", "Modo corrección"),
}

_LAYER_ATTR_LABELS: Dict[str, str] = {
    "enabled": "visibilidad",
    "inverted": "invertir máscara",
    "opacity": "opacidad",
    "blend_mode": "modo de fusión",
    "exposure": "exposición",
    "contrast": "contraste",
    "highlights": "altas luces",
    "shadows": "sombras",
    "whites": "blancos",
    "blacks": "negros",
    "temp": "temperatura",
    "tint": "matiz",
    "saturation": "saturación",
    "vibrance": "intensidad",
    "texture_clarity": "claridad",
    "dehaze": "neblina",
    "sharp_amount": "enfoque",
    "denoise_strength": "ruido",
    "feather": "suavizado",
    "luma_min": "luma mín.",
    "luma_max": "luma máx.",
    "color_hue": "tono",
    "color_tolerance": "tolerancia",
    "color_min_sat": "sat. mínima",
    "linear_midpoint": "punto medio",
    "linear_span_b": "extensión",
    "radial_feather": "calado radial",
    "offset_x": "posición",
    "offset_y": "posición",
    "scale_x": "escala",
    "scale_y": "escala",
    "scale": "escala",
    "angle": "rotación",
}


class HistoryPresetsController:
    """Mixin que gestiona el historial Undo/Redo, serialización de estado y presets de revelado."""

    def __init__(self, tab):
        self.tab = tab
    MAX_UNDO_STEPS = 50
    MAX_UNDO_RAM_BYTES = 1536 * 1024 * 1024  # 1.5 GB de presupuesto para snapshots pesados
    UNDO_MIN_SPILL_BYTES = 4 * 1024 * 1024   # Volcar arrays >= 4 MB con LZ4 al exceder RAM

    def _get_undo_spill_store(self):
        store = getattr(self.tab, "_undo_spill_store", None)
        if store is None:
            from core.buffer_cache import SpillArrayStore
            store = SpillArrayStore()
            self.tab._undo_spill_store = store
        return store

    def _clear_undo_spills(self) -> None:
        store = getattr(self.tab, "_undo_spill_store", None)
        if store is not None:
            store.clear()

    def _close_undo_spill_store(self) -> None:
        store = getattr(self.tab, "_undo_spill_store", None)
        if store is not None:
            store.close()
            self.tab._undo_spill_store = None

    @staticmethod
    def _collect_spill_ids(obj, out: set) -> None:
        from core.buffer_cache import SpillToken
        if isinstance(obj, SpillToken):
            out.add(obj.slot_id)
        elif isinstance(obj, dict):
            for v in obj.values():
                HistoryPresetsController._collect_spill_ids(v, out)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                HistoryPresetsController._collect_spill_ids(v, out)

    def _gc_orphan_undo_spills(self) -> None:
        store = getattr(self.tab, "_undo_spill_store", None)
        if store is None or len(store) == 0:
            return
        live_ids: set[int] = set()
        self._collect_spill_ids(getattr(self.tab, "undo_stack", ()), live_ids)
        self._collect_spill_ids(getattr(self.tab, "redo_stack", ()), live_ids)
        store.retain_only(live_ids)

    def _spill_history_entry(self, entry: Any) -> int:
        """Vuelca a disco LZ4 los arrays pesados de un snapshot de historial. Devuelve bytes liberados."""
        if not isinstance(entry, dict):
            return 0
        min_bytes = int(getattr(self.tab, "UNDO_MIN_SPILL_BYTES", 4 * 1024 * 1024))
        live_ptrs = {
            id(getattr(self.tab, attr, None))
            for attr in (
                "image_32bit",
                "image_starless",
                "raw_linear_starless",
                "image_stars",
                "current_mask",
                "_cache_starless_ai",
                "_cache_ground_ai",
            )
            if getattr(self.tab, attr, None) is not None
        }
        store = self._get_undo_spill_store()
        freed = 0
        for key, val in list(entry.items()):
            if isinstance(val, np.ndarray) and val.nbytes >= min_bytes and id(val) not in live_ptrs:
                tok = store.spill(val)
                if tok is not None:
                    entry[key] = tok
                    freed += int(val.nbytes)
        return freed

    def _hydrate_history_entry(self, entry: Any) -> bool:
        """Restaura desde disco LZ4 cualquier SpillToken en un snapshot antes de aplicarlo."""
        if not isinstance(entry, dict):
            return True
        from core.buffer_cache import SpillToken
        store = getattr(self.tab, "_undo_spill_store", None)
        for key, val in list(entry.items()):
            if isinstance(val, SpillToken):
                if store is None:
                    return False
                arr = store.restore(val, delete=True)
                if arr is None:
                    return False
                entry[key] = arr
        return True

    def trim_history_ram(self, target_bytes: int) -> int:
        """Libera RAM del historial volcando snapshots pesados antiguos a disco LZ4 sin perder pasos."""
        if target_bytes <= 0:
            return 0
        freed = 0
        for stack in (getattr(self.tab, "redo_stack", []), getattr(self.tab, "undo_stack", [])):
            for entry in stack:
                if freed >= target_bytes:
                    break
                freed += self._spill_history_entry(entry)
        self._gc_orphan_undo_spills()
        return freed

    @staticmethod
    def _estimate_history_entry_bytes(obj, _seen: Optional[set] = None) -> int:
        """Suma los bytes de los arrays NumPy en una entrada de historial sin doble conteo de referencias compartidas."""
        if _seen is None:
            _seen = set()
        if isinstance(obj, np.ndarray):
            arr_id = id(obj)
            if arr_id in _seen:
                return 0
            _seen.add(arr_id)
            return int(obj.nbytes)
        if isinstance(obj, dict):
            return sum(HistoryPresetsController._estimate_history_entry_bytes(v, _seen) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return sum(HistoryPresetsController._estimate_history_entry_bytes(v, _seen) for v in obj)
        img_data = getattr(obj, "image_data", None)
        if isinstance(img_data, np.ndarray):
            return HistoryPresetsController._estimate_history_entry_bytes(img_data, _seen)
        return 0

    def _trim_history_stacks(self) -> None:
        """Acota undo_stack por pasos y por presupuesto de RAM (prefiriendo spill LZ4 antes de descartar)."""
        max_steps = getattr(self.tab, "MAX_UNDO_STEPS", 50)
        while len(self.tab.undo_stack) > max_steps:
            self.tab.undo_stack.pop(0)

        budget = getattr(self.tab, "MAX_UNDO_RAM_BYTES", 1536 * 1024 * 1024)
        if budget <= 0:
            self._gc_orphan_undo_spills()
            return

        redo_stack = getattr(self.tab, "redo_stack", [])
        seen_ids: set[int] = set()
        undo_sizes = [self._estimate_history_entry_bytes(e, seen_ids) for e in self.tab.undo_stack]
        redo_sizes = [self._estimate_history_entry_bytes(e, seen_ids) for e in redo_stack]
        total_bytes = sum(undo_sizes) + sum(redo_sizes)

        # 1. Preferir volcado a disco LZ4 antes de perder pasos de historial (redo antiguo -> undo antiguo)
        if total_bytes > budget:
            for idx, entry in enumerate(redo_stack):
                if total_bytes <= budget:
                    break
                if redo_sizes[idx] > 0:
                    freed = self._spill_history_entry(entry)
                    if freed > 0:
                        redo_sizes[idx] = max(0, redo_sizes[idx] - freed)
                        total_bytes -= freed

        if total_bytes > budget:
            heavy_undo_indices = [i for i, s in enumerate(undo_sizes) if s > 0]
            # Conservar el snapshot pesado más reciente en RAM para que Ctrl+Z inmediato sea instantáneo
            for idx in heavy_undo_indices[:-1]:
                if total_bytes <= budget:
                    break
                freed = self._spill_history_entry(self.tab.undo_stack[idx])
                if freed > 0:
                    undo_sizes[idx] = max(0, undo_sizes[idx] - freed)
                    total_bytes -= freed

        # 2. Respaldo si el spill está desactivado o el disco lleno: expulsar entradas antiguas
        while total_bytes > budget and redo_stack and any(s > 0 for s in redo_sizes):
            redo_stack.pop(0)
            total_bytes -= redo_sizes.pop(0)

        while total_bytes > budget and sum(1 for s in undo_sizes if s > 0) > 1:
            first_heavy = next(i for i, s in enumerate(undo_sizes) if s > 0)
            for _ in range(first_heavy + 1):
                self.tab.undo_stack.pop(0)
                total_bytes -= undo_sizes.pop(0)

        self._gc_orphan_undo_spills()

    def reset_wb(self):
        """Restablece el balance de blancos delegando en el panel de color."""
        if hasattr(self.tab, 'panel_color_wb') and self.tab.panel_color_wb is not None:
            self.tab.panel_color_wb.reset_wb()

    def reset_saturation(self):
        """Restablece la saturación de cielo y suelo delegando en el panel de color."""
        if hasattr(self.tab, 'panel_color_wb') and self.tab.panel_color_wb is not None:
            self.tab.panel_color_wb.reset_saturation()

    def reset_deconv(self):
        """Restablece los controles de deconvolución delegando en el panel."""
        if hasattr(self.tab, 'panel_deconv') and self.tab.panel_deconv is not None:
            self.tab.panel_deconv.reset_deconv()

        if hasattr(self.tab, 'panel_sharpening') and self.tab.panel_sharpening is not None:
            self.tab.panel_sharpening.reset_sharpening()

    def reset_sharpening(self):
        """Restablece los controles de máscara de enfoque delegando en el panel."""
        if hasattr(self.tab, 'panel_sharpening') and self.tab.panel_sharpening is not None:
            self.tab.panel_sharpening.reset_sharpening()

    def reset_gradients(self):
        """Restablece los controles de contaminación lumínica delegando en el panel."""
        if hasattr(self.tab, 'panel_lp') and self.tab.panel_lp is not None:
            self.tab.panel_lp.reset_gradients()

    def reset_ghs(self):
        """Restablece los parámetros de estirado hiperbólico GHS delegando en el panel."""
        if hasattr(self.tab, 'panel_stretch') and self.tab.panel_stretch is not None:
            self.tab.panel_stretch.reset_ghs()

    def reset_starless_adjustments(self):
        """Restablece las herramientas de ajuste de fondo starless y efectos."""
        if hasattr(self.tab, 'panel_starnet') and self.tab.panel_starnet is not None:
            self.tab.panel_starnet.set_state({
                "texture_clarity_val": 0, "dehaze_val": 0, "ond_est_val": 0, "ond_bg_val": 0,
                "contrast_starless_val": 0, "denoise_val": 0, "denoise_color_val": 50, "denoise_mask_val": 50
            })
        if hasattr(self.tab, 'mask_layers_widget') and self.tab.mask_layers_widget is not None:
            self.tab.mask_layers_widget.set_starless_tone_values(
                0, 0, 0, 0, 0,
                orton_strength=0, orton_radius=40, orton_threshold=5,
                orton_tint_idx=0, orton_mode_idx=0,
                denoise_color=50, denoise_mask=50,
                texture_clarity=0
            )
        if hasattr(self.tab, 'panel_effects') and self.tab.panel_effects is not None:
            self.tab.panel_effects.reset_orton()
            self.tab.panel_effects.reset_star_diff()
            self.tab.panel_effects.reset_optical_fx()
        self.tab.update_stretch_preview()
        self._commit_action()

    def reset_all_parameters(self):
        """Devuelve todos los controles y variables del revelador a su estado neutro original delegando en los paneles."""
        # 1. Delegar reseteo en cada panel modular
        if hasattr(self.tab, 'panel_stretch') and self.tab.panel_stretch is not None:
            self.tab.panel_stretch.reset_sliders()
            
        if hasattr(self.tab, 'panel_lp') and self.tab.panel_lp is not None:
            self.tab.panel_lp.reset_gradients()
            
        if hasattr(self.tab, 'panel_deconv') and self.tab.panel_deconv is not None:
            self.tab.panel_deconv.reset_deconv()

        if hasattr(self.tab, 'panel_sharpening') and self.tab.panel_sharpening is not None:
            self.tab.panel_sharpening.reset_sharpening()
            
        if hasattr(self.tab, 'panel_color_wb') and self.tab.panel_color_wb is not None:
            self.tab.panel_color_wb.reset_all()
            
        if hasattr(self.tab, 'panel_effects') and self.tab.panel_effects is not None:
            self.tab.panel_effects.reset_orton()
            self.tab.panel_effects.reset_star_diff()
            self.tab.panel_effects.reset_optical_fx()

        if hasattr(self.tab, 'panel_starnet') and self.tab.panel_starnet is not None:
            self.tab.panel_starnet.set_state({
                "layer_idx": 0,
                "stars_val": 100,
                "contrast_starless_val": 0,
                "texture_clarity_val": 0,
                "dehaze_val": 0,
                "ond_est_val": 0,
                "ond_bg_val": 0,
                "denoise_val": 0,
                "denoise_color_val": 50,
                "denoise_mask_val": 50
            })
            if hasattr(self.tab.panel_starnet, 'set_ai_denoise_active'):
                self.tab.panel_starnet.set_ai_denoise_active(False)
            
        if hasattr(self.tab, 'panel_ground_sky') and self.tab.panel_ground_sky is not None:
            self.tab.panel_ground_sky.set_state({
                "gnd_ev_val": 0,
                "gnd_sh_val": 0,
                "gnd_bp_val": 0,
                "gnd_dn_val": 0,
                "gnd_antihalo_val": 0,
                "gnd_edge_shift_val": 0,
                "gnd_feather_val": 0,
            })

        # Limpiar variables internas de Suelo y StarNet AI
        self.tab.gnd_ev_val = 0.0
        self.tab.gnd_shadows_val = 0.0
        self.tab.gnd_bp_val = 0.0
        self.tab.gnd_antihalo_val = 0.0
        self.tab.gnd_edge_shift_val = 0
        self.tab.gnd_feather_val = 0
        self.tab.gnd_denoise_val = 0.0
        self.tab.gnd_ai_denoise_enabled = False
        self.tab._cache_ground_ai = None
        if getattr(self.tab, 'ground_ai_denoise_worker', None) and self.tab.ground_ai_denoise_worker.isRunning():
            self.tab.ground_ai_denoise_worker.cancel()
        self.tab.ground_ai_denoise_worker = None

        self.tab.starless_ai_denoise_enabled = False
        self.tab._cache_starless_ai = None
        if getattr(self.tab, 'ai_denoise_worker', None) and self.tab.ai_denoise_worker.isRunning():
            self.tab.ai_denoise_worker.cancel()
        self.tab.ai_denoise_worker = None

        # 2. Resetear curvas y capas
        if hasattr(self.tab, 'curve_widget') and self.tab.curve_widget is not None:
            self.tab.curve_widget.reset_all_curves()
        if hasattr(self.tab, 'combo_curve_scope') and self.tab.combo_curve_scope is not None:
            self.tab.combo_curve_scope.blockSignals(True)
            self.tab.combo_curve_scope.setCurrentIndex(0)
            self.tab.combo_curve_scope.blockSignals(False)

        if hasattr(self.tab, 'mask_layers_widget') and self.tab.mask_layers_widget is not None:
            self.tab.mask_layers_widget.set_state([])
            if hasattr(self.tab.mask_layers_widget, 'set_ground_ai_denoise_active'):
                self.tab.mask_layers_widget.set_ground_ai_denoise_active(False)
            if hasattr(self.tab.mask_layers_widget, 'set_ai_denoise_active'):
                self.tab.mask_layers_widget.set_ai_denoise_active(False)
            if hasattr(self.tab.mask_layers_widget, 'set_ground_tone_values'):
                self.tab.mask_layers_widget.set_ground_tone_values(0, 0, 0, 0)
            if hasattr(self.tab.mask_layers_widget, 'slider_gnd_special_dn'):
                self.tab.mask_layers_widget.slider_gnd_special_dn.setValue(0)
            if hasattr(self.tab.mask_layers_widget, 'slider_sl_denoise'):
                self.tab.mask_layers_widget.slider_sl_denoise.setValue(0)

        # 2b. Resetear panel y marcas de polvo del sensor
        if getattr(self.tab, 'panel_dust', None) is not None:
            self.tab.panel_dust.set_state({
                "dust_sensitivity": 50,
                "dust_mode": "heal",
                "dust_visualize": False,
                "dust_visualize_threshold": 50,
            })
            if hasattr(self.tab.panel_dust, 'btn_manual_spot'):
                self.tab.panel_dust.btn_manual_spot.blockSignals(True)
                self.tab.panel_dust.btn_manual_spot.setChecked(False)
                self.tab.panel_dust.btn_manual_spot.blockSignals(False)
            if hasattr(self.tab.panel_dust, 'btn_inpaint_brush'):
                self.tab.panel_dust.btn_inpaint_brush.blockSignals(True)
                self.tab.panel_dust.btn_inpaint_brush.setChecked(False)
                self.tab.panel_dust.btn_inpaint_brush.blockSignals(False)
            self.tab.panel_dust.update_spot_count(0, 0)
        if getattr(self.tab, 'developer_state', None) is not None:
            self.tab.developer_state.dust_spots = []
            self.tab.developer_state.inpaint_strokes = []
            self.tab.developer_state.dust_sensitivity = 50
            self.tab.developer_state.dust_mode = "heal"
            self.tab.developer_state.dust_visualize = False
            self.tab.developer_state.dust_visualize_threshold = 50

        # 3. Restablecer zoom e invalidar cachés
        self.tab.is_zoomed_100 = False
        self.tab.zoom_rel_coords = (0.5, 0.5)
        self.tab._zoom_crop_rect = None
        if hasattr(self.tab, 'canvas') and self.tab.canvas is not None:
            self.tab.canvas.is_zoomed = False
            self.tab.canvas.set_external_crop(None, None)
            self.tab.canvas.reset_crop_rect()
            if self.tab.canvas.crop_mode:
                self.tab.canvas.set_crop_mode(False)
            self.tab.canvas.set_layer_brush_enabled(False)
            self.tab.canvas.set_active_layer_mask(None)
            self.tab.canvas.set_dust_spot_mode(False)
            self.tab.canvas.set_dust_spots([])
            if hasattr(self.tab.canvas, 'set_inpaint_brush_mode'):
                self.tab.canvas.set_inpaint_brush_mode(False)
                self.tab.canvas.set_inpaint_strokes([])

        if hasattr(self.tab, 'sec_presets') and self.tab.sec_presets is not None:
            self.tab.sec_presets.set_status_badge("")

        self.tab._invalidate_pipeline_caches()

        if hasattr(self.tab, '_update_mask_status_ui'):
            self.tab._update_mask_status_ui()
            
    def clear_session(self):
        """Descarga por completo la sesión del revelador y fuerza recolección de memoria."""
        self.tab.image_32bit = None
        self.reset_all_parameters()
        self.tab.image_starless = None
        self.tab.raw_linear_starless = None
        self.tab.starless_is_stretched = False
        self.tab.image_stars = None

        self.tab.preview_proxy = None
        self.tab.draft_proxy = None
        self.tab.proxy_starless = None
        self.tab.draft_starless = None
        self.tab.proxy_stars = None
        self.tab.draft_stars = None
        self.tab.proxy_mask = None
        self.tab.draft_mask = None

        self.tab.current_mask = None
        self.tab.active_filepath = None
        self.tab.current_project_path: Optional[str] = None
        self.tab._is_dirty: bool = False
        self.tab._cache_ground_ai = None
        self.tab._cache_starless_ai = None
        self.tab.gnd_ai_denoise_enabled = False
        self.tab.starless_ai_denoise_enabled = False
        self.tab.gnd_denoise_val = 0.0
        self.tab._zoom_crop_rect = None
        self.tab.is_zoomed_100 = False

        if hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.set_state([])

        self.tab.has_custom_snapshot = False
        self.tab.snapshot_before_pixmap = None
        self.tab.initial_bp = 0.0
        self.tab.initial_mtf = 0.1

        if hasattr(self.tab, 'undo_stack'):
            self.tab.undo_stack.clear()
            self.tab.redo_stack.clear()
            self._clear_undo_spills()
            self.tab._last_committed_state = None
            self._update_undo_redo_buttons()

        if hasattr(self.tab, 'canvas') and self.tab.canvas is not None:
            self.tab.canvas.set_native_image_size(None)
            self.tab.canvas.reset_crop_rect()
            self.tab.canvas.set_external_crop(None, None)
            if self.tab.canvas.crop_mode:
                self.tab.canvas.set_crop_mode(False)
            self.tab.canvas.set_layer_brush_enabled(False)
            self.tab.canvas.set_active_layer_mask(None)
            self.tab.canvas.clear_image()
            self.tab.canvas.set_refined_mask(None)
            self.tab.canvas.set_mask_visible(False)
            self.tab.canvas.orig_rgb = None
            self.tab.canvas.base_pixmap = None
            self.tab.canvas.before_pixmap = None
            self.tab.canvas.split_view_enabled = False
            self.tab.canvas.split_orientation = "vertical"
            self.tab.canvas.display_stretched = None
            if hasattr(self.tab.canvas, 'scribble_pixmap') and self.tab.canvas.scribble_pixmap is not None:
                self.tab.canvas.scribble_pixmap.fill(Qt.transparent)
            if hasattr(self.tab.canvas, 'refined_overlay'):
                self.tab.canvas.refined_overlay = None
            self.tab.canvas.update()

        if hasattr(self.tab, 'btn_crop'):
            self.tab.btn_crop.blockSignals(True)
            self.tab.btn_crop.setChecked(False)
            self.tab.btn_crop.blockSignals(False)
        if hasattr(self.tab, 'crop_toolbar'):
            self.tab.crop_toolbar.setVisible(False)

        if hasattr(self.tab, 'btn_split_view'):
            self.tab.btn_split_view.blockSignals(True)
            self.tab.btn_split_view.setChecked(False)
            self.tab.btn_split_view.blockSignals(False)
        self.tab._update_split_orientation_ui()
        if hasattr(self.tab, 'btn_toggle_clipping'):
            self.tab.btn_toggle_clipping.blockSignals(True)
            self.tab.btn_toggle_clipping.setChecked(False)
            self.tab.btn_toggle_clipping.blockSignals(False)
        if hasattr(self.tab, '_reset_auto_stf_ui'):
            self.tab._reset_auto_stf_ui()
        if hasattr(self.tab, 'btn_toggle_zoom'):
            self.tab.btn_toggle_zoom.blockSignals(True)
            self.tab.btn_toggle_zoom.setChecked(False)
            self.tab.btn_toggle_zoom.blockSignals(False)

        self.tab._update_canvas_info_label()
        self._update_project_ui_status()
        log_hub.log("Revelador", "--- Sesión restablecida ---")
        gc.collect()
        
    def _set_starnet_tools_enabled(self, enabled: bool):
        """Habilita o deshabilita individualmente todos los controles que dependen de StarNet."""
        if hasattr(self.tab, "sec_starnet"):
            if enabled:
                self.tab.sec_starnet.set_status_badge("● Separadas", DOMAIN_AI)
            else:
                self.tab.sec_starnet.set_status_badge("")

        from core.i18n import tr
        if hasattr(self.tab, "btn_starnet") and self.tab.btn_starnet is not None:
            if enabled:
                self.tab.btn_starnet.setText(tr("developer.starnet.btn_reseparate", "Volver a separar estrellas (Sobrescribir)"))
                self.tab.btn_starnet.setToolTip("StarNet ya ha sido ejecutado. Pulsa para volver a desacoplar las estrellas con nuevos parámetros.")
            else:
                self.tab.btn_starnet.setText(tr("developer.starnet.btn_separate", "Separar Estrellas con StarNet"))
                self.tab.btn_starnet.setToolTip("Ejecuta StarNet AI para desacoplar estrellas del fondo cósmico.")

        if hasattr(self.tab, "btn_go_to_masks_starnet"):
            self.tab.btn_go_to_masks_starnet.setVisible(enabled)

        if hasattr(self.tab, "lbl_starnet_info"):
            if enabled:
                self.tab.lbl_starnet_info.setText(
                    "Estrellas separadas correctamente.\n"
                    "Las capas 'Fondo Nebular' y 'Estrellas' están activas en el Gestor de Capas (Sección 9). "
                    "Selecciona cada capa allí para regular su presencia estelar, claridad, neblina, contraste y reducción de ruido."
                )
            else:
                self.tab.lbl_starnet_info.setText(
                    "Ejecuta StarNet para desacoplar las estrellas del fondo cósmico.\n"
                    "Se generarán automáticamente las capas 'Fondo Nebular' y 'Estrellas' en el Gestor de Capas (Sección 9), donde podrás ajustar de forma contextual su presencia, claridad, contraste y reducción de ruido."
                )

        if hasattr(self.tab, "container_starnet_tools"):
            self.tab.container_starnet_tools.setEnabled(enabled)

        # Activación forzada de cada control hijo
        controls = [
            getattr(self.tab, "combo_layer", None),
            getattr(self.tab, "slider_stars", None),
            getattr(self.tab, "slider_contrast_starless", None),
            getattr(self.tab, "slider_texture_clarity", None),
            getattr(self.tab, "slider_dehaze", None),
            getattr(self.tab, "slider_ond_est", None),
            getattr(self.tab, "slider_ond_bg", None),
            getattr(self.tab, "slider_denoise", None),
            getattr(self.tab, "slider_denoise_color", None),
            getattr(self.tab, "slider_denoise_mask", None),
        ]
        for ctrl in controls:
            if ctrl is not None:
                ctrl.setEnabled(enabled)

        # Bloqueo de controles de balance de blancos, saturación y estirado al desacoplar capas
        if hasattr(self.tab, "panel_color_wb") and self.tab.panel_color_wb is not None:
            if hasattr(self.tab.panel_color_wb, "sec_wb"):
                self.tab.panel_color_wb.sec_wb.content_area.setEnabled(not enabled)
                self.tab.panel_color_wb.sec_wb.btn_reset.setEnabled(not enabled)
                if enabled:
                    self.tab.panel_color_wb.sec_wb.set_status_badge("Integrado", TEXT_SECONDARY, icon_name="lock")
                else:
                    self.tab.panel_color_wb.sec_wb.set_status_badge("")
            if hasattr(self.tab.panel_color_wb, "sec_color"):
                self.tab.panel_color_wb.sec_color.content_area.setEnabled(not enabled)
                self.tab.panel_color_wb.sec_color.btn_reset.setEnabled(not enabled)
                if enabled:
                    self.tab.panel_color_wb.sec_color.set_status_badge("En capas", TEXT_SECONDARY, icon_name="lock")
                else:
                    self.tab.panel_color_wb.sec_color.set_status_badge("")

        if hasattr(self.tab, "panel_stretch") and self.tab.panel_stretch is not None:
            if hasattr(self.tab.panel_stretch, "sec_stretch"):
                self.tab.panel_stretch.sec_stretch.content_area.setEnabled(not enabled)
                self.tab.panel_stretch.sec_stretch.btn_reset.setEnabled(not enabled)
                if enabled:
                    self.tab.panel_stretch.sec_stretch.set_status_badge("Base fijada", TEXT_SECONDARY, icon_name="lock")
                else:
                    self.tab.panel_stretch.sec_stretch.set_status_badge("")

        # Contaminación lumínica: permanece siempre 100% interactiva
        if hasattr(self.tab, "panel_light_pollution") and self.tab.panel_light_pollution is not None:
            if hasattr(self.tab.panel_light_pollution, "sec_lp"):
                self.tab.panel_light_pollution.sec_lp.content_area.setEnabled(True)
                self.tab.panel_light_pollution.sec_lp.btn_reset.setEnabled(True)

    # -------------------------------------------------------------
    # GESTOR DE HISTORIAL DE DESHACER / REHACER (UNDO / REDO)
    # -------------------------------------------------------------
    def _connect_undo_triggers(self):
        """Conecta los eventos de finalización de interacción para registrar acciones en el historial."""
        
        # 1. Los paneles modulares ya emiten su propia señal action_committed al soltar sliders o editar spinboxes
        # Se conectan aquí junto con interaction_started e interaction_finished para modo borrador 60 FPS:
        panel_press_handlers = (
            (getattr(self.tab, 'panel_stretch', None), self._on_lut_slider_pressed),
            (getattr(self.tab, 'panel_lp', None), self._on_heavy_slider_pressed),
            (getattr(self.tab, 'panel_deconv', None), self._on_deconv_slider_pressed),
            (getattr(self.tab, 'panel_sharpening', None), self._on_heavy_slider_pressed),
            (getattr(self.tab, 'panel_color_wb', None), self._on_heavy_slider_pressed),
            (getattr(self.tab, 'panel_effects', None), self._on_heavy_slider_pressed),
            (getattr(self.tab, 'panel_starnet', None), self._on_heavy_slider_pressed),
            (getattr(self.tab, 'panel_dust', None), self._on_heavy_slider_pressed),
        )
        for panel, on_pressed in panel_press_handlers:
            if panel is not None:
                if hasattr(panel, 'action_committed'):
                    try:
                        panel.action_committed.connect(self._commit_action)
                    except Exception:
                        pass
                if hasattr(panel, 'interaction_started'):
                    try:
                        panel.interaction_started.connect(on_pressed)
                    except Exception:
                        pass
                if hasattr(panel, 'interaction_finished'):
                    try:
                        panel.interaction_finished.connect(self._on_slider_interaction_finished)
                    except Exception:
                        pass

        # 2. Conectar eventos del Gestor de Capas si existen
        if hasattr(self.tab, 'mask_layers_widget'):
            if hasattr(self.tab.mask_layers_widget, 'action_committed'):
                try:
                    self.tab.mask_layers_widget.action_committed.connect(self._commit_action)
                except Exception:
                    pass
            if hasattr(self.tab.mask_layers_widget, 'interaction_started'):
                self.tab.mask_layers_widget.interaction_started.connect(self._on_layer_slider_pressed)
            if hasattr(self.tab.mask_layers_widget, 'interaction_finished'):
                self.tab.mask_layers_widget.interaction_finished.connect(self._on_slider_interaction_finished)

        # 3. Conectar la curva tonal
        if hasattr(self.tab, 'curve_widget'):
            if hasattr(self.tab.curve_widget, 'interactionStarted'):
                self.tab.curve_widget.interactionStarted.connect(self._on_heavy_slider_pressed)
            self.tab.curve_widget.curveCommitted.connect(self._on_control_committed)

    def _on_lut_slider_pressed(self):
        """Activa el modo de visualización directa por LUT 1D (>1000 FPS) para estirado y contraste."""
        if hasattr(self.tab, 'async_pipeline'):
            self.tab.async_pipeline.cancel_pending()
        if getattr(self.tab, 'is_zoomed_100', False) and hasattr(self.tab, 'tile_manager'):
            self.tab.tile_manager.cancel_all()
        self.tab._is_slider_pressed = True
        self.tab._is_scrubbing_heavy_slider = True
        self.tab._is_scrubbing_lut_slider = True
        self.tab._is_scrubbing_layer_slider = False
        self.tab._is_dragging_deconv = False

    def _on_heavy_slider_pressed(self):
        """Activa el modo de proxy borrador ultra-fluido (Draft 60 FPS) durante el arrastre continuo."""
        if hasattr(self.tab, 'async_pipeline'):
            self.tab.async_pipeline.cancel_pending()
        if getattr(self.tab, 'is_zoomed_100', False) and hasattr(self.tab, 'tile_manager'):
            self.tab.tile_manager.cancel_all()
        self.tab._is_slider_pressed = True
        self.tab._is_scrubbing_heavy_slider = True
        self.tab._is_scrubbing_lut_slider = False
        self.tab._is_scrubbing_layer_slider = False
        self.tab._is_dragging_deconv = False

    def _on_layer_slider_pressed(self):
        """Activa el modo de interacción para capas locales, bajando a Draft si hay muchas capas/filtros encima."""
        if hasattr(self.tab, 'async_pipeline'):
            self.tab.async_pipeline.cancel_pending()
        if getattr(self.tab, 'is_zoomed_100', False) and hasattr(self.tab, 'tile_manager'):
            self.tab.tile_manager.cancel_all()
        use_draft = False
        if hasattr(self.tab, 'mask_layers_widget') and self.tab.mask_layers_widget is not None:
            sel = self.tab.mask_layers_widget.get_selected_layer()
            layers = getattr(self.tab.mask_layers_widget, 'layers', [])
            if sel is not None and layers:
                idx = next((i for i, l in enumerate(layers) if l.id == sel.id), 0)
                above = [l for l in layers[:idx] if l.enabled and l.opacity > 1e-4]
                affected = above + [sel]
                has_spatial = any(
                    abs(getattr(l, 'texture_clarity', 0.0)) > 1e-3
                    or getattr(l, 'sharp_amount', 0.0) > 1e-3
                    or (getattr(l, 'refine_edges', False) and getattr(l, 'refine_strength', 0.0) > 1e-4)
                    for l in affected
                )
                use_draft = (len(above) >= 3) or has_spatial
        self.tab._is_slider_pressed = True
        self.tab._is_scrubbing_heavy_slider = use_draft
        self.tab._is_scrubbing_lut_slider = False
        self.tab._is_scrubbing_layer_slider = True
        self.tab._is_dragging_deconv = False
        self.tab._is_dragging_antihalo = False

    def _on_deconv_slider_pressed(self):
        """Activa el modo de arrastre de deconvolución manteniendo fidelidad del filtro de PSF."""
        if hasattr(self.tab, 'async_pipeline'):
            self.tab.async_pipeline.cancel_pending()
        self.tab._is_slider_pressed = True
        self.tab._is_scrubbing_heavy_slider = True
        self.tab._is_scrubbing_lut_slider = False
        self.tab._is_scrubbing_layer_slider = False
        self.tab._is_dragging_deconv = True
        self.tab._is_dragging_antihalo = False

    def _on_slider_interaction_finished(self):
        """Finaliza inmediatamente el renderizado y los histogramas al soltar el ratón y consolida en historial."""
        if hasattr(self.tab, '_refine_timer'):
            self.tab._refine_timer.stop()
        self.tab._is_slider_pressed = False
        self.tab._is_scrubbing_heavy_slider = False
        self.tab._is_scrubbing_lut_slider = False
        self.tab._is_scrubbing_layer_slider = False
        self.tab._is_dragging_deconv = False
        self.tab._is_dragging_antihalo = False
        if getattr(self.tab, 'is_zoomed_100', False) and hasattr(self.tab, 'tile_manager'):
            if hasattr(self.tab, 'async_pipeline'):
                self.tab.async_pipeline.cancel_pending()
            self.tab._deferred_zoom_draft_request = False
            self.tab._request_zoom_100_tiles(emit_incomplete=False, force=True)
        else:
            # Skip duplicate full pass if the latest non-reduced frame already landed.
            already_full = (
                not getattr(self.tab, '_last_preview_was_reduced', True)
                and getattr(self.tab, '_last_full_landed_seq', -1) == getattr(self.tab, '_preview_state_seq', 0)
                and getattr(self.tab, '_last_full_landed_seq', -1) >= 0
            )
            if not already_full:
                self.tab.update_stretch_preview(immediate=True, synchronous=False)
        self._commit_action()

    def _on_control_committed(self):
        """Finaliza inmediatamente el renderizado y consolida en historial tras editar spinboxes o combos."""
        if hasattr(self.tab, '_refine_timer'):
            self.tab._refine_timer.stop()
        self.tab._is_slider_pressed = False
        self.tab._is_scrubbing_heavy_slider = False
        self.tab._is_scrubbing_lut_slider = False
        self.tab._is_scrubbing_layer_slider = False
        self.tab._is_dragging_deconv = False
        self.tab._is_dragging_antihalo = False
        self.tab.update_stretch_preview(immediate=True, synchronous=False)
        self._commit_action()

    def _iter_param_panels(self):
        """Devuelve los paneles paramétricos activos en orden determinista."""
        panels = getattr(self.tab, "_param_panels", None)
        if panels is not None:
            return tuple(p for p in panels if p is not None)
        names = (
            "panel_stretch",
            "panel_lp",
            "panel_deconv",
            "panel_sharpening",
            "panel_color_wb",
            "panel_starnet",
            "panel_ground_sky",
            "panel_dust",
        )
        return tuple(getattr(self.tab, n) for n in names if getattr(self.tab, n, None) is not None)

    def _capture_state(self, include_mask_layers: bool = True) -> dict:
        """Captura una instantánea paramétrica ligera delegando en los paneles modulares."""
        from gui.developer.developer_state import DeveloperState

        state = {}
        for panel in self._iter_param_panels():
            state.update(panel.get_state())
        if getattr(self.tab, 'panel_dust', None) is not None:
            state["dust_spots"] = self.tab.canvas.get_dust_spots() if hasattr(self.tab, 'canvas') else []
            state["inpaint_strokes"] = self.tab.canvas.get_inpaint_strokes() if hasattr(self.tab, 'canvas') and hasattr(self.tab.canvas, 'get_inpaint_strokes') else []
        state["curves"] = self.tab.curve_widget.get_state() if hasattr(self.tab, 'curve_widget') else None
        state["curve_scope_idx"] = self.tab.combo_curve_scope.currentIndex() if hasattr(self.tab, 'combo_curve_scope') else 0
        state["mask_layers"] = self.tab.mask_layers_widget.get_state() if (include_mask_layers and hasattr(self.tab, 'mask_layers_widget')) else None
        state["starless_is_stretched"] = getattr(self.tab, "starless_is_stretched", False)
        state["pipeline_version"] = int(getattr(self.tab, "pipeline_version", 2))
        state["geometry_corrected"] = getattr(self.tab, "_geometry_corrected", False)
        state["lens_profile_name"] = getattr(self.tab, "_lens_profile_name", "")
        self.tab.developer_state = DeveloperState.from_dict(state)
        return state

    def _sync_state_from_panels(self) -> None:
        """Sincroniza `self.developer_state` y los atributos normalizados espejo desde los paneles."""
        st = self._capture_state(include_mask_layers=False)
        ds = self.tab.developer_state

        self.tab.stretch_mode = ds.stretch_mode
        self.tab.ghs_color_mode = ds.ghs_color_mode
        self.tab.bp_val = float(ds.bp_val)
        self.tab.mtf_val = float(ds.mtf_val)
        self.tab.contrast_val = float(ds.contrast_val) / 100.0
        self.tab.ghs_sp_val = float(ds.ghs_sp_val)
        self.tab.ghs_d_val = float(ds.ghs_d_val)
        self.tab.ghs_b_val = float(ds.ghs_b_val)
        self.tab.ghs_hp_val = float(ds.ghs_hp_val)
        self.tab.ghs_lp_val = float(ds.ghs_lp_val)
        self.tab.ghs_bp_val = float(ds.ghs_bp_val)

        if getattr(self.tab, 'panel_lp', None) is not None:
            self.tab.lp_reduction = self.tab.panel_lp.lp_reduction
            self.tab.lp_center_x = self.tab.panel_lp.lp_center_x
            self.tab.lp_center_y = self.tab.panel_lp.lp_center_y
            self.tab.lp_width = self.tab.panel_lp.lp_width
            self.tab.lp_height = self.tab.panel_lp.lp_height
            self.tab.lp_tint_type = self.tab.panel_lp.lp_tint_type
            self.tab.lp_custom_tint = self.tab.panel_lp.lp_custom_tint
            self.tab.lp_tint_strength = self.tab.panel_lp.lp_tint_strength
            self.tab.lp_mode = self.tab.panel_lp.lp_mode
            self.tab.lp_legacy_1d = self.tab.panel_lp.lp_legacy_1d

        if getattr(self.tab, 'panel_deconv', None) is not None:
            self.tab.deconv_iterations = self.tab.panel_deconv.deconv_iterations
            self.tab.deconv_fwhm = self.tab.panel_deconv.deconv_fwhm
            self.tab.deconv_deringing = self.tab.panel_deconv.deconv_deringing
            self.tab.deconv_damping = self.tab.panel_deconv.deconv_damping
            self.tab.deconv_aspect_ratio = self.tab.panel_deconv.deconv_aspect_ratio
            self.tab.deconv_angle_deg = self.tab.panel_deconv.deconv_angle_deg
            self.tab.deconv_model = self.tab.panel_deconv.deconv_model
            self.tab.deconv_scope = self.tab.panel_deconv.deconv_scope
            self.tab.deconv_luma_only = self.tab.panel_deconv.deconv_luma_only

        self.tab.sharp_amount = int(ds.sharp_amount)
        self.tab.sharp_radius = int(ds.sharp_radius)
        self.tab.sharp_detail = int(ds.sharp_detail)
        self.tab.sharp_masking = int(ds.sharp_masking)
        self.tab.sharp_scope_idx = int(ds.sharp_scope_idx)
        self.tab.clarity_log_val = int(ds.clarity_log_val)
        self.tab.texture_log_val = int(ds.texture_log_val)

        if getattr(self.tab, 'panel_color_wb', None) is not None:
            self.tab.temp_val = self.tab.panel_color_wb.temp_val
            self.tab.tint_val = self.tab.panel_color_wb.tint_val
            self.tab.sat_sky_val = self.tab.panel_color_wb.sat_sky_val
            self.tab.sat_gnd_val = self.tab.panel_color_wb.sat_gnd_val
            self.tab.vibrance_val = self.tab.panel_color_wb.vibrance_val
            self.tab.scnr_green_val = getattr(self.tab.panel_color_wb, 'scnr_green_val', 0)
            self.tab.unpurple_val = getattr(self.tab.panel_color_wb, 'unpurple_val', 0)
            self.tab.dualband_mode = getattr(self.tab.panel_color_wb, 'dualband_mode', 'none')
            self.tab.pcc_kr = getattr(self.tab.panel_color_wb, 'pcc_kr', 1.0)
            self.tab.pcc_kb = getattr(self.tab.panel_color_wb, 'pcc_kb', 1.0)

        self.tab.view_layer_mode = int(ds.layer_idx)
        self.tab.star_intensity = float(ds.stars_val) / 100.0
        self.tab.contrast_starless_val = float(ds.contrast_starless_val) / 100.0
        self.tab.texture_clarity_starless_val = float(ds.texture_clarity_val) / 100.0
        self.tab.dehaze_starless_val = float(ds.dehaze_val) / 100.0
        self.tab.multiescala_estructura = float(ds.ond_est_val) / 100.0
        self.tab.multiescala_fondo = float(ds.ond_bg_val) / 100.0
        self.tab.denoise_strength = float(ds.denoise_val) / 100.0
        self.tab.denoise_color_strength = float(ds.denoise_color_val) / 100.0
        self.tab.denoise_masking = float(ds.denoise_mask_val) / 100.0

        if getattr(self.tab, 'panel_effects', None) is not None:
            self.tab.orton_strength = self.tab.panel_effects.orton_strength
            self.tab.orton_radius = self.tab.panel_effects.orton_radius
            self.tab.orton_threshold = self.tab.panel_effects.orton_threshold
            self.tab.orton_tint_type = self.tab.panel_effects.orton_tint_type
            self.tab.orton_mode = self.tab.panel_effects.orton_mode
            self.tab.star_diff_strength = self.tab.panel_effects.star_diff_strength
            self.tab.star_diff_radius = self.tab.panel_effects.star_diff_radius
            self.tab.star_diff_threshold = self.tab.panel_effects.star_diff_threshold
            self.tab.star_diff_color_boost = self.tab.panel_effects.star_diff_color_boost
            self.tab.star_diff_mode = self.tab.panel_effects.star_diff_mode

        self.tab.gnd_ev_val = float(ds.gnd_ev_val) / 100.0
        self.tab.gnd_shadows_val = float(ds.gnd_sh_val) / 100.0
        self.tab.gnd_bp_val = -(float(ds.gnd_bp_val) / 1000.0)
        self.tab.gnd_denoise_val = float(ds.gnd_dn_val) / 100.0
        self.tab.gnd_antihalo_val = float(ds.gnd_antihalo_val) / 100.0
        self.tab.gnd_edge_shift_val = int(ds.gnd_edge_shift_val)
        self.tab.gnd_feather_val = int(ds.gnd_feather_val)
        if hasattr(self.tab, 'mask_layers_widget') and "gnd_dn_val" in st:
            self.tab.mask_layers_widget.set_ground_denoise_value(int(ds.gnd_dn_val))

    def _state_different(self, s1: Optional[dict], s2: Optional[dict]) -> bool:
        """Comprueba si dos instantáneas paramétricas presentan diferencias efectivas."""
        if s1 is None or s2 is None:
            return True
        ignored = ("dust_visualize", "dust_visualize_threshold")
        for k in set(s1.keys()) | set(s2.keys()):
            if k in ignored or k.startswith("_hist_"):
                continue
            v1 = s1.get(k)
            v2 = s2.get(k)
            if k in ("curves", "mask_layers", "dust_spots", "inpaint_strokes"):
                if v1 != v2:
                    return True
            elif isinstance(v1, float) or isinstance(v2, float):
                if abs(float(v1 or 0.0) - float(v2 or 0.0)) > 1e-5:
                    return True
            elif v1 != v2:
                return True
        return False

    @staticmethod
    def _format_param_value(key: str, val: Any) -> str:
        """Formatea de forma breve el valor final para mostrarlo en el historial."""
        if isinstance(val, bool):
            return "Sí" if val else "No"
        if key in ("temp_val", "tint_val") and isinstance(val, (int, float)):
            return f"{val / 1000.0:+.3f}"
        if key == "gnd_ev_val" and isinstance(val, (int, float)):
            return f"{val / 100.0:+.2f} EV"
        if isinstance(val, float):
            return f"{val:.3f}" if abs(val) < 1.0 else f"{val:.2f}"
        return str(val)

    def _describe_mask_layers_diff(self, prev_layers: Any, new_layers: Any) -> Tuple[str, Optional[tuple]]:
        """Describe cambios entre listas de MaskLayer y devuelve (etiqueta, clave_coalescencia)."""
        prev_list = list(prev_layers or [])
        new_list = list(new_layers or [])
        if len(new_list) > len(prev_list):
            added = [l for l in new_list if l.id not in {p.id for p in prev_list}]
            name = added[0].name if added else "Nueva capa"
            return (f"Añadir capa '{name}'", None)
        if len(new_list) < len(prev_list):
            removed = [l for l in prev_list if l.id not in {n.id for n in new_list}]
            name = removed[0].name if removed else "Capa"
            return (f"Eliminar capa '{name}'", None)
        if [l.id for l in prev_list] != [l.id for l in new_list]:
            return ("Reordenar capas", None)

        changed_layers = [(p, n) for p, n in zip(prev_list, new_list) if p != n]
        if len(changed_layers) == 1:
            p_layer, n_layer = changed_layers[0]
            if getattr(p_layer, "brush_mask_version", 0) != getattr(n_layer, "brush_mask_version", 0):
                return (f"Pincel en '{n_layer.name}'", None)
            if (
                getattr(p_layer, "linear_p0", None) != getattr(n_layer, "linear_p0", None)
                or getattr(p_layer, "linear_p1", None) != getattr(n_layer, "linear_p1", None)
                or getattr(p_layer, "radial_center", None) != getattr(n_layer, "radial_center", None)
                or getattr(p_layer, "radial_radius_x", None) != getattr(n_layer, "radial_radius_x", None)
                or getattr(p_layer, "radial_radius_y", None) != getattr(n_layer, "radial_radius_y", None)
                or getattr(p_layer, "radial_angle", None) != getattr(n_layer, "radial_angle", None)
            ):
                return (f"Gradiente en '{n_layer.name}'", None)

            changed_attrs = [
                attr for attr in _LAYER_ATTR_LABELS
                if getattr(p_layer, attr, None) != getattr(n_layer, attr, None)
            ]
            if len(changed_attrs) == 1:
                attr = changed_attrs[0]
                attr_lbl = _LAYER_ATTR_LABELS[attr]
                coalesce = ("layer_attr", n_layer.id, attr) if attr not in ("enabled", "inverted", "blend_mode") else None
                return (f"Capa '{n_layer.name}': {attr_lbl}", coalesce)
            if getattr(p_layer, "curve_points", None) != getattr(n_layer, "curve_points", None):
                return (f"Capa '{n_layer.name}': curva", ("layer_attr", n_layer.id, "curve_points"))
            return (f"Ajuste en capa '{n_layer.name}'", None)

        return ("Ajuste de capas", None)

    def _describe_state_diff(self, prev_state: Optional[dict], new_state: Optional[dict]) -> Tuple[str, Optional[tuple]]:
        """Genera una etiqueta legible de la operación realizada y su clave de coalescencia consecutiva."""
        if not prev_state or not new_state:
            return ("Ajuste", None)

        ignored = ("dust_visualize", "dust_visualize_threshold")
        changed: List[str] = []
        for k in set(prev_state.keys()) | set(new_state.keys()):
            if k in ignored or k.startswith("_hist_"):
                continue
            v1, v2 = prev_state.get(k), new_state.get(k)
            if k in ("curves", "mask_layers", "dust_spots", "inpaint_strokes"):
                if v1 != v2:
                    changed.append(k)
            elif isinstance(v1, float) or isinstance(v2, float):
                if abs(float(v1 or 0.0) - float(v2 or 0.0)) > 1e-5:
                    changed.append(k)
            elif v1 != v2:
                changed.append(k)

        if not changed:
            return ("Ajuste", None)

        if changed == ["mask_layers"]:
            return self._describe_mask_layers_diff(prev_state.get("mask_layers"), new_state.get("mask_layers"))

        if changed == ["curves"]:
            c1 = prev_state.get("curves") or {}
            c2 = new_state.get("curves") or {}
            ch_diff = [m for m in set(c1.keys()) | set(c2.keys()) if c1.get(m) != c2.get(m)]
            if len(ch_diff) == 1:
                ch_name = ch_diff[0].upper()
                return (f"Curva tonal ({ch_name})", ("curves", ch_diff[0]))
            return ("Curva tonal", None)

        if changed == ["dust_spots"]:
            n1 = len(prev_state.get("dust_spots") or [])
            n2 = len(new_state.get("dust_spots") or [])
            if n2 == 0 and n1 > 0:
                return ("Limpiar marcas de polvo", None)
            return (f"Polvo del sensor ({n2})", None)

        if changed == ["inpaint_strokes"]:
            n1 = len(prev_state.get("inpaint_strokes") or [])
            n2 = len(new_state.get("inpaint_strokes") or [])
            if n2 == 0 and n1 > 0:
                return ("Limpiar trazos de inpainting", None)
            return (f"Inpainting libre ({n2})", None)

        if len(changed) == 1:
            k = changed[0]
            meta = _PARAM_META.get(k)
            if meta is not None:
                sec, lbl = meta
                val_str = self._format_param_value(k, new_state.get(k))
                coalesce = ("param", k) if isinstance(new_state.get(k), (int, float)) and not isinstance(new_state.get(k), bool) else None
                return (f"{sec}: {lbl} ({val_str})", coalesce)
            return (f"Ajuste: {k}", None)

        sections = {_PARAM_META[k][0] for k in changed if k in _PARAM_META}
        if len(sections) == 1 and all(k in _PARAM_META for k in changed):
            return (next(iter(sections)), None)
        return ("Ajuste múltiple", None)

    @staticmethod
    def _get_history_entry_label(entry: Optional[dict]) -> str:
        """Devuelve la descripción legible de un elemento de undo_stack o redo_stack."""
        if not isinstance(entry, dict):
            return "Ajuste"
        if entry.get("_hist_label"):
            return str(entry["_hist_label"])
        op_type = entry.get("type")
        if op_type == "crop":
            return "Recorte"
        if op_type == "bg_extract":
            return "Extracción de gradiente"
        if op_type == "lens_correction":
            name = entry.get("lens_profile_name")
            return f"Corrección óptica ({name})" if name else "Corrección óptica"
        if op_type == "starnet_separation":
            return "Separación StarNet"
        if op_type == "starless":
            return "Estirado adaptativo Starless"
        if op_type == "mask":
            return str(entry.get("name") or "Máscara")
        if op_type == "preset":
            pname = entry.get("preset_name") or "Preset"
            return f"Preset: {pname}"
        return "Ajuste"

    def _on_undo_debounce_timeout(self):
        """Pospone la consolidación del historial mientras el usuario mantenga agarrado un slider."""
        if getattr(self.tab, '_is_slider_pressed', False):
            if hasattr(self.tab, '_undo_debounce_timer'):
                self.tab._undo_debounce_timer.start()
            return
        self._commit_action()

    def _commit_action(self, action_label: Optional[str] = None):
        """Registra el cambio actual en la pila de deshacer si difiere del último estado consolidado."""
        if not isinstance(action_label, str):
            action_label = None
        if (
            self.tab._is_undoing_or_redoing
            or getattr(self.tab, '_is_applying_preset', False)
            or getattr(self.tab, '_is_previewing_preset', False)
            or self.tab._last_committed_state is None
        ):
            return
        current = self._capture_state()
        if self._state_different(self.tab._last_committed_state, current):
            if action_label:
                label, coalesce_key = action_label, None
            else:
                label, coalesce_key = self._describe_state_diff(self.tab._last_committed_state, current)

            # Fusionar ajustes consecutivos del mismo parámetro escalar en un solo paso
            top = self.tab.undo_stack[-1] if self.tab.undo_stack else None
            if (
                coalesce_key is not None
                and top is not None
                and top.get("type") in (None, "param")
                and top.get("_hist_key") == coalesce_key
            ):
                if not self._state_different(top, current):
                    self.tab.undo_stack.pop()
                else:
                    top["_hist_label"] = label
            else:
                entry = dict(self.tab._last_committed_state)
                entry["_hist_label"] = label
                if coalesce_key is not None:
                    entry["_hist_key"] = coalesce_key
                self.tab.undo_stack.append(entry)
                self._trim_history_stacks()

            self.tab.redo_stack.clear()
            self.tab._last_committed_state = current
            self._mark_dirty()
            self._update_undo_redo_buttons()

    def undo(self):
        """Deshace el último ajuste paramétrico o recorte realizado (Ctrl+Z)."""
        self._apply_history_step(is_redo=False)

    def redo(self):
        """Rehace el ajuste paramétrico o recorte previamente deshecho (Ctrl+Y / Ctrl+Shift+Z)."""
        self._apply_history_step(is_redo=True)

    def jump_to_history(self, target_index: int) -> None:
        """Salta directamente al índice indicado del historial (0 = estado base, len(undo_stack) = actual)."""
        if self.tab._is_undoing_or_redoing:
            return
        if hasattr(self.tab, '_undo_debounce_timer'):
            self.tab._undo_debounce_timer.stop()
        if hasattr(self.tab, 'async_pipeline'):
            self.tab.async_pipeline.cancel_pending()
        if getattr(self.tab, 'is_zoomed_100', False) and hasattr(self.tab, 'tile_manager'):
            self.tab.tile_manager.cancel_all()

        current_idx = len(self.tab.undo_stack)
        max_idx = current_idx + len(self.tab.redo_stack)
        target_index = max(0, min(int(target_index), max_idx))
        if target_index == current_idx:
            return

        is_redo = target_index > current_idx
        steps = abs(target_index - current_idx)
        src_stack = self.tab.redo_stack if is_redo else self.tab.undo_stack
        dst_stack = self.tab.undo_stack if is_redo else self.tab.redo_stack

        needs_proxy = False
        needs_before_ref = False
        needs_layer_thumbs = False
        target_label = "Estado inicial"

        self.tab._is_undoing_or_redoing = True
        try:
            rem = steps
            while rem > 0 and src_stack:
                top_type = src_stack[-1].get("type")
                if top_type not in _SPECIAL_HISTORY_TYPES:
                    # Coalescer racha de pasos paramétricos consecutivos en un único _restore_state
                    cur_state = dict(self.tab._last_committed_state if self.tab._last_committed_state is not None else self._capture_state())
                    while rem > 0 and src_stack and src_stack[-1].get("type") not in _SPECIAL_HISTORY_TYPES:
                        step_item = src_stack.pop()
                        pushed = dict(cur_state)
                        if "_hist_label" in step_item:
                            pushed["_hist_label"] = step_item["_hist_label"]
                        if "_hist_key" in step_item:
                            pushed["_hist_key"] = step_item["_hist_key"]
                        dst_stack.append(pushed)
                        cur_state = {k: v for k, v in step_item.items() if not k.startswith("_hist_")}
                        if "mask_layers" in cur_state:
                            needs_layer_thumbs = True
                        rem -= 1
                    self._restore_state(cur_state, render_preview=False)
                    self.tab._last_committed_state = self._capture_state()
                else:
                    if top_type in ("crop", "bg_extract", "lens_correction"):
                        needs_proxy = True
                        needs_before_ref = True
                        needs_layer_thumbs = True
                    elif top_type in ("starless", "starnet_separation", "mask"):
                        needs_proxy = True
                        needs_layer_thumbs = True
                    elif top_type == "preset":
                        needs_layer_thumbs = True
                    self._apply_history_step(is_redo=is_redo, defer_render=True, _nested=True)
                    rem -= 1

            if self.tab.undo_stack:
                target_label = self._get_history_entry_label(self.tab.undo_stack[-1])

            self.tab._invalidate_pipeline_caches()
            if needs_proxy:
                self.tab._generate_preview_proxy()
            if needs_before_ref:
                self.tab._generate_before_reference()
                self.tab._update_canvas_info_label()
            if needs_layer_thumbs and hasattr(self.tab, 'mask_layers_widget') and self.tab.mask_layers_widget is not None:
                self.tab.mask_layers_widget.invalidate_layer_thumbnail(None, rebuild_now=True)
                self.tab.mask_layers_widget.update_active_layer_histogram()
                if hasattr(self.tab.mask_layers_widget, '_update_list_and_props_state'):
                    self.tab.mask_layers_widget._update_list_and_props_state()
            if hasattr(self.tab, '_update_mask_status_ui'):
                self.tab._update_mask_status_ui()
            self.tab.update_stretch_preview(immediate=True)
            verb = "↻ Rehacer" if is_redo else "↺ Deshacer"
            self.tab.log_message(f"{verb} ({steps} {'paso' if steps == 1 else 'pasos'}) → {target_label}")
        finally:
            self.tab._is_undoing_or_redoing = False
            self._mark_dirty()
            self._update_undo_redo_buttons()

    def _apply_history_step(self, is_redo: bool, defer_render: bool = False, _nested: bool = False) -> None:
        """Ejecuta un paso de Deshacer (is_redo=False) o Rehacer (is_redo=True)."""
        src_stack = self.tab.redo_stack if is_redo else self.tab.undo_stack
        dst_stack = self.tab.undo_stack if is_redo else self.tab.redo_stack
        if not src_stack or (self.tab._is_undoing_or_redoing and not _nested):
            return

        verb = "↻ Rehacer" if is_redo else "↺ Deshacer"
        rem_label = "pasos por rehacer" if is_redo else "pasos restantes"

        if not _nested:
            self.tab._is_undoing_or_redoing = True
        try:
            target = src_stack.pop()
            if not self._hydrate_history_entry(target):
                if hasattr(self.tab, "log_message"):
                    self.tab.log_message(f"[AVISO] {verb}: no se pudo restaurar snapshot temporal desde disco.")
                return
            op_type = target.get("type")

            if op_type in ("crop", "bg_extract", "lens_correction"):
                dst_stack.append({
                    "type": op_type,
                    "image_32bit": self.tab.image_32bit.copy(),
                    "image_starless": self.tab.image_starless.copy() if self.tab.image_starless is not None else None,
                    "raw_linear_starless": self.tab.raw_linear_starless.copy() if getattr(self.tab, "raw_linear_starless", None) is not None else None,
                    "starless_is_stretched": getattr(self.tab, "starless_is_stretched", False),
                    "image_stars": self.tab.image_stars.copy() if self.tab.image_stars is not None else None,
                    "current_mask": self.tab.current_mask.copy() if self.tab.current_mask is not None else None,
                    "_cache_starless_ai": self.tab._cache_starless_ai.copy() if getattr(self.tab, "_cache_starless_ai", None) is not None else None,
                    "_cache_ground_ai": self.tab._cache_ground_ai.copy() if getattr(self.tab, "_cache_ground_ai", None) is not None else None,
                    "mask_layers": [l.shallow_snapshot() for l in self.tab.mask_layers_widget.layers] if hasattr(self.tab, 'mask_layers_widget') else [],
                    "dust_spots": [dict(s) for s in self.tab.canvas.get_dust_spots()] if hasattr(self.tab, 'canvas') else [],
                    "inpaint_strokes": self.tab.canvas.get_inpaint_strokes() if hasattr(self.tab, 'canvas') and hasattr(self.tab.canvas, 'get_inpaint_strokes') else [],
                    "geometry_corrected": getattr(self.tab, "_geometry_corrected", False),
                    "lens_profile_name": getattr(self.tab, "_lens_profile_name", ""),
                })
                self.tab.image_32bit = target["image_32bit"]
                self.tab.image_starless = target["image_starless"]
                self.tab.raw_linear_starless = target.get("raw_linear_starless")
                self.tab.starless_is_stretched = target.get("starless_is_stretched", False)
                self.tab.image_stars = target["image_stars"]
                self.tab.current_mask = target["current_mask"]
                self.tab._cache_starless_ai = target.get("_cache_starless_ai")
                self.tab._cache_ground_ai = target.get("_cache_ground_ai")
                if "mask_layers" in target and hasattr(self.tab, 'mask_layers_widget'):
                    self.tab.mask_layers_widget.blockSignals(True)
                    self.tab.mask_layers_widget.set_state(target["mask_layers"] or [])
                    self.tab.mask_layers_widget.blockSignals(False)
                    if not defer_render:
                        self.tab.mask_layers_widget.invalidate_layer_thumbnail(None, rebuild_now=True)
                        self.tab.mask_layers_widget.update_active_layer_histogram()
                        if hasattr(self.tab.mask_layers_widget, '_update_list_and_props_state'):
                            self.tab.mask_layers_widget._update_list_and_props_state()

                if "dust_spots" in target and hasattr(self.tab, 'canvas'):
                    self.tab.canvas.set_dust_spots(target["dust_spots"] or [])
                    if hasattr(self.tab, 'developer_state') and self.tab.developer_state is not None:
                        self.tab.developer_state.dust_spots = target["dust_spots"] or []
                if "inpaint_strokes" in target and hasattr(self.tab, 'canvas') and hasattr(self.tab.canvas, 'set_inpaint_strokes'):
                    self.tab.canvas.set_inpaint_strokes(target["inpaint_strokes"] or [])
                    if hasattr(self.tab, 'developer_state') and self.tab.developer_state is not None:
                        self.tab.developer_state.inpaint_strokes = target["inpaint_strokes"] or []
                if ("dust_spots" in target or "inpaint_strokes" in target) and hasattr(self.tab, 'panel_dust') and self.tab.panel_dust is not None:
                    self.tab.panel_dust.update_spot_count(
                        len(target.get("dust_spots") or []),
                        len(target.get("inpaint_strokes") or []),
                    )

                if "geometry_corrected" in target:
                    self.tab._geometry_corrected = bool(target.get("geometry_corrected", False))
                    self.tab._lens_profile_name = str(target.get("lens_profile_name", ""))
                    if hasattr(self.tab, "lens_widget"):
                        self.tab.lens_widget.set_already_corrected(self.tab._geometry_corrected, self.tab._lens_profile_name)

                self.tab.snapshot_before_pixmap = None
                self.tab.has_custom_snapshot = False
                h, w = self.tab.image_32bit.shape[:2]
                self.tab.canvas.set_native_image_size((w, h))
                if self.tab.current_mask is not None:
                    self.tab.canvas.set_refined_mask(self.tab.current_mask, mode="bicolor")
                if not defer_render:
                    self.tab._generate_preview_proxy()
                    self.tab._generate_before_reference()
                    self.tab.update_stretch_preview(immediate=True)
                    self.tab._update_canvas_info_label()
                    self.tab._update_mask_status_ui()
                    if op_type == "bg_extract":
                        op_label = "extracción de gradiente"
                    elif op_type == "lens_correction":
                        op_label = "corrección óptica"
                    else:
                        op_label = "recorte"
                    self.tab.log_message(f"{verb} {op_label}: Restaurada imagen ({w}x{h} px)")

            elif op_type == "starless":
                dst_stack.append({
                    "type": "starless",
                    "image_starless": self.tab.image_starless.copy() if self.tab.image_starless is not None else None,
                    "starless_is_stretched": getattr(self.tab, "starless_is_stretched", False),
                    "_cache_starless_ai": self.tab._cache_starless_ai.copy() if getattr(self.tab, "_cache_starless_ai", None) is not None else None,
                    "starless_ai_denoise_enabled": getattr(self.tab, "starless_ai_denoise_enabled", False),
                    "denoise_strength": getattr(self.tab, "denoise_strength", 0.0),
                    "denoise_slider_val": self.tab.slider_denoise.value() if hasattr(self.tab, 'slider_denoise') else 0,
                })
                self.tab.image_starless = target["image_starless"]
                self.tab.starless_is_stretched = target.get("starless_is_stretched", is_redo)
                self.tab._cache_starless_ai = target.get("_cache_starless_ai")
                self.tab.starless_ai_denoise_enabled = target.get("starless_ai_denoise_enabled", False)
                self.tab.denoise_strength = target.get("denoise_strength", 0.0)
                dn_slider_val = target.get("denoise_slider_val", int(round(self.tab.denoise_strength * 100)))
                if hasattr(self.tab, 'slider_denoise'):
                    self.tab.slider_denoise.setValue(dn_slider_val)
                has_ai = (self.tab._cache_starless_ai is not None) and self.tab.starless_ai_denoise_enabled
                if hasattr(self.tab, 'panel_starnet'):
                    self.tab.panel_starnet.set_ai_denoise_active(has_ai)
                if hasattr(self.tab, 'mask_layers_widget'):
                    self.tab.mask_layers_widget.set_ai_denoise_active(has_ai)
                if not defer_render:
                    self.tab._invalidate_pipeline_caches()
                    self.tab._generate_preview_proxy()
                    if hasattr(self.tab, 'mask_layers_widget'):
                        self.tab.mask_layers_widget.invalidate_layer_thumbnail(None, rebuild_now=True)
                        self.tab.mask_layers_widget.update_active_layer_histogram()
                    self.tab.update_stretch_preview(immediate=True)
                    action_txt = "restaurado" if is_redo else "revertido"
                    self.tab.log_message(f"{verb}: Estirado Adaptativo de Starless {action_txt}")

            elif op_type == "starnet_separation":
                if hasattr(self.tab, '_undo_debounce_timer'):
                    self.tab._undo_debounce_timer.stop()
                dst_stack.append({
                    "type": "starnet_separation",
                    "image_starless": self.tab.image_starless.copy() if self.tab.image_starless is not None else None,
                    "raw_linear_starless": self.tab.raw_linear_starless.copy() if getattr(self.tab, "raw_linear_starless", None) is not None else None,
                    "starless_is_stretched": getattr(self.tab, "starless_is_stretched", False),
                    "image_stars": self.tab.image_stars.copy() if self.tab.image_stars is not None else None,
                    "mask_layers": [l.shallow_snapshot() for l in self.tab.mask_layers_widget.layers] if hasattr(self.tab, 'mask_layers_widget') else [],
                })
                self.tab.image_starless = target["image_starless"]
                self.tab.raw_linear_starless = target.get("raw_linear_starless")
                self.tab.starless_is_stretched = target.get("starless_is_stretched", False)
                self.tab.image_stars = target.get("image_stars")
                if self.tab.image_starless is None:
                    self.tab.proxy_starless = None
                    self.tab.proxy_stars = None
                    self.tab.draft_starless = None
                    self.tab.draft_stars = None
                    self.tab.pyramid_starless = None
                    self.tab.pyramid_stars = None
                has_starnet = self.tab.image_starless is not None
                self._set_starnet_tools_enabled(has_starnet)
                self.tab.combo_layer.setEnabled(has_starnet)
                self.tab.slider_stars.setEnabled(has_starnet)
                if hasattr(self.tab, 'mask_layers_widget'):
                    self.tab.mask_layers_widget.blockSignals(True)
                    saved_layers = target.get("mask_layers", [])
                    if saved_layers:
                        self.tab.mask_layers_widget.set_state(saved_layers)
                    else:
                        self.tab.mask_layers_widget.clear_all_layers()
                        self.tab.mask_layers_widget.ensure_base_layer()
                    self.tab.mask_layers_widget.blockSignals(False)
                    if not defer_render:
                        self.tab.mask_layers_widget.invalidate_layer_thumbnail(None, rebuild_now=True)
                        self.tab.mask_layers_widget.update_active_layer_histogram()
                if not defer_render:
                    self.tab._invalidate_pipeline_caches()
                    self.tab._generate_preview_proxy()
                    self.tab.update_stretch_preview(immediate=True)
                    action_txt = "restaurada" if is_redo else "revertida"
                    self.tab.log_message(f"{verb}: Separación StarNet {action_txt} ({len(src_stack)} {rem_label})")

            elif op_type == "mask":
                dst_stack.append({
                    "type": "mask",
                    "name": target.get("name", "Máscara"),
                    "old_mask": (
                        self.tab.current_mask.copy() if is_redo and self.tab.current_mask is not None
                        else (target.get("old_mask").copy() if (not is_redo and target.get("old_mask") is not None) else None)
                    ),
                    "new_mask": target.get("new_mask").copy() if target.get("new_mask") is not None else None,
                })
                self.tab.current_mask = target.get("new_mask" if is_redo else "old_mask")
                self.tab.canvas.set_refined_mask(self.tab.current_mask)
                if not defer_render:
                    self.tab._generate_preview_proxy()
                    self.tab.update_stretch_preview(immediate=True)
                    self.tab._update_mask_status_ui()
                    action_txt = "restablecido" if is_redo else "revertido"
                    self.tab.log_message(f"{verb}: Cambio de máscara {action_txt}")

            elif op_type == "preset":
                dst_stack.append({
                    "type": "preset",
                    "preset_name": target.get("preset_name", "Preset"),
                    "params": self._capture_state(),
                    "mask": self.tab.current_mask.copy() if self.tab.current_mask is not None else None,
                    "mask_source_name": getattr(self.tab, '_mask_source_name', ""),
                    "badge_text": self.tab.sec_presets.lbl_status.text() if hasattr(self.tab, 'sec_presets') and hasattr(self.tab.sec_presets, 'lbl_status') else "",
                })
                restored_mask = target.get("mask")
                self.tab.current_mask = restored_mask.copy() if restored_mask is not None else None
                self.tab._mask_source_name = target.get("mask_source_name", "")
                self.tab.canvas.set_refined_mask(self.tab.current_mask)
                self.tab.canvas.set_mask_visible(self.tab.current_mask is not None)
                if not defer_render:
                    self.tab._update_mask_status_ui()

                if hasattr(self.tab, 'sec_presets'):
                    badge = target.get("badge_text", "")
                    self.tab.sec_presets.set_status_badge(badge, OVERLAY_GUIDE if badge else "")

                self._restore_state(target.get("params", {}), render_preview=not defer_render)
                if not defer_render:
                    action_txt = "restaurado" if is_redo else "revertido"
                    self.tab.log_message(f"{verb}: Preset '{target.get('preset_name', '')}' {action_txt} ({len(src_stack)} {rem_label})")

            else:
                dst_stack.append(self._capture_state())
                self._restore_state(target, render_preview=not defer_render)
                if not defer_render:
                    self.tab.log_message(f"{verb} aplicado ({len(src_stack)} {rem_label})")

            if hasattr(self.tab, '_undo_debounce_timer'):
                self.tab._undo_debounce_timer.stop()
            self.tab._last_committed_state = self._capture_state()

            if dst_stack:
                if "_hist_label" in target:
                    dst_stack[-1]["_hist_label"] = target["_hist_label"]
                if "_hist_key" in target:
                    dst_stack[-1]["_hist_key"] = target["_hist_key"]
        finally:
            if not _nested:
                self.tab._is_undoing_or_redoing = False
                self._mark_dirty()
                self._update_undo_redo_buttons()

    def _restore_state(self, state: dict, render_preview: bool = True) -> None:
        """Restaura todos los controles al estado paramétrico especificado delegando en los paneles modulares."""
        if not state:
            return

        for panel in self._iter_param_panels():
            panel.set_state(state)

        if getattr(self.tab, 'panel_dust', None) is not None:
            spots = state.get("dust_spots", [])
            strokes = state.get("inpaint_strokes", [])
            if hasattr(self.tab, 'canvas'):
                self.tab.canvas.set_dust_spots(spots)
                if hasattr(self.tab.canvas, 'set_inpaint_strokes'):
                    self.tab.canvas.set_inpaint_strokes(strokes)
            if hasattr(self.tab, 'developer_state') and self.tab.developer_state is not None:
                self.tab.developer_state.inpaint_strokes = strokes
            self.tab.panel_dust.update_spot_count(len(spots), len(strokes))
        if "starless_is_stretched" in state:
            self.tab.starless_is_stretched = bool(state["starless_is_stretched"])
        if "pipeline_version" in state:
            self.tab.pipeline_version = int(state["pipeline_version"])
            if hasattr(self.tab, "mask_layers_widget"):
                self.tab.mask_layers_widget.set_pipeline_version(self.tab.pipeline_version)

        self._sync_state_from_panels()

        if hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.set_ground_tone_values(
                self.tab.slider_gnd_ev.value(),
                self.tab.slider_gnd_sh.value(),
                self.tab.slider_gnd_bp.value(),
                int(round(getattr(self.tab, 'gnd_denoise_val', 0.0) * 100.0)),
                int(round(getattr(self.tab, 'gnd_antihalo_val', 0.0) * 100.0)),
                int(getattr(self.tab, 'gnd_edge_shift_val', 0)),
                int(getattr(self.tab, 'gnd_feather_val', 0)),
            )
            self.tab.mask_layers_widget.set_stars_special_values(
                presence=self.tab.slider_stars.value(),
                diff_strength=self.tab.slider_star_diff.value() if hasattr(self.tab, 'slider_star_diff') else 0,
                diff_radius=self.tab.slider_star_diff_radius.value() if hasattr(self.tab, 'slider_star_diff_radius') else 20,
                diff_threshold=self.tab.slider_star_diff_threshold.value() if hasattr(self.tab, 'slider_star_diff_threshold') else 45,
                diff_color=self.tab.slider_star_diff_color.value() if hasattr(self.tab, 'slider_star_diff_color') else 50,
                diff_mode_idx=self.tab.combo_star_diff_mode.currentIndex() if hasattr(self.tab, 'combo_star_diff_mode') else 0
            )
            self.tab.mask_layers_widget.set_starless_tone_values(
                self.tab.slider_dehaze.value(),
                self.tab.slider_ond_est.value(),
                self.tab.slider_ond_bg.value(),
                self.tab.slider_contrast_starless.value(),
                self.tab.slider_denoise.value(),
                self.tab.slider_orton.value() if hasattr(self.tab, 'slider_orton') else 0,
                self.tab.slider_orton_radius.value() if hasattr(self.tab, 'slider_orton_radius') else 40,
                self.tab.slider_orton_threshold.value() if hasattr(self.tab, 'slider_orton_threshold') else 5,
                self.tab.combo_orton_tint.currentIndex() if hasattr(self.tab, 'combo_orton_tint') else 0,
                self.tab.combo_orton_mode.currentIndex() if hasattr(self.tab, 'combo_orton_mode') else 0,
                denoise_color=getattr(self.tab.panel_starnet, 'slider_denoise_color', None).value() if hasattr(self.tab.panel_starnet, 'slider_denoise_color') else 50,
                denoise_mask=getattr(self.tab.panel_starnet, 'slider_denoise_mask', None).value() if hasattr(self.tab.panel_starnet, 'slider_denoise_mask') else 50,
                texture_clarity=self.tab.slider_texture_clarity.value() if hasattr(self.tab, 'slider_texture_clarity') else 0
            )

        if hasattr(self.tab, 'curve_widget'):
            self.tab.curve_widget.blockSignals(True)
            if "curves" in state and state["curves"] is not None:
                self.tab.curve_widget.set_state(state["curves"])
            else:
                self.tab.curve_widget.reset_all_curves()
            self.tab.curve_widget.blockSignals(False)
        if hasattr(self.tab, 'combo_curve_scope'):
            self.tab.combo_curve_scope.blockSignals(True)
            self.tab.combo_curve_scope.setCurrentIndex(int(state.get("curve_scope_idx", 0)))
            self.tab.combo_curve_scope.blockSignals(False)

        if "mask_layers" in state and hasattr(self.tab, 'mask_layers_widget'):
            # Guardamos la capa que el usuario tiene seleccionada actualmente
            current_layer = self.tab.mask_layers_widget.get_selected_layer()
            current_id = current_layer.id if current_layer else None

            self.tab.mask_layers_widget.blockSignals(True)
            self.tab.mask_layers_widget.set_state(state["mask_layers"] or [])
            self.tab.mask_layers_widget.blockSignals(False)

            # Restauramos la selección a la capa donde estaba el usuario, no a estrellas
            if current_id:
                self.tab.mask_layers_widget.select_layer_by_id(current_id)

            sel_layer = self.tab.mask_layers_widget.get_selected_layer()
            is_opt = bool(sel_layer and getattr(sel_layer, 'supports_layer_mask', False))
            is_mask_target = bool(
                sel_layer and is_opt and getattr(sel_layer, 'active_target', 'image') == "mask" and sel_layer.has_brush_mask
            )
            if sel_layer and getattr(sel_layer, 'is_gradient', False) and sel_layer.enabled and not is_mask_target:
                self.tab.canvas.set_layer_brush_enabled(False)
                self.tab.canvas.set_active_layer_mask(None)
                self.tab.canvas.set_active_gradient_layer(sel_layer)
            elif sel_layer and getattr(sel_layer, 'supports_brush', False) and sel_layer.enabled:
                self.tab.canvas.set_active_gradient_layer(None)
                show_overlay = self.tab.mask_layers_widget.is_mask_preview_active()
                brush_active = (not is_opt) or is_mask_target
                self.tab.canvas.set_layer_brush_enabled(brush_active)
                self.tab.canvas.set_active_layer_mask(
                    sel_layer.brush_tiled if (brush_active and sel_layer.has_brush_mask) else None,
                    show_overlay=show_overlay,
                )
            else:
                self.tab.canvas.set_layer_brush_enabled(False)
                self.tab.canvas.set_active_layer_mask(None)
                self.tab.canvas.set_active_gradient_layer(None)
                if not self.tab.mask_layers_widget.is_mask_preview_active():
                    self.tab.canvas.set_refined_mask(None)
                    self.tab.canvas.set_mask_visible(False)

        if render_preview:
            self.tab.update_stretch_preview(immediate=True)

    def _update_undo_redo_buttons(self):
        """Actualiza la disponibilidad visual, tooltips y el panel de historial."""
        has_undo = len(self.tab.undo_stack) > 0
        has_redo = len(self.tab.redo_stack) > 0
        if hasattr(self.tab, 'btn_undo'):
            self.tab.btn_undo.setEnabled(has_undo)
            if has_undo:
                desc = self._get_history_entry_label(self.tab.undo_stack[-1])
                self.tab.btn_undo.setToolTip(f"Deshacer: {desc} (Ctrl+Z) — {len(self.tab.undo_stack)} pasos en historial")
            else:
                self.tab.btn_undo.setToolTip("Deshacer (Ctrl+Z) — Sin acciones para deshacer")

        if hasattr(self.tab, 'btn_redo'):
            self.tab.btn_redo.setEnabled(has_redo)
            if has_redo:
                desc = self._get_history_entry_label(self.tab.redo_stack[-1])
                self.tab.btn_redo.setToolTip(f"Rehacer: {desc} (Ctrl+Y / Ctrl+Shift+Z) — {len(self.tab.redo_stack)} pasos disponibles")
            else:
                self.tab.btn_redo.setToolTip("Rehacer (Ctrl+Y) — Sin acciones para rehacer")

        self._refresh_history_panel()

    def _refresh_history_panel(self) -> None:
        """Sincroniza el panel colapsable de historial lineal y su badge."""
        if not hasattr(self.tab, 'panel_history') or self.tab.panel_history is None:
            return
        has_img = getattr(self.tab, 'image_32bit', None) is not None
        if not has_img and not self.tab.undo_stack and not self.tab.redo_stack:
            self.tab.panel_history.refresh_entries([], 0)
            if hasattr(self.tab, 'sec_history') and self.tab.sec_history is not None:
                self.tab.sec_history.set_status_badge("")
            return

        current_idx = len(self.tab.undo_stack)
        origin_label = getattr(self.tab, '_history_origin_label', None) or (
            "Proyecto cargado" if getattr(self.tab, 'current_project_path', None) else "Imagen inicial"
        )
        entries: List[Tuple[str, str]] = [
            (origin_label, "current" if current_idx == 0 else "origin")
        ]
        for idx, item in enumerate(self.tab.undo_stack, start=1):
            kind = "current" if idx == current_idx else "past"
            entries.append((self._get_history_entry_label(item), kind))
        for item in reversed(self.tab.redo_stack):
            entries.append((self._get_history_entry_label(item), "future"))

        self.tab.panel_history.refresh_entries(entries, current_idx)
        if hasattr(self.tab, 'sec_history') and self.tab.sec_history is not None:
            total_undo = len(self.tab.undo_stack)
            total_redo = len(self.tab.redo_stack)
            if total_undo == 0 and total_redo == 0:
                self.tab.sec_history.set_status_badge("")
            elif total_redo > 0:
                self.tab.sec_history.set_status_badge(f"{total_undo} / +{total_redo}", TEXT_SECONDARY)
            else:
                self.tab.sec_history.set_status_badge(f"{total_undo} {'paso' if total_undo == 1 else 'pasos'}", TEXT_SECONDARY)

    # -------------------------------------------------------------
    # GESTOR DE PRESETS DE REVELADO (AJUSTES PREESTABLECIDOS)
    # -------------------------------------------------------------
    def apply_preset(
        self,
        preset: DeveloperPreset,
        scope: str = SCOPE_ALL,
        intensity_pct: float = 100.0,
        auto_horizon: bool = True
    ):
        """Aplica los parámetros de un preset a la imagen actual registrando la acción en el historial de Deshacer."""
        if not preset or not preset.params:
            return

        if self.tab.image_32bit is None:
            if hasattr(self.tab, "show_canvas_notice"):
                self.tab.show_canvas_notice("Carga o apila una imagen en el Revelador primero.")
            return

        # Capturamos el estado base y máscara ANTES de cualquier modificación del preset.
        base_state = getattr(self.tab, "_state_before_preset_dialog", None)
        if base_state is None:
            base_state = self.tab._last_committed_state.copy() if self.tab._last_committed_state is not None else self._capture_state()
        else:
            base_state = base_state.copy()

        old_mask = getattr(self.tab, "_mask_before_preset_dialog", None)
        if old_mask is None:
            old_mask = self.tab.current_mask.copy() if self.tab.current_mask is not None else None
        else:
            old_mask = old_mask.copy() if old_mask is not None else None

        old_mask_source = getattr(self.tab, "_mask_source_before_preset_dialog", getattr(self.tab, "_mask_source_name", ""))
        old_badge = getattr(self.tab, "_badge_before_preset_dialog", None)
        if old_badge is None:
            old_badge = self.tab.sec_presets.lbl_status.text() if hasattr(self.tab, 'sec_presets') and hasattr(self.tab.sec_presets, 'lbl_status') else ""

        # 0. Detección automática de horizonte IA ANTES de StarNet++ (para que StarNet cree Paisaje/Suelo)
        effective_scope = scope
        if auto_horizon and getattr(preset, "requires_sky_mask", False) and self.tab.current_mask is None:
            try:
                self.tab.log_message(f"[PRESET] El preset '{preset.name}' requiere separación cielo/suelo. Detectando horizonte con IA...")
                from core.ai_horizon import auto_detect_sky_mask
                mask, method = auto_detect_sky_mask(self.tab.image_32bit)
                if mask is not None:
                    self.tab._apply_loaded_mask(mask, source_desc=f"Auto-Horizonte ({method})")
                    self.tab.canvas.set_mask_visible(False)
                    self.tab._set_mask_overlay_ui_state(False)
                    self.tab.log_message(f"✓ [PRESET] Horizonte auto-detectado con éxito ({method}).")
                    if self.tab.image_starless is not None and hasattr(self.tab, 'mask_layers_widget'):
                        self.tab.mask_layers_widget.blockSignals(True)
                        self.tab.mask_layers_widget.ensure_starnet_layers(has_ground=True)
                        self.tab.mask_layers_widget.blockSignals(False)
                        base_state["mask_layers"] = [l.shallow_snapshot() for l in self.tab.mask_layers_widget.layers]
            except Exception as e:
                self.tab.log_message(f"[AVISO PRESET] No se pudo auto-detectar el horizonte: {e}. Puedes asignarlo manualmente.")

        # 0b. Verificación de StarNet si el preset lo requiere (ejecución automática)
        if getattr(preset, "requires_starnet", False) and self.tab.image_starless is None:
            if hasattr(self.tab, "run_starnet"):
                # Restaurar capas limpias pre-preview para no duplicarlas al reenganchar tras StarNet++
                if getattr(self.tab, "_state_before_preset_dialog", None) is not None:
                    self.tab._is_previewing_preset = True
                    try:
                        self._restore_state(base_state, render_preview=False)
                    finally:
                        self.tab._is_previewing_preset = False
                self.tab._state_before_preset_dialog = None
                self.tab._mask_before_preset_dialog = None
                self.tab._mask_source_before_preset_dialog = None
                self.tab._badge_before_preset_dialog = None
                self.tab.log_message(f"[PRESET] '{preset.name}' requiere StarNet++. Iniciando separación estelar automática...")
                self.tab._preset_pending_after_starnet = (preset, scope, intensity_pct)
                self.tab.run_starnet()
                return
            self.tab.log_message(f"[AVISO PRESET] '{preset.name}' requiere StarNet++, pero no está disponible. Se degradarán las capas.")

        # 0c. Aviso si el proyecto ya tiene capas de ajuste y el preset añadirá capas preparadas encima
        prepared_defs = getattr(preset, "prepared_layers", None) or []
        if prepared_defs:
            existing_user_layers = [
                l for l in base_state.get("mask_layers", [])
                if not getattr(l, "is_system_layer", False)
            ]
            if existing_user_layers:
                reply = QMessageBox.question(
                    self.tab,
                    "Capas existentes en el proyecto",
                    f"El proyecto ya tiene {len(existing_user_layers)} capa(s) de ajuste.\n"
                    f"¿Deseas continuar y añadir las {len(prepared_defs)} capa(s) preparada(s) de '{preset.name}' encima?",
                    QMessageBox.Yes | QMessageBox.Cancel,
                    QMessageBox.Yes,
                )
                if reply != QMessageBox.Yes:
                    return

        # Limpiamos las referencias del diálogo
        self.tab._state_before_preset_dialog = None
        self.tab._mask_before_preset_dialog = None
        self.tab._mask_source_before_preset_dialog = None
        self.tab._badge_before_preset_dialog = None

        if hasattr(self.tab, '_undo_debounce_timer'):
            self.tab._undo_debounce_timer.stop()

        self.tab._is_applying_preset = True
        self.tab._is_previewing_preset = False
        try:
            # 1. Auto-MTF inicial si la toma es lineal o el preset solicita auto_mtf
            curr_mtf = float(base_state.get("mtf_val", 0.5))
            curr_bp = float(base_state.get("bp_val", 0.0))
            curr_mode = base_state.get("stretch_mode", "mtf")
            interp_base = base_state
            if curr_mode != "ghs" and (
                (curr_mtf >= 0.499 and curr_bp == 0.0)
                or (getattr(preset, "auto_mtf", False) and curr_mtf >= 0.499)
            ):
                self.tab.log_message("[PRESET] Imagen lineal detectada: aplicando Auto-MTF adaptativo de arranque...")
                self.tab.apply_auto_mtf()
                interp_base = self._capture_state()

            # 2. Modulación con el slider de intensidad y filtrado de ámbito
            from core.developer_presets import interpolate_preset_params, resolve_prepared_layers
            target_state = interpolate_preset_params(
                interp_base,
                preset.params,
                intensity_pct=intensity_pct,
                scope=effective_scope
            )

            # 3. Resolver e insertar capas preparadas debajo de 'Estrellas' (y sobre Suelo/Starless)
            if prepared_defs:
                resolved_layers = resolve_prepared_layers(
                    prepared_defs,
                    intensity_pct=intensity_pct,
                    has_starnet=(self.tab.image_starless is not None),
                )
                target_state["mask_layers"] = self._insert_prepared_layers_in_stack(
                    list(base_state.get("mask_layers", [])),
                    resolved_layers,
                )

            # 4. Restaurar parámetros en todos los controles
            self._restore_state(target_state)
            self.tab._last_committed_state = self._capture_state()

            # 5. Registrar exactamente UNA acción atómica en el historial de Deshacer
            undo_item = {
                "type": "preset",
                "preset_name": preset.name,
                "params": base_state,
                "mask": old_mask,
                "mask_source_name": old_mask_source,
                "badge_text": old_badge,
            }
            self.tab.undo_stack.append(undo_item)
            self.tab.redo_stack.clear()
            self._trim_history_stacks()
            self._mark_dirty()
            self._update_undo_redo_buttons()

            # 6. Mensaje explicativo en el log y badge de estado
            scope_names = {
                SCOPE_ALL: "Todo (Sin estirado)",
                SCOPE_TONE: "Solo Contraste y Suelo",
                SCOPE_COLOR: "Solo Color",
                SCOPE_DETAILS: "Solo Estrellas/Detalles"
            }
            scope_str = scope_names.get(effective_scope, effective_scope)
            intensity_str = f" al {int(intensity_pct)}%" if abs(intensity_pct - 100.0) > 1.0 else ""
            self.tab.log_message(f"[PRESET] Preset aplicado: '{preset.name}' [{scope_str}]{intensity_str}")
            if hasattr(self.tab, "show_toast"):
                self.tab.show_toast(f"Preset aplicado: {preset.name}{intensity_str}", slot="preset", level="success")

            if hasattr(self.tab, 'sec_presets'):
                if preset and preset.name and "Neutro" not in preset.name:
                    badge_title = preset.name.split("-")[0].strip() if "-" in preset.name else preset.name
                    for em in ("⭐", "🌌", "✨", "🏞️", "🔭", "🏙️", "🌫️", "👤"):
                        badge_title = badge_title.replace(em, "")
                    badge_title = badge_title.strip()
                    self.tab.sec_presets.set_status_badge(f"● {badge_title}{intensity_str}", OVERLAY_GUIDE)
                else:
                    self.tab.sec_presets.set_status_badge("")
        finally:
            self.tab._is_applying_preset = False
            if hasattr(self.tab, '_undo_debounce_timer'):
                self.tab._undo_debounce_timer.stop()

    @staticmethod
    def _insert_prepared_layers_in_stack(existing_layers: list, new_layers: list) -> list:
        """Inserta capas preparadas debajo de Paisaje (Suelo), o debajo de Estrellas si no hay suelo."""
        from core.mask_layers import MASK_TYPE_IMAGE_GROUND, MASK_TYPE_IMAGE_STARS
        for target_type in (MASK_TYPE_IMAGE_GROUND, MASK_TYPE_IMAGE_STARS):
            for idx, layer in enumerate(existing_layers):
                if getattr(layer, "mask_type", "") == target_type:
                    return existing_layers[:idx + 1] + list(new_layers) + existing_layers[idx + 1:]
        return list(new_layers) + existing_layers

    def open_save_preset_dialog(self):
        """Abre el diálogo para guardar los ajustes actuales como un preset."""
        current_params = self._capture_state(include_mask_layers=False)
        builtins = get_builtin_presets()
        users = load_user_presets()
        categories = list(set(p.category for p in builtins + users))

        layers = self.tab.mask_layers_widget.layers if hasattr(self.tab, "mask_layers_widget") else None
        dlg = SavePresetDialog(
            current_params,
            categories,
            self.tab,
            mask_layers=layers,
            has_sky_mask=(self.tab.current_mask is not None),
            has_starnet=(self.tab.image_starless is not None),
        )
        if dlg.exec() == QDialog.Accepted and dlg.created_preset:
            self.tab.log_message(f"[PRESET] Nuevo preset guardado con éxito: '{dlg.created_preset.name}' ({dlg.created_preset.category})")
            if hasattr(self.tab, "show_toast"):
                self.tab.show_toast(f"Preset guardado: {dlg.created_preset.name}", slot="preset", level="success")

    def open_preset_manager_dialog(self):
        """Abre la galería visual y gestor de presets con soporte de previsualización en vivo e intensidad."""
        if hasattr(self.tab, '_undo_debounce_timer'):
            self.tab._undo_debounce_timer.stop()

        current_params = self._capture_state()
        self.tab._state_before_preset_dialog = current_params.copy()
        self.tab._mask_before_preset_dialog = self.tab.current_mask.copy() if self.tab.current_mask is not None else None
        self.tab._mask_source_before_preset_dialog = getattr(self.tab, '_mask_source_name', "")
        self.tab._badge_before_preset_dialog = self.tab.sec_presets.lbl_status.text() if hasattr(self.tab, 'sec_presets') and hasattr(self.tab.sec_presets, 'lbl_status') else ""

        dlg = PresetManagerDialog(current_params, self.tab)
        dlg.preview_preset_requested.connect(self._on_preset_dialog_preview)
        dlg.preview_cancelled.connect(self._on_preset_dialog_cancel)
        dlg.apply_preset_requested.connect(lambda p, s, intensity: self.apply_preset(p, s, intensity_pct=intensity))

        self.tab._is_previewing_preset = True
        try:
            result = dlg.exec()
            if result != QDialog.Accepted:
                self._on_preset_dialog_cancel()
        finally:
            self.tab._is_previewing_preset = False
            self.tab._state_before_preset_dialog = None
            self.tab._mask_before_preset_dialog = None
            self.tab._mask_source_before_preset_dialog = None
            self.tab._badge_before_preset_dialog = None
            if hasattr(self.tab, '_undo_debounce_timer'):
                self.tab._undo_debounce_timer.stop()

    def _on_preset_dialog_preview(self, preset: DeveloperPreset, scope: str, intensity_pct: float):
        """Previsualiza un preset temporalmente en el lienzo principal sin guardarlo en el historial."""
        if not preset or not preset.params:
            return
        base = getattr(self.tab, "_state_before_preset_dialog", None)
        if base is None:
            base = self._capture_state()
            self.tab._state_before_preset_dialog = base.copy()

        from core.developer_presets import interpolate_preset_params, resolve_prepared_layers
        preview_state = interpolate_preset_params(
            base,
            preset.params,
            intensity_pct=intensity_pct,
            scope=scope
        )
        prepared_defs = getattr(preset, "prepared_layers", None) or []
        if prepared_defs:
            resolved_layers = resolve_prepared_layers(
                prepared_defs,
                intensity_pct=intensity_pct,
                has_starnet=(self.tab.image_starless is not None),
            )
            preview_state["mask_layers"] = self._insert_prepared_layers_in_stack(
                list(base.get("mask_layers", [])),
                resolved_layers,
            )
        self.tab._is_previewing_preset = True
        try:
            self._restore_state(preview_state)
        finally:
            self.tab._is_previewing_preset = True

    def _on_preset_dialog_cancel(self):
        """Restaura el estado previo del revelador al cancelar o cerrar el diálogo."""
        saved_state = getattr(self.tab, "_state_before_preset_dialog", None)
        if saved_state is not None:
            self.tab._is_previewing_preset = True
            try:
                self._restore_state(saved_state)
                if hasattr(self.tab, '_mask_before_preset_dialog'):
                    old_mask = self.tab._mask_before_preset_dialog
                    self.tab.current_mask = old_mask.copy() if old_mask is not None else None
                    self.tab._mask_source_name = getattr(self.tab, '_mask_source_before_preset_dialog', "")
                    self.tab.canvas.set_refined_mask(self.tab.current_mask)
                    self.tab.canvas.set_mask_visible(self.tab.current_mask is not None)
                    self.tab._update_mask_status_ui()
                if hasattr(self.tab, 'sec_presets') and getattr(self.tab, '_badge_before_preset_dialog', None) is not None:
                    badge_text = self.tab._badge_before_preset_dialog
                    self.tab.sec_presets.set_status_badge(badge_text, OVERLAY_GUIDE if badge_text else "")
                self.tab._last_committed_state = self._capture_state()
            finally:
                if hasattr(self.tab, '_undo_debounce_timer'):
                    self.tab._undo_debounce_timer.stop()

    # =========================================================================
    # GESTIÓN DE PROYECTOS Y SESIONES (.devloom)
    # =========================================================================
    def _mark_dirty(self):
        """Marca el proyecto como modificado con cambios pendientes de guardar."""
        if not self.tab._is_dirty:
            self.tab._is_dirty = True
            self._update_project_ui_status()

    def _update_project_ui_status(self):
        """Actualiza la etiqueta del proyecto y el indicador de cambios pendientes (*)."""
        if not hasattr(self.tab, 'lbl_project_title'):
            return
        name = os.path.basename(self.tab.current_project_path) if self.tab.current_project_path else "Sin guardar"
        dirty_star = " *" if self.tab._is_dirty else ""
        self.tab.lbl_project_title.setText(f"Proyecto: {name}{dirty_star}")
        if self.tab.current_project_path:
            self.tab.lbl_project_title.setToolTip(f"{self.tab.current_project_path}{' (cambios no guardados)' if self.tab._is_dirty else ''}")
        else:
            self.tab.lbl_project_title.setToolTip("Proyecto no guardado")

    def _check_unsaved_changes(self) -> bool:
        """
        Verifica si hay cambios no guardados en el proyecto.
        Retorna True si es seguro proceder (guardó o descartó), o False si el usuario canceló.
        """
        if not self.tab._is_dirty or self.tab.image_32bit is None:
            return True
        proj_name = os.path.basename(self.tab.current_project_path) if self.tab.current_project_path else "Sin guardar"
        reply = QMessageBox.question(
            self.tab,
            "Cambios no guardados",
            f"El proyecto '{proj_name}' tiene cambios sin guardar.\n\n¿Deseas guardarlos antes de continuar?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save
        )
        if reply == QMessageBox.Save:
            return self.tab.save_project()
        elif reply == QMessageBox.Discard:
            return True
        else:
            return False

