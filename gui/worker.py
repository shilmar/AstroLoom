"""
gui/worker.py - Hilos secundarios de ejecución (QThread) para el pipeline de Astroloom,
incluyendo apilado dual subpíxel y StarNet++.
"""

import os
import gc
import shutil
import tempfile
import time
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

from PySide6.QtCore import Signal
from gui.base_worker import BaseCancelableWorker

from core.config_manager import load_config
from core.work_gate import get_global_work_gate, estimate_frame_work_bytes
from core.stacking import (
    load_image_as_float32,
    get_image_dimensions,
    detect_sky_stars,
    detect_reflection_stars,
    stream_stack_auto,
    create_master_bias,
    create_master_dark,
    create_master_flat,
    preprocess_subframe_lp,
    compute_sky_background_stats,
    align_single_light_task,
    save_frame_float32,
    evaluate_storage_mode,
    compose_three_region_with_anti_ghosting,
    focus_stack_ground_frames,
    build_sky_exclusion_mask,
    estimate_smooth_sky_background,
    apply_sky_gradient_offset,
)
from core.icc_manager import (
    extract_icc_profile, 
    get_icc_profile_bytes, 
    get_profile_description, 
    save_tiff_with_icc
)


class StackingWorker(BaseCancelableWorker):
    progress_changed = Signal(int)
    status_changed = Signal(str)
    finished_success = Signal(str)
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(self, config: dict, parent=None):
        super().__init__(parent)
        self.config = config
        self._executor = None

    def cancel(self):
        """Solicita la parada inmediata del worker y de los subprocesos."""
        super().cancel()
        self.status_changed.emit("Deteniendo tareas y liberando recursos...")
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass

    def run(self):
        temp_dir = None
        ref_raw_ground = None
        t_global_start = time.perf_counter()
        sky_frames_collection = []
        ground_frames_collection = []
        refl_frames_collection = []

        try:
            # 1. Extracción de configuración y resolución de rutas de trabajo
            lights = self.config.get("lights", [])
            darks = self.config.get("darks", [])
            flats = self.config.get("flats", [])
            bias = self.config.get("bias", [])
            sky_mask = self.config.get("mask", None)
            refl_mask = self.config.get("reflection_mask", None)
            enable_reflection = bool(self.config.get("enable_reflection", refl_mask is not None))
            mode = self.config.get("mode", "fixed_tripod")
            ground_mode = self.config.get("ground_mode", "dual")
            external_ground_path = self.config.get("external_ground_path", None)
            external_ground_paths = self.config.get("external_ground_paths") or (
                [external_ground_path] if external_ground_path else []
            )
            kappa = float(self.config.get("kappa", 2.2))

            app_cfg = load_config()
            default_stacked_dir = app_cfg.get("stacked_dir", os.getcwd())
            raw_output = self.config.get("output_path", "resultado_dual_32bit.tiff")

            if not os.path.isabs(raw_output):
                output_path = os.path.normpath(os.path.join(default_stacked_dir, raw_output))
            else:
                output_path = os.path.normpath(raw_output)

            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            lp_method = self.config.get("lp_method", "standard")
            lp_strength = float(self.config.get("lp_strength", 0.5))
            
            cpu_workers = min(4, max(1, int(self.config.get("cpu_workers", 4))))
            storage_strategy = self.config.get("storage_strategy", "auto")

            has_reflection = (enable_reflection and refl_mask is not None and mode == "fixed_tripod")
            need_stack_ground = (mode == "fixed_tripod" and ground_mode == "dual" and sky_mask is not None)

            if len(lights) < 2:
                self.error_occurred.emit("Se necesitan al menos 2 tomas de luz para apilar.")
                return

            self.status_changed.emit("Iniciando preparación del entorno temporal...")
            self.progress_changed.emit(1)

            temp_dir = tempfile.mkdtemp(prefix="astro_gui_")

            # ------------------------------------------------------------
            # VALIDACIÓN PREVENTIVA DE GEOMETRÍA Y ORIENTACIÓN
            # ------------------------------------------------------------
            ref_path = self.config.get("reference_frame")
            if not ref_path or ref_path not in lights:
                ref_path = lights[0]
            else:
                if lights[0] != ref_path:
                    lights.remove(ref_path)
                    lights.insert(0, ref_path)

            ref_h, ref_w = get_image_dimensions(ref_path)

            checks = [
                ("Darks", darks),
                ("Flats", flats),
                ("Bias", bias),
            ]

            for group_name, file_list in checks:
                if not file_list:
                    continue
                sample_file = file_list[0]
                sample_h, sample_w = get_image_dimensions(sample_file)

                if (sample_h, sample_w) != (ref_h, ref_w):
                    # Comprobar si es un problema de orientación traspuesta
                    if (sample_h, sample_w) == (ref_w, ref_h):
                        err_msg = (
                            f"Discrepancia de orientación en {group_name}:\n\n"
                            f"• Las tomas Light están en {'Vertical' if ref_h > ref_w else 'Horizontal'} ({ref_w}x{ref_h} px).\n"
                            f"• Las tomas {group_name} ({os.path.basename(sample_file)}) están en "
                            f"{'Horizontal' if ref_h > ref_w else 'Vertical'} ({sample_w}x{sample_h} px).\n\n"
                            f"Carga tomas de {group_name} disparadas con la misma orientación de la cámara."
                        )
                    else:
                        err_msg = (
                            f"Incompatibilidad de resolución en {group_name}:\n\n"
                            f"• Referencia Light: {ref_w}x{ref_h} px\n"
                            f"• {group_name} ({os.path.basename(sample_file)}): {sample_w}x{sample_h} px\n\n"
                            f"Los archivos de calibración deben corresponder al mismo sensor y recorte."
                        )

                    self.status_changed.emit(f"[ERROR CONFIGURACIÓN] {err_msg}")
                    self.error_occurred.emit(err_msg)
                    return

            # ============================================================
            # FASE 1/4: CALIBRACIÓN (BIAS, DARKS, FLATS) (2% -> 10%)
            # ============================================================
            def _calib_cb(base_pct: int, span: float):
                def _on_calib(pct: int, msg: str) -> None:
                    mapped = min(10, base_pct + int((max(0, pct - 5) / 15.0) * span))
                    self.progress_changed.emit(mapped)
                    self.status_changed.emit(f"[Fase 1/4] {msg}")
                return _on_calib

            abort_fn = lambda: self._is_cancelled

            master_bias = None
            if bias:
                t0_bias = time.perf_counter()
                self.status_changed.emit(f"[Fase 1/4] Generando Master Bias a partir de {len(bias)} tomas...")
                self.progress_changed.emit(2)
                master_bias = create_master_bias(
                    bias,
                    temp_dir=temp_dir,
                    progress_callback=_calib_cb(2, 2.0),
                    abort_flag=abort_fn,
                )
                if self._is_cancelled:
                    self.cancelled.emit()
                    return
                dt_bias = time.perf_counter() - t0_bias
                self.status_changed.emit(f"-> Master Bias completado en {dt_bias:.1f}s.")
            else:
                self.status_changed.emit("[Fase 1/4] Sin tomas Bias.")

            master_dark = None
            if darks:
                t0_darks = time.perf_counter()
                self.status_changed.emit(f"[Fase 1/4] Generando Master Dark a partir de {len(darks)} tomas...")
                self.progress_changed.emit(4)
                master_dark = create_master_dark(
                    darks,
                    temp_dir=temp_dir,
                    progress_callback=_calib_cb(4, 3.0),
                    abort_flag=abort_fn,
                )
                if self._is_cancelled:
                    self.cancelled.emit()
                    return
                dt_darks = time.perf_counter() - t0_darks
                self.status_changed.emit(f"-> Master Dark completado en {dt_darks:.1f}s.")
            else:
                self.status_changed.emit("[Fase 1/4] Sin tomas Dark.")

            master_flat = None
            if flats:
                t0_flats = time.perf_counter()
                self.status_changed.emit(f"[Fase 1/4] Generando Master Flat a partir de {len(flats)} tomas...")
                self.progress_changed.emit(7)
                master_flat = create_master_flat(
                    flats,
                    master_dark=master_dark,
                    master_bias=master_bias,
                    temp_dir=temp_dir,
                    progress_callback=_calib_cb(7, 3.0),
                    abort_flag=abort_fn,
                )
                if self._is_cancelled:
                    self.cancelled.emit()
                    return
                dt_flats = time.perf_counter() - t0_flats
                self.status_changed.emit(f"-> Master Flat completado en {dt_flats:.1f}s.")
            else:
                self.status_changed.emit("[Fase 1/4] Sin tomas Flat.")

            if self._is_cancelled:
                self.cancelled.emit()
                return

            # Preparar corrección óptica de lente (con bloqueo duro de viñeteo si hay Master Flat)
            raw_lens_cfg = self.config.get("lens_config")
            lens_config = dict(raw_lens_cfg) if isinstance(raw_lens_cfg, dict) else None
            if lens_config is not None:
                if master_flat is not None and lens_config.get("apply_vignette", False):
                    lens_config["apply_vignette"] = False
                    self.status_changed.emit(
                        "[Óptica] Master Flat activo: viñeteo del perfil desactivado automáticamente."
                    )
                self.status_changed.emit(
                    f"[Óptica] Perfil activo: {lens_config.get('lens_name', 'Personalizado')}"
                )

            self.progress_changed.emit(10)

            # ============================================================
            # FASE 2/4: REFERENCIA Y ALINEACIÓN DE LIGHTS
            # ============================================================
            t0_ref = time.perf_counter()
            ref_path = lights[0]
            self.status_changed.emit(f"[Fase 2/4] Preparando toma de referencia: {os.path.basename(ref_path)}")
            
            icc_profile = self.config.get("icc_profile", "srgb")
            need_dark_ped = master_dark is not None and (master_dark.ndim == 2 or master_bias is not None)
            need_bias_ped = master_bias is not None and (master_bias.ndim == 2 or master_dark is not None)
            dark_pedestal = float(np.median(master_dark)) if need_dark_ped else None
            bias_pedestal = float(np.median(master_bias)) if need_bias_ped else None
            calib_pedestals = (dark_pedestal, bias_pedestal)
            ref_raw = load_image_as_float32(
                ref_path,
                color_space=icc_profile,
                master_dark=master_dark,
                master_flat=master_flat,
                master_bias=master_bias,
                dark_pedestal=dark_pedestal,
                bias_pedestal=bias_pedestal,
            )
            h, w, c = ref_raw.shape

            use_ram_buffer, storage_msg = evaluate_storage_mode(
                storage_strategy, len(lights), h, w, c, need_stack_ground, has_reflection=has_reflection
            )
            self.status_changed.emit(f"[Fase 2/4] Estrategia de almacenamiento: {storage_msg}")

            ref_icc = extract_icc_profile(ref_path)
            if ref_icc is not None:
                icc_bytes_to_embed = ref_icc
                icc_desc = get_profile_description(ref_icc)
                self.status_changed.emit(f"[Fase 2/4] Perfil de color detectado en referencia: {icc_desc}")
            else:
                icc_bytes_to_embed = get_icc_profile_bytes(icc_profile)
                icc_desc = get_profile_description(icc_bytes_to_embed)
                self.status_changed.emit(f"[Fase 2/4] Perfil de color ICC incrustado: {icc_desc}")

            if sky_mask is not None and sky_mask.shape != (h, w):
                sky_mask = cv2.resize(sky_mask, (w, h), interpolation=cv2.INTER_LINEAR)

            if has_reflection and refl_mask is not None:
                if refl_mask.ndim == 3:
                    refl_mask = refl_mask[..., 0]
                if refl_mask.shape != (h, w):
                    refl_mask = cv2.resize(refl_mask, (w, h), interpolation=cv2.INTER_LINEAR)
                refl_mask = np.clip(refl_mask.astype(np.float32, copy=False), 0.0, 1.0)

            mask_already_corrected = bool(self.config.get("mask_already_lens_corrected", False))
            if lens_config is not None and sky_mask is not None:
                if mask_already_corrected:
                    self.status_changed.emit(
                        "[Óptica] Máscara de cielo ya alineada con el perfil óptico."
                    )
                else:
                    from core.lens_profiles import apply_lens_correction_to_mask
                    sky_mask = apply_lens_correction_to_mask(sky_mask, lens_config)

            if has_reflection and refl_mask is not None:
                if lens_config is not None and not mask_already_corrected:
                    from core.lens_profiles import apply_lens_correction_to_mask
                    refl_mask = apply_lens_correction_to_mask(refl_mask, lens_config)
                if sky_mask is not None:
                    refl_mask = np.minimum(refl_mask, 1.0 - np.clip(sky_mask, 0.0, 1.0))
                if float(np.max(refl_mask)) <= 0.01:
                    has_reflection = False
                    refl_mask = None

            # Compartir maestros y máscaras directamente en memoria (ThreadPool) sin volcado .bin a disco
            shared_mb = np.ascontiguousarray(master_bias, dtype=np.float32) if master_bias is not None else None
            shared_md = np.ascontiguousarray(master_dark, dtype=np.float32) if master_dark is not None else None
            shared_mf = np.ascontiguousarray(master_flat, dtype=np.float32) if master_flat is not None else None
            shared_mask = np.ascontiguousarray(sky_mask, dtype=np.float32) if sky_mask is not None else None

            # ref_raw ya viene calibrada por load_image_as_float32 (CFA en RAW o calibrate_light en no-RAW)
            ref_sky = ref_raw
            if lens_config is not None:
                from core.lens_profiles import apply_lens_correction_to_frame
                ref_sky = apply_lens_correction_to_frame(ref_sky, lens_config)

            # Estadísticas de cielo excluyendo suelo cuando hay sky_mask (evita sesgar local_norm)
            ref_stats = compute_sky_background_stats(ref_sky, sky_mask)

            # Liberar referencias duplicadas en el ámbito principal (los buffers contiguos viven durante Fase 2)
            del master_bias, master_dark, master_flat

            from core.stacking.alignment import build_eroded_star_mask
            pre_eroded_mask = build_eroded_star_mask(sky_mask, (h, w))

            self.status_changed.emit("[Fase 2/4] Extrayendo estrellas de la referencia...")
            ref_kp, ref_desc, norm_type = detect_sky_stars(
                ref_sky,
                sky_mask=sky_mask,
                pre_eroded_mask=pre_eroded_mask,
            )
            self.status_changed.emit(f"-> Estrellas base detectadas: {len(ref_kp)}")

            if ref_desc is None or len(ref_kp) < 15:
                raise RuntimeError("No se detectaron suficientes estrellas en la toma de referencia para alinear.")

            # Conversión ligera a escala de grises: de RGB float32 a GRAY float32 (24 MB) y luego uint8
            ref_gray_f32 = cv2.cvtColor(ref_sky, cv2.COLOR_RGB2GRAY)
            ref_gray = np.ascontiguousarray(np.clip(ref_gray_f32 * 255.0, 0, 255), dtype=np.uint8)
            del ref_gray_f32

            # Preparar 3.ª región (Reflejo en agua) antes de que LP modifique ref_sky
            refl_ctx = None
            linear_fit_enabled = bool(self.config.get("linear_fit", True))
            if has_reflection and refl_mask is not None:
                ref_refl_pts, _ = detect_reflection_stars(ref_sky, refl_mask)
                self.status_changed.emit(f"-> [REFLEJO] Estrellas detectadas en agua (ref): {len(ref_refl_pts)}")
                if len(ref_refl_pts) >= 8:
                    shared_refl_mask = np.ascontiguousarray(refl_mask, dtype=np.float32)

                    # Erosión simple de 2-3 px desde la envolvente >0.05 para evitar sangrado de orilla
                    # sin dejar píxeles sin datos (0.0) dentro del borde suavizado de refl_mask.
                    safe_refl_env = cv2.erode(
                        (refl_mask > 0.05).astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                    )
                    if not np.any(safe_refl_env):
                        safe_refl_env = (refl_mask > 0.05).astype(np.uint8)
                    safe_refl_env = np.ascontiguousarray(safe_refl_env, dtype=np.uint8)

                    refl_stats = compute_sky_background_stats(ref_sky, refl_mask)
                    refl_stats["linear_fit"] = linear_fit_enabled

                    ref_refl_frame = ref_sky.copy()
                    ref_refl_frame[refl_mask <= 0.02] = -1.0
                    if use_ram_buffer:
                        refl_frames_collection.append(ref_refl_frame)
                    else:
                        p_refl_0 = os.path.join(temp_dir, "refl_0000.bin")
                        save_frame_float32(p_refl_0, ref_refl_frame)
                        refl_frames_collection.append(p_refl_0)
                        del ref_refl_frame

                    refl_ctx = {
                        "p_refl_mask": shared_refl_mask,
                        "p_safe_refl": safe_refl_env,
                        "ref_refl_pts": ref_refl_pts,
                        "refl_stats": refl_stats,
                    }
                else:
                    has_reflection = False
                    self.status_changed.emit(
                        "[REFLEJO] Estrellas insuficientes en la zona de reflejo (<8); se omitirá la 3.ª región."
                    )

            # Preservar el suelo de referencia limpio ANTES de cualquier sustracción de cielo
            # para no alterar su rango dinámico, no empastar sombras y retener el 100% de textura
            ref_raw_ground = ref_sky.copy() if (need_stack_ground or ground_mode == "reference") else None

            # Preprocesar fondo in-place sin duplicaciones para la capa de CIELO
            ref_sky_processed = preprocess_subframe_lp(
                ref_sky,
                method=lp_method,
                strength=lp_strength,
                sky_mask=sky_mask,
                ref_stats=ref_stats
            )

            # Estadísticas robustas (Mediana + MAD) para Normalización Lineal Fotométrica
            ref_stats = compute_sky_background_stats(ref_sky_processed, sky_mask)
            ref_stats["linear_fit"] = linear_fit_enabled
            if linear_fit_enabled:
                med_str = f"[{ref_stats['median'][0]:.3f}, {ref_stats['median'][1]:.3f}, {ref_stats['median'][2]:.3f}]"
                mad_str = f"[{ref_stats['mad'][0]:.4f}, {ref_stats['mad'][1]:.4f}, {ref_stats['mad'][2]:.4f}]"
                self.status_changed.emit(f"-> [FOTOMETRÍA] Base Linear Fit fijada: Mediana={med_str}, MAD={mad_str}")

            # Envolvente cerrada del suelo para tomas móviles y nivelación de gradiente 2D en trípode fijo
            shared_safe_sky = None
            ref_bg_low = None
            ref_bg_anchor = None
            if sky_mask is not None:
                ref_guide_gray = cv2.cvtColor(ref_sky, cv2.COLOR_RGB2GRAY) if ref_sky.ndim == 3 else ref_sky
                safe_sky_env = build_sky_exclusion_mask(sky_mask, guide_gray=ref_guide_gray)
                del ref_guide_gray
                shared_safe_sky = np.ascontiguousarray(safe_sky_env, dtype=np.uint8)
                if mode == "fixed_tripod":
                    ref_bg_low = estimate_smooth_sky_background(ref_sky_processed, shared_safe_sky)
                    if ref_bg_low is not None:
                        ref_bg_anchor = np.asarray(ref_stats["median"], dtype=np.float32)
                        apply_sky_gradient_offset(
                            ref_sky_processed,
                            ref_bg_low,
                            ref_bg_anchor,
                            sign=-1.0,
                            min_val=-0.45,
                        )
                del safe_sky_env

            # Para el apilado de cielo, excluir el suelo de la referencia (-1.0).
            # La referencia no sufre deformación cúbica, por lo que mantener (> 0.5) sin erosión
            # garantiza al menos 1 muestra válida en todo el cielo y evita píxeles negros (cnt=0).
            if sky_mask is not None:
                ref_sky_processed[sky_mask <= 0.5] = -1.0

            if use_ram_buffer:
                sky_frames_collection.append(ref_sky_processed)
                if need_stack_ground and ref_raw_ground is not None:
                    ground_frames_collection.append(ref_raw_ground)
                    if ground_mode != "reference":
                        ref_raw_ground = None
            else:
                p_sky_0 = os.path.join(temp_dir, "sky_0000.bin")
                save_frame_float32(p_sky_0, ref_sky_processed)
                sky_frames_collection.append(p_sky_0)

                if need_stack_ground and ref_raw_ground is not None:
                    p_gnd_0 = os.path.join(temp_dir, "gnd_0000.bin")
                    save_frame_float32(p_gnd_0, ref_raw_ground)
                    ground_frames_collection.append(p_gnd_0)
                    if ground_mode != "reference":
                        del ref_raw_ground
                        ref_raw_ground = None
                del ref_sky_processed

            del ref_sky
            if 'ref_raw' in locals():
                del ref_raw
            gc.collect()

            dt_ref = time.perf_counter() - t0_ref
            self.status_changed.emit(f"-> Referencia lista en {dt_ref:.1f}s.")
            self.progress_changed.emit(15)

            if self._is_cancelled:
                self.cancelled.emit()
                return

            # Sub-fase de alineación concurrente (15% -> 60%)
            t0_align = time.perf_counter()
            total_lights = len(lights)
            discarded_count = 0
            to_align_count = max(1, total_lights - 1)

            ref_kps_pts = [(kp.pt[0], kp.pt[1]) for kp in ref_kp]

            shared_align_ctx = {
                "icc_profile": icc_profile,
                "pre_eroded_mask": pre_eroded_mask,
                "raw_shape": None,
            }

            tasks = []
            for idx, path in enumerate(lights[1:], start=2):
                task_args = (
                    idx, path, total_lights, temp_dir, mode,
                    shared_md, shared_mf, shared_mb, shared_mask, ref_gray,
                    ref_kps_pts, ref_desc, norm_type,
                    w, h, lp_method, lp_strength, ref_stats,
                    use_ram_buffer, lens_config, shared_safe_sky, ref_bg_anchor,
                    refl_ctx, calib_pedestals, need_stack_ground, shared_align_ctx,
                )
                tasks.append(task_args)

            aligned_results = []
            completed_count = 0

            # ThreadPoolExecutor: multi-hilo nativo en C sin sobrecarga IPC ni caídas de procesos en Windows
            safe_workers = max(1, min(cpu_workers, (os.cpu_count() or 4) - 1))
            work_gate = get_global_work_gate()
            frame_weight = estimate_frame_work_bytes(w, h, channels=3, working_multiplier=3.5)

            def _gated_align_task(t_args):
                if self._is_cancelled:
                    return {
                        "idx": t_args[0],
                        "filename": os.path.basename(t_args[1]),
                        "success": False,
                        "error": "Cancelado",
                    }
                with work_gate.hold(frame_weight, cancel_check=lambda: self._is_cancelled):
                    return align_single_light_task(t_args)

            from core.work_gate import limit_opencv_threads

            self._executor = ThreadPoolExecutor(max_workers=safe_workers)
            try:
                with limit_opencv_threads(1):
                    futures = [self._executor.submit(_gated_align_task, t) for t in tasks]

                    for future in as_completed(futures):
                        if self._is_cancelled:
                            self.status_changed.emit("Alineación cancelada por el usuario.")
                            self.cancelled.emit()
                            return

                        res = future.result()
                        completed_count += 1
                        pct_align = 15 + int((completed_count / max(1, to_align_count)) * 45)
                        self.progress_changed.emit(min(60, pct_align))

                        aligned_results.append(res)

                        if res["success"]:
                            fit_msg = ""
                            if res.get("fit_scale") is not None and res.get("fit_offset") is not None:
                                fit_msg = f" | Fit: a={res['fit_scale'][1]:.2f}, b={res['fit_offset'][1]:+.3f}"
                            refl_msg = f" | Reflejo: {res['refl_inliers']} inl" if res.get("refl_data") is not None else ""
                            self.status_changed.emit(
                                f"[Fase 2/4] [{res['idx']}/{total_lights}] {res['filename']} -> OK "
                                f"({res['inliers']} inliers | Subpíxel | dx: {res['dx']:.1f}px, dy: {res['dy']:.1f}px{fit_msg}{refl_msg})"
                            )
                        else:
                            discarded_count += 1
                            self.status_changed.emit(
                                f"[DESCARTADA] [{res['idx']}/{total_lights}] {res['filename']} -> {res['error']}"
                            )
            finally:
                if self._executor is not None:
                    try:
                        self._executor.shutdown(wait=False, cancel_futures=True)
                    except Exception:
                        pass
                    self._executor = None

            if self._is_cancelled:
                self.cancelled.emit()
                return

            aligned_results.sort(key=lambda r: r["idx"])
            integrated_light_paths = [ref_path]
            integrated_refl_paths = [ref_path] if refl_frames_collection else []
            for res in aligned_results:
                if res["success"]:
                    sky_frames_collection.append(res["sky_data"])
                    integrated_light_paths.append(lights[res["idx"] - 1])
                    if need_stack_ground and res["gnd_data"] is not None:
                        ground_frames_collection.append(res["gnd_data"])
                    if res.get("refl_data") is not None and refl_ctx is not None:
                        refl_frames_collection.append(res["refl_data"])
                        integrated_refl_paths.append(lights[res["idx"] - 1])

            # Liberar buffers compartidos de Fase 2 antes del apilado de Fase 3
            del aligned_results, tasks, shared_align_ctx, pre_eroded_mask
            del shared_md, shared_mf, shared_mb, shared_mask, ref_gray, shared_safe_sky, refl_ctx
            gc.collect()

            dt_align = time.perf_counter() - t0_align
            self.status_changed.emit(
                f"-> Alineación completada ({len(sky_frames_collection)}/{total_lights} tomas integradas en {dt_align:.1f}s)."
            )

            if len(sky_frames_collection) < 2:
                raise RuntimeError(
                    f"Fallo crítico en alineación: Solo se registraron {len(sky_frames_collection)} tomas válidas. "
                    "Se requieren al menos 2 tomas para apilar."
                )

            self.progress_changed.emit(60)

            # ============================================================
            # FASE 3/4: INTEGRACIÓN MATEMÁTICA (Rango 60% -> 95%)
            # ============================================================
            if self._is_cancelled:
                self.cancelled.emit()
                return

            has_ground = (mode == "fixed_tripod" and sky_mask is not None)
            sky_target_pct = 75 if has_ground else 95

            self.status_changed.emit(
                f"[Fase 3/4] Apilando Cielo ({len(sky_frames_collection)} tomas) con CPU Multi-Core (Kappa={kappa:.1f}, LP={lp_method})..."
            )
            self.progress_changed.emit(63)

            use_quality_weights = bool(self.config.get("weighted_stacking", True))
            culling_results = self.config.get("culling_results", {})
            sky_weights = None

            if use_quality_weights and culling_results:
                raw_weights = []
                frame_paths_ordered = integrated_light_paths
                for fpath in frame_paths_ordered:
                    if fpath in culling_results:
                        cq = culling_results[fpath]
                        score = cq.score if (cq.score is not None and not np.isnan(cq.score)) else 50.0
                        w_val = (max(5.0, min(100.0, score)) / 100.0) ** 2
                    else:
                        w_val = 0.5
                    raw_weights.append(w_val)

                max_w = max(raw_weights) if raw_weights else 1.0
                if max_w > 0:
                    sky_weights = np.array([w / max_w for w in raw_weights], dtype=np.float32)
                    min_w = float(np.min(sky_weights))
                    avg_w = float(np.mean(sky_weights))
                    self.status_changed.emit(
                        f"-> [PONDERACIÓN] Pesos Kappa-Sigma asignados ({len(sky_weights)} tomas): "
                        f"mín={min_w:.2f}, media={avg_w:.2f}, máx=1.00"
                    )
            elif use_quality_weights and not culling_results:
                self.status_changed.emit(
                    "-> [PONDERACIÓN] Sin análisis previo de calidad estelar. Usando ponderación uniforme (w=1.0). "
                    "(Tip: Pulsa 'Analizar Calidad' antes de apilar para ponderar por FWHM)"
                )

            t0_stack_sky = time.perf_counter()
            sky_stacked = stream_stack_auto(
                sky_frames_collection, 
                (h, w, c), 
                chunk_rows=200, 
                kappa=kappa,
                lp_method=lp_method,
                lp_strength=lp_strength,
                weights=sky_weights,
                clip_output=(ref_bg_low is None),
                progress_callback=lambda cur, tot: self.progress_changed.emit(
                    63 + int((cur / max(1, tot)) * max(1, sky_target_pct - 63))
                ),
                cancel_check=lambda: self._is_cancelled,
            )

            if ref_bg_low is not None and ref_bg_anchor is not None:
                apply_sky_gradient_offset(sky_stacked, ref_bg_low, ref_bg_anchor, sign=1.0, min_val=None)
                np.clip(sky_stacked, 0.0, 1.0, out=sky_stacked)

            # Liberación inmediata de la colección de cielo de la memoria RAM / disco
            sky_frames_collection.clear()
            gc.collect()

            if self._is_cancelled:
                del sky_stacked
                self.cancelled.emit()
                return

            dt_stack_sky = time.perf_counter() - t0_stack_sky
            self.status_changed.emit(f"-> Apilado de cielo completado en {dt_stack_sky:.1f}s.")
            self.progress_changed.emit(sky_target_pct)

            # ============================================================
            # OBTENCIÓN DE LA CAPA DE REFLEJO EN AGUA (3.ª REGIÓN)
            # ============================================================
            refl_stacked = None
            if has_reflection and refl_mask is not None and len(refl_frames_collection) >= 2:
                self.status_changed.emit(
                    f"[Fase 3/4] Apilando Reflejo en Agua ({len(refl_frames_collection)} tomas, Kappa={kappa:.1f})..."
                )
                refl_weights = None
                if sky_weights is not None and len(integrated_refl_paths) == len(refl_frames_collection):
                    path_to_w = dict(zip(integrated_light_paths, sky_weights))
                    refl_weights = np.array([path_to_w.get(p, 1.0) for p in integrated_refl_paths], dtype=np.float32)

                t0_stack_refl = time.perf_counter()
                refl_stacked = stream_stack_auto(
                    refl_frames_collection,
                    (h, w, c),
                    chunk_rows=200,
                    kappa=kappa,
                    weights=refl_weights,
                    progress_callback=lambda cur, tot: self.progress_changed.emit(
                        sky_target_pct + int((cur / max(1, tot)) * 5)
                    ),
                    cancel_check=lambda: self._is_cancelled,
                )
                refl_frames_collection.clear()
                gc.collect()
                if self._is_cancelled:
                    del sky_stacked, refl_stacked
                    self.cancelled.emit()
                    return
                dt_stack_refl = time.perf_counter() - t0_stack_refl
                self.status_changed.emit(f"-> Apilado de reflejo completado en {dt_stack_refl:.1f}s.")
            elif has_reflection:
                refl_frames_collection.clear()
                self.status_changed.emit(
                    "[REFLEJO] Menos de 2 tomas alineadas en agua; se conservará el agua del suelo estándar."
                )

            # ============================================================
            # OBTENCIÓN DE LA CAPA DE SUELO
            # ============================================================
            ground_layer = None

            if has_ground:
                if self._is_cancelled:
                    del sky_stacked
                    self.cancelled.emit()
                    return

                # MODO 1: Apilar ráfaga de suelo completa (Dual)
                if ground_mode == "dual" and len(ground_frames_collection) >= 2:
                    ground_algo = self.config.get("ground_algorithm", "kappa_sigma")
                    algo_labels = {
                        "kappa_sigma": f"Kappa-Sigma (k={kappa:.1f})",
                        "median": "Mediana Estricta (Robusto)",
                        "min": "Fusión Mínima (Min-Stack Anti-Tráfico)"
                    }
                    algo_label = algo_labels.get(ground_algo, ground_algo)
                    self.status_changed.emit(
                        f"[Fase 3/4] Apilando Suelo ({len(ground_frames_collection)} tomas) con CPU Multi-Core ({algo_label})..."
                    )
                    self.progress_changed.emit(80)

                    t0_stack_gnd = time.perf_counter()
                    ground_layer = stream_stack_auto(
                        ground_frames_collection, 
                        (h, w, c), 
                        chunk_rows=200, 
                        kappa=kappa,
                        stack_method=ground_algo,
                        progress_callback=lambda cur, tot: self.progress_changed.emit(
                            80 + int((cur / max(1, tot)) * 15)
                        ),
                        cancel_check=lambda: self._is_cancelled,
                    )
                    
                    # Liberación inmediata de la colección de suelo de la memoria RAM / disco
                    ground_frames_collection.clear()
                    gc.collect()

                    if self._is_cancelled:
                        del sky_stacked, ground_layer
                        self.cancelled.emit()
                        return

                    dt_stack_gnd = time.perf_counter() - t0_stack_gnd
                    self.status_changed.emit(f"-> Apilado de suelo completado en {dt_stack_gnd:.1f}s.")

                # MODO 2: Suelo de la imagen de referencia (sin promediar)
                elif ground_mode == "reference" and ref_raw_ground is not None:
                    self.status_changed.emit("[Fase 3/4] Usando suelo de la toma de referencia (sin promediar)...")
                    ground_layer = ref_raw_ground
                    ref_raw_ground = None

                # MODO 3: Suelo externo asignado desde la pestaña Suelo
                elif ground_mode == "external" and external_ground_path:
                    self.status_changed.emit(f"[Fase 3/4] Cargando suelo externo: {os.path.basename(external_ground_path)}...")
                    ext_img = load_image_as_float32(external_ground_path, color_space=icc_profile)
                    if lens_config is not None:
                        from core.lens_profiles import apply_lens_correction_to_frame
                        ext_img = apply_lens_correction_to_frame(ext_img, lens_config)
                    if ext_img.shape[:2] != (h, w):
                        ext_img = cv2.resize(ext_img, (w, h), interpolation=cv2.INTER_LINEAR)
                    ground_layer = ext_img

                # MODO 4: Focus Stack de Suelo (Pestaña Suelo)
                elif ground_mode == "focus_stack" and len(external_ground_paths) >= 1:
                    self.status_changed.emit(
                        f"[Fase 3/4] Focus Stack de Suelo ({len(external_ground_paths)} tomas restringidas a 1 - sky_mask)..."
                    )
                    self.progress_changed.emit(78)
                    t0_fs = time.perf_counter()
                    ground_layer = focus_stack_ground_frames(
                        external_ground_paths,
                        sky_mask=sky_mask,
                        target_shape=(h, w),
                        lens_config=lens_config,
                        align_frames=True,
                        temp_dir=temp_dir,
                        color_space=icc_profile,
                        progress_callback=lambda step, total, _msg: self.progress_changed.emit(
                            78 + int((step / max(1, total)) * 16)
                        ),
                        cancel_check=lambda: self._is_cancelled,
                    )
                    dt_fs = time.perf_counter() - t0_fs
                    self.status_changed.emit(f"-> Focus Stack de suelo completado en {dt_fs:.1f}s.")

                self.progress_changed.emit(95)

            # ============================================================
            # FASE 4/4: COMPOSICIÓN Y GUARDADO
            # ============================================================
            if self._is_cancelled:
                del sky_stacked
                if ground_layer is not None:
                    del ground_layer
                self.cancelled.emit()
                return

            can_compose_gnd = has_ground and sky_mask is not None and ground_layer is not None
            can_compose_refl = refl_stacked is not None and refl_mask is not None
            if can_compose_gnd or can_compose_refl:
                t0_comp = time.perf_counter()
                use_ag = self.config.get("anti_ghosting", True)
                ag_rad = self.config.get("anti_ghosting_radius", 25)
                ag_sens = self.config.get("anti_ghosting_sensitivity", 0.5)

                msg_ag = f"con Min-Horizon Anti-Ghosting (R={ag_rad}px)" if use_ag else "estándar"
                if can_compose_gnd and can_compose_refl:
                    regions_tag = "3 regiones (Cielo + Suelo + Reflejo)"
                elif can_compose_refl:
                    regions_tag = "Cielo + Reflejo"
                else:
                    regions_tag = "Cielo + Suelo"
                self.status_changed.emit(f"[Fase 4/4] Componiendo {regions_tag} de 32 bits ({msg_ag})...")
                self.progress_changed.emit(96)

                final_composite = compose_three_region_with_anti_ghosting(
                    sky_stacked=sky_stacked,
                    ground_layer=ground_layer,
                    sky_mask=sky_mask if can_compose_gnd else None,
                    refl_stacked=refl_stacked,
                    refl_mask=refl_mask,
                    enable_anti_ghosting=use_ag,
                    boundary_radius=ag_rad,
                    tree_sensitivity=ag_sens,
                    in_place=True,
                )

                if ground_layer is not None:
                    del ground_layer
                del sky_stacked
                if refl_stacked is not None:
                    del refl_stacked
                dt_comp = time.perf_counter() - t0_comp
                self.status_changed.emit(f"-> Composición completada en {dt_comp:.2f}s.")
            else:
                final_composite = sky_stacked
                self.status_changed.emit("[Fase 4/4] Sin capa de suelo adicional. Saltando composición de máscara.")

            if self._is_cancelled:
                del final_composite
                self.cancelled.emit()
                return

            # Guardado TIFF final con metadatos fotométricos RGB y perfil ICC incrustado
            t0_io = time.perf_counter()
            self.progress_changed.emit(98)
            self.status_changed.emit(f"[Fase 4/4] Guardando TIFF de 32 bits ({icc_desc}) en: {os.path.basename(output_path)}...")
            
            save_tiff_with_icc(
                output_path,
                final_composite,
                icc_bytes=icc_bytes_to_embed,
                compression='zlib',
                photometric='rgb',
                convert_color=False
            )
            del final_composite

            dt_io = time.perf_counter() - t0_io
            self.status_changed.emit(f"-> Guardado TIFF completado en {dt_io:.1f}s.")

            dt_total = time.perf_counter() - t_global_start
            m, s = divmod(dt_total, 60)
            self.progress_changed.emit(100)
            self.status_changed.emit(f"¡Apilado completado exitosamente en {int(m)}m {s:.1f}s!")
            self.finished_success.emit(output_path)

        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            if not self._is_cancelled:
                import traceback
                err_detail = traceback.format_exc()
                err_msg = str(exc).strip() or exc.__class__.__name__
                print(f"\n[TRACEBACK COMPLETO WORKER]:\n{err_detail}")
                self.error_occurred.emit(f"{err_msg}\n\nDetalle técnico:\n{err_detail[-300:]}")
            else:
                self.cancelled.emit()
                
        finally:
            sky_frames_collection.clear()
            ground_frames_collection.clear()
            refl_frames_collection.clear()
            gc.collect()
            if temp_dir and os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)


class SubstackingWorker(BaseCancelableWorker):
    """
    Hilo secundario para la generación de vídeo Time-Lapse mediante
    Apilado de Ventana Deslizante (Rolling Stacker / Sub-stacking).
    """
    progress_changed = Signal(int)
    status_changed = Signal(str)
    frame_rendered = Signal(int, object)   # (frame_idx: int, frame_rgb: np.ndarray float32)
    finished_success = Signal(str, dict)   # (output_video_path: str, stats: dict)
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(self, config: dict, parent=None):
        super().__init__(parent)
        self.config = config

    def cancel(self):
        super().cancel()
        self.status_changed.emit("Cancelando sub-stacking y cerrando vídeo...")

    def is_cancelled(self) -> bool:
        return self._is_cancelled

    def run(self):
        try:
            from core.substacking import run_rolling_substack

            video_path, stats = run_rolling_substack(
                files=self.config.get("files", []),
                output_video_path=self.config["output_video_path"],
                window_size=self.config.get("window_size", 5),
                stride=self.config.get("stride", 1),
                weighting=self.config.get("weighting", "gaussian"),
                ground_mode=self.config.get("ground_mode", "temporal_average"),
                mask=self.config.get("mask"),
                use_anti_ghosting=self.config.get("use_anti_ghosting", True),
                ag_radius=self.config.get("ag_radius", 25),
                ag_sensitivity=self.config.get("ag_sensitivity", 0.5),
                dark_files=self.config.get("darks"),
                flat_files=self.config.get("flats"),
                bias_files=self.config.get("bias"),
                video_fps=float(self.config.get("video_fps", 24.0)),
                video_resolution=self.config.get("video_resolution", "1080p"),
                save_frames=bool(self.config.get("save_frames", False)),
                frames_dir=self.config.get("frames_dir"),
                cpu_workers=int(self.config.get("cpu_workers", max(1, (os.cpu_count() or 4) - 1))),
                progress_callback=self._on_progress,
                frame_preview_callback=self._on_frame,
                abort_flag=self.is_cancelled,
                lens_config=self.config.get("lens_config"),
                mask_already_lens_corrected=bool(self.config.get("mask_already_lens_corrected", False)),
            )

            if not self._is_cancelled:
                self.finished_success.emit(video_path, stats)
            else:
                self.cancelled.emit()
        except InterruptedError:
            self.cancelled.emit()
        except Exception as e:
            if not self._is_cancelled:
                self.error_occurred.emit(str(e))
            else:
                self.cancelled.emit()

    def _on_progress(self, pct: int, msg: str):
        if not self._is_cancelled:
            self.progress_changed.emit(pct)
            self.status_changed.emit(msg)

    def _on_frame(self, idx: int, frame_rgb: np.ndarray):
        if not self._is_cancelled:
            self.frame_rendered.emit(idx, frame_rgb)


