# gui/tab_stacker.py
import os
import numpy as np
import time

from PySide6.QtWidgets import QFileDialog, QMessageBox
from PySide6.QtCore import Qt, QCoreApplication

from core.log_hub import log_hub

from core.stacking import load_image_as_float32, scan_raw_batch_metadata
from gui.ai_workers import QualityCullingWorker
from gui.theme import ON_PRIMARY
from gui.icons import get_icon




class StackerFilesCullingMixin:
    """Gestión de series de archivos, tablas, cribado de calidad y Blink."""

    def _apply_styles(self) -> None:
        """Los estilos base provienen de gui.theme (Cosmic Dark Pro)."""
        pass

    def log_message(self, text: str):
        log_hub.log("Apilador", text)

    def _on_capture_mode_changed(self, idx: int):
        """Si es star tracker, inhabilita el modo de apilar suelo de ráfaga y anti-ghosting."""
        is_fixed = (idx == 0)
        self.combo_ground.setEnabled(is_fixed)
        if hasattr(self, 'row_ground_algo_widget'):
            self.row_ground_algo_widget.setEnabled(is_fixed)
        if hasattr(self, 'box_anti_ghosting'):
            self.box_anti_ghosting.setEnabled(is_fixed)
        if hasattr(self, 'box_reflection_controls'):
            self.box_reflection_controls.setEnabled(is_fixed and not self.rb_out_video.isChecked())
        if not is_fixed:
            self.log_message("[MODO] Star Tracker activado: apilado restringido al cielo en movimiento.")

    def _on_ground_treatment_changed(self, idx: int):
        """Muestra el selector de algoritmo de suelo únicamente cuando se apila ráfaga completa (Dual)."""
        is_dual = (idx == 0) and not self.rb_out_video.isChecked()
        if hasattr(self, 'row_ground_algo_widget'):
            self.row_ground_algo_widget.setVisible(is_dual)

    def _on_sub_w_slider_changed(self, val: int):
        if val % 2 == 0:
            val += 1
            self.slider_sub_w.setValue(val)
        snr = np.sqrt(val)
        ev = np.log2(snr)
        self.lbl_sub_w_val.setText(f"{val} tomas (+{snr:.1f}x SNR, +{ev:.1f} EV)")

    def _on_stack_type_toggled(self, checked: bool):
        is_video = self.rb_out_video.isChecked()
        self.box_substack_settings.setVisible(is_video)
        if hasattr(self, 'row_kappa_widget'):
            self.row_kappa_widget.setVisible(not is_video)
        if hasattr(self, 'chk_linear_fit'):
            self.chk_linear_fit.setVisible(not is_video)
        if hasattr(self, 'chk_weighted_stack'):
            self.chk_weighted_stack.setVisible(not is_video)
        if hasattr(self, 'row_ground_widget'):
            self.row_ground_widget.setVisible(not is_video)
        if hasattr(self, 'row_ground_algo_widget'):
            self.row_ground_algo_widget.setVisible(not is_video and self.combo_ground.currentIndex() == 0)
        if hasattr(self, 'row_mode_widget'):
            self.row_mode_widget.setVisible(not is_video)
        if hasattr(self, 'box_reflection_controls'):
            self.box_reflection_controls.setEnabled((not is_video) and (self.combo_mode.currentIndex() == 0))

        if is_video:
            self.btn_run.setText("GENERAR VÍDEO TIME-LAPSE (SUB-STACKING)")
            self.btn_run.setIcon(get_icon("video", size=16, color=ON_PRIMARY))
            self.log_message("[MODO] Activado Apilado de Ventana Deslizante (Vídeo Time-Lapse).")
        else:
            self.btn_run.setText("INICIAR APILADO")
            self.btn_run.setIcon(get_icon("play", size=16, color=ON_PRIMARY))
            self.log_message("[MODO] Activado Apilado Estático (1 Imagen Compuesta).")

    def _on_files_tab_changed(self, idx: int):
        """Muestra la barra de análisis de calidad únicamente en la pestaña de Lights."""
        if hasattr(self, 'culling_bar'):
            self.culling_bar.setVisible(idx == 0)
        self._refresh_metadata_inspector_if_open()

    def _get_active_table_widget(self):
        idx = self.tabs_files.currentIndex() if hasattr(self, "tabs_files") else 0
        tables = (
            getattr(self, "table_widget_lights", None),
            getattr(self, "table_widget_darks", None),
            getattr(self, "table_widget_flats", None),
            getattr(self, "table_widget_bias", None),
            getattr(self, "table_widget_ground", None),
        )
        return tables[idx] if 0 <= idx < len(tables) else tables[0]

    def _get_active_inspect_path(self):
        tbl = self._get_active_table_widget()
        if tbl is None:
            return None
        sel = tbl.selected_file()
        if sel:
            return sel
        return tbl.files_list[0] if tbl.files_list else None

    def open_metadata_inspector(self):
        path = self._get_active_inspect_path()
        if not path:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay ninguna toma en la pestaña activa para inspeccionar.")
            return
        from gui.dialog_metadata_inspector import MetadataInspectorDialog
        dlg = getattr(self, "_meta_inspector_dlg", None)
        if dlg is None:
            dlg = MetadataInspectorDialog(parent=self)
            self._meta_inspector_dlg = dlg
        dlg.set_filepath(path)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _refresh_metadata_inspector_if_open(self):
        dlg = getattr(self, "_meta_inspector_dlg", None)
        if dlg is not None and dlg.isVisible():
            dlg.set_filepath(self._get_active_inspect_path() or "")

    def _refresh_list_view(self, tab_name: str):
        if tab_name == "Lights":
            if hasattr(self, 'table_widget_lights'):
                if self.table_widget_lights.files_list is not self._lights_list and self._lights_list:
                    self.table_widget_lights.files_list = self._lights_list
                self.table_widget_lights._refresh_all_rows()
                if self.culling_results:
                    self.table_widget_lights.set_quality_results(self.culling_results)
            self._update_culling_summary_label()
        elif tab_name == "Darks":
            if hasattr(self, 'table_widget_darks'):
                if self.table_widget_darks.files_list is not self._darks_list and self._darks_list:
                    self.table_widget_darks.files_list = self._darks_list
                self.table_widget_darks._refresh_all_rows()
        elif tab_name == "Flats":
            if hasattr(self, 'table_widget_flats'):
                if self.table_widget_flats.files_list is not self._flats_list and self._flats_list:
                    self.table_widget_flats.files_list = self._flats_list
                self.table_widget_flats._refresh_all_rows()
        elif tab_name == "Bias":
            if hasattr(self, 'table_widget_bias'):
                if self.table_widget_bias.files_list is not self._bias_list and self._bias_list:
                    self.table_widget_bias.files_list = self._bias_list
                self.table_widget_bias._refresh_all_rows()
        else:
            if hasattr(self, 'table_widget_ground'):
                if self.table_widget_ground.files_list is not self._ground_list and self._ground_list:
                    self.table_widget_ground.files_list = self._ground_list
                self.table_widget_ground._refresh_all_rows()

    def delete_single_file(self, tab_name: str, filepath: str):
        if tab_name == "Lights":
            self.table_widget_lights.remove_file(filepath)
        elif tab_name == "Darks":
            self.table_widget_darks.remove_file(filepath)
        elif tab_name == "Flats":
            self.table_widget_flats.remove_file(filepath)
        elif tab_name == "Bias":
            self.table_widget_bias.remove_file(filepath)
        else:
            self.table_widget_ground.remove_file(filepath)

    def add_current_tab_files(self):
        idx = self.tabs_files.currentIndex()
        tab_names = ["Lights", "Darks", "Flats", "Bias", "Suelo"]
        tab_name = tab_names[idx]

        paths, _ = QFileDialog.getOpenFileNames(
            self, f"Seleccionar {tab_name}", "",
            "Astro Images (*.nef *.cr2 *.cr3 *.arw *.dng *.tif *.tiff *.fits *.jpg *.png)"
        )
        if not paths: 
            return

        self.add_files_to_tab(tab_name, paths)

    def _on_canvas_files_dropped(self, paths: list) -> None:
        """Añade los archivos arrastrados sobre el lienzo directamente a la pestaña de calibración activa."""
        if not paths:
            return
        devloom_files = [p for p in paths if p.lower().endswith((".devloom", ".loom"))]
        if devloom_files:
            win = self.window()
            if win is not None and hasattr(win, "open_developer_project"):
                win.open_developer_project(devloom_files[0])
                return
        idx = self.tabs_files.currentIndex() if hasattr(self, 'tabs_files') else 0
        tab_names = ["Lights", "Darks", "Flats", "Bias", "Suelo"]
        target_name = tab_names[idx] if 0 <= idx < len(tab_names) else "Lights"
        self.add_files_to_tab(target_name, paths)

    def add_files_to_tab(self, tab_name: str, paths: list):
        """Añade tomas a la pestaña indicada, deduplicando y actualizando vista previa si procede."""
        if not paths:
            return

        # Verificación concurrente multihilo de cabeceras en Rust (Fase 17)
        import time
        t0 = time.perf_counter()
        meta_batch = scan_raw_batch_metadata(paths)
        elapsed = time.perf_counter() - t0
        if meta_batch:
            first_meta = next(iter(meta_batch.values()), {})
            if first_meta.get("is_valid"):
                cam = f"{first_meta.get('make', '')} {first_meta.get('model', '')}".strip()
                res_str = f"{first_meta.get('raw_width', 0)}x{first_meta.get('raw_height', 0)}"
                cam_info = f" [{cam}, {res_str}]" if cam or res_str != "0x0" else ""
                self.log_message(f"✓ [INGESTA] {len(paths)} tomas verificadas en {elapsed:.3f}s{cam_info}")

        if tab_name == "Lights":
            first_add = (len(self.lights_list) == 0) or (not getattr(self, "current_ref_path", None))
            new_paths = [p for p in paths if p not in self.lights_list]
            if new_paths:
                self.table_widget_lights.add_files(new_paths, meta_batch=meta_batch)
            if first_add and self.lights_list:
                self.current_ref_path = self.lights_list[0]
                self.table_widget_lights.set_reference_index(0)
                self.load_frame_to_canvas(self.lights_list[0])
                if hasattr(self, "lens_widget"):
                    self.lens_widget.detect_from_image(self.lights_list[0])
            self.tabs_files.setCurrentIndex(0)
            self._update_culling_summary_label()
            added_cnt = len(new_paths) if new_paths else len(paths)
            self.log_message(f"Añadidos {added_cnt} Lights (Total: {len(self.lights_list)})")

        elif tab_name == "Darks":
            new_paths = [p for p in paths if p not in self.darks_list]
            self.table_widget_darks.add_files(new_paths, meta_batch=meta_batch)
            self.tabs_files.setCurrentIndex(1)
            self.log_message(f"Añadidos {len(new_paths)} Darks (Total: {len(self.darks_list)})")

        elif tab_name == "Flats":
            new_paths = [p for p in paths if p not in self.flats_list]
            self.table_widget_flats.add_files(new_paths, meta_batch=meta_batch)
            self.tabs_files.setCurrentIndex(2)
            if hasattr(self, "lens_widget"):
                self.lens_widget.set_has_master_flat(bool(self.flats_list))
            self.log_message(f"Añadidos {len(new_paths)} Flats (Total: {len(self.flats_list)})")

        elif tab_name == "Bias":
            new_paths = [p for p in paths if p not in self.bias_list]
            self.table_widget_bias.add_files(new_paths, meta_batch=meta_batch)
            self.tabs_files.setCurrentIndex(3)
            self.log_message(f"Añadidos {len(new_paths)} Bias (Total: {len(self.bias_list)})")

        else:
            new_paths = [p for p in paths if p not in self.ground_list]
            self.table_widget_ground.add_files(new_paths, meta_batch=meta_batch)
            self.tabs_files.setCurrentIndex(4)
            active_ground_cnt = len([p for p in self.ground_list if p not in self.table_widget_ground.excluded_files])
            if active_ground_cnt >= 2 and self.combo_ground.currentIndex() != 3:
                self.combo_ground.setCurrentIndex(3)
                self.log_message(
                    f"Añadida(s) {len(new_paths)} toma(s) de Suelo (Total: {len(self.ground_list)}). "
                    "Modo suelo actualizado a 'Focus Stack de Suelo'."
                )
            else:
                if self.combo_ground.currentIndex() not in (2, 3):
                    self.combo_ground.setCurrentIndex(2)
                self.log_message(
                    f"Añadida(s) {len(new_paths)} toma(s) de Suelo. Modo suelo actualizado a 'Usar Toma de Pestaña Suelo'."
                )

    def clear_current_tab_files(self):
        idx = self.tabs_files.currentIndex()
        if idx == 0:
            self.table_widget_lights.clear_files()
            self.culling_results.clear()
            if hasattr(self, 'lbl_cull_summary'):
                self.lbl_cull_summary.setText("")
            self.current_ref_path = None
            self.clear_mask()
            self.canvas.clear_image()
            self._last_stack_geometry_corrected = False
            self._last_stack_lens_profile_name = ""
            self._pending_ai_lens_sig = None
            if hasattr(self, "lens_widget"):
                self.lens_widget.reset()
            self.log_message("Lista de Lights vaciada y máscara reiniciada.")
        elif idx == 1:
            self.table_widget_darks.clear_files()
            self.log_message("Lista de Darks vaciada.")
        elif idx == 2:
            self.table_widget_flats.clear_files()
            if hasattr(self, "lens_widget"):
                self.lens_widget.set_has_master_flat(False)
            self.log_message("Lista de Flats vaciada.")
        elif idx == 3:
            self.table_widget_bias.clear_files()
            self.log_message("Lista de Bias vaciada.")
        else:
            self.table_widget_ground.clear_files()
            self.log_message("Lista de Suelo vaciada.")

    def on_file_include_toggled(self, tab_name: str, filepath: str, is_included: bool):
        """Gestiona la inclusión/exclusión de tomas para el apilado (retrocompatibilidad)."""
        if tab_name == "Lights":
            if is_included:
                self.excluded_lights.discard(filepath)
            else:
                self.excluded_lights.add(filepath)
            self.table_widget_lights.set_excluded_files(self.excluded_lights)
            self._update_culling_summary_label()

    def _on_lights_files_changed(self, files: list):
        self._update_culling_summary_label()

    def _on_lights_selection_changed(self, excluded: set):
        self._update_culling_summary_label()

    def _on_reference_changed(self, idx: int):
        if 0 <= idx < len(self.lights_list):
            new_ref = self.lights_list[idx]
            if new_ref != self.current_ref_path:
                self.current_ref_path = new_ref
                self.load_frame_to_canvas(new_ref)
                self.log_message(f"[REFERENCIA] Base de alineación fijada: {os.path.basename(new_ref)}")

    def _on_light_file_removed(self, filepath: str):
        self.culling_results.pop(filepath, None)
        self.log_message(f"Eliminada toma de Lights: {os.path.basename(filepath)}")
        if filepath == self.current_ref_path:
            if self.lights_list:
                new_ref = self.lights_list[0]
                self.current_ref_path = new_ref
                self.table_widget_lights.set_reference_index(0)
                self.load_frame_to_canvas(new_ref)
            else:
                self.current_ref_path = None
                self.clear_mask()
                self.canvas.clear_image()
        elif not self.lights_list:
            self.current_ref_path = None
            self.clear_mask()
            self.canvas.clear_image()
            self._last_stack_geometry_corrected = False
            self._last_stack_lens_profile_name = ""
            self._pending_ai_lens_sig = None
            if hasattr(self, "lens_widget"):
                self.lens_widget.reset()
        self._update_culling_summary_label()

    def _on_light_file_double_clicked(self, row: int, filepath: str):
        self.load_frame_to_canvas(filepath)
        self.open_blink_viewer()

    def _on_ground_file_double_clicked(self, row: int, filepath: str):
        self.load_frame_to_canvas(filepath)
        self.log_message(f"[SUELO] Vista previa de suelo: {os.path.basename(filepath)}")

    def _update_culling_summary_label(self):
        """Actualiza la etiqueta de balance de calidad en la barra de cribado."""
        if not hasattr(self, 'lbl_cull_summary'):
            return
        total = len(self.lights_list)
        if total == 0:
            self.lbl_cull_summary.setText("")
            return
        active = total - len(self.excluded_lights)
        pct = (active / total) * 100.0 if total > 0 else 0
        self.lbl_cull_summary.setText(f"Aptas: {active}/{total} ({pct:.0f}%)")

    def start_culling_analysis(self):
        """Lanza el análisis paralelo de calidad estelar sobre las tomas de Lights."""
        if not self.lights_list:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Añade primero tomas de Lights para analizar.")
            return

        self.btn_cull_analyze.setEnabled(False)
        self.btn_cull_discard.setEnabled(False)
        self.btn_cull_best_ref.setEnabled(False)
        self.lbl_cull_summary.setText("Analizando calidad...")
        self.log_message(f"=== INICIANDO ANÁLISIS DE CALIDAD ESTELAR ({len(self.lights_list)} tomas) ===")

        profile = self.combo_cull_profile.currentData() or "wide_angle"
        self.culling_worker = QualityCullingWorker(
            file_paths=list(self.lights_list),
            sky_mask=self.computed_mask,
            profile_mode=profile,
            parent=self
        )
        self.culling_worker.progress_changed.connect(self._on_culling_progress)
        self.culling_worker.all_finished.connect(self._on_culling_finished)
        self.culling_worker.error_occurred.connect(self._on_culling_error)
        self.culling_worker.start()

    def _on_culling_progress(self, current: int, total: int, filename: str):
        pct = int((current / max(1, total)) * 100)
        self.lbl_cull_summary.setText(f"Analizando: {current}/{total} ({pct}%)")

    def _on_culling_finished(self, results: list):
        self.btn_cull_analyze.setEnabled(True)
        self.btn_cull_discard.setEnabled(True)

        self.btn_cull_best_ref.setEnabled(True)
        defective_count = 0
        for r in results:
            self.culling_results[r.filepath] = r
            if not r.is_recommended:
                defective_count += 1

        self.table_widget_lights.set_quality_results(self.culling_results)
        self._update_culling_summary_label()
        total = len(results)
        aptas = total - defective_count
        self.log_message(f"✓ [CRIBADO] Análisis completado: {aptas}/{total} tomas excelentes/aceptables, {defective_count} con anomalías.")

        from core.frame_culling import diagnose_session_optics
        session_optics = diagnose_session_optics(results)
        if session_optics.get("has_systematic_defect"):
            self.log_message(f"ℹ [DIAGNÓSTICO ÓPTICO] {session_optics['summary']}")

        if defective_count > 0:
            self.log_message(f"-> Pulsa 'Auto-Descartar' para excluir automáticamente las {defective_count} tomas defectuosas.")

        self.auto_select_best_reference(silent=True)

    def _on_culling_error(self, err_msg: str):
        self.btn_cull_analyze.setEnabled(True)
        self.btn_cull_discard.setEnabled(True)
        self.btn_cull_best_ref.setEnabled(True)
        self.lbl_cull_summary.setText("Error en análisis")
        self.log_message(f"[ERROR CRIBADO] {err_msg}")

    def auto_discard_defective_frames(self):
        """Desmarca automáticamente las tomas clasificadas como defectuosas."""
        if not self.culling_results:
            self.start_culling_analysis()
            return

        discarded_now = 0
        for path, res in self.culling_results.items():
            if not res.is_recommended:
                self.excluded_lights.add(path)
                discarded_now += 1

        self.table_widget_lights.set_excluded_files(self.excluded_lights)
        self._update_culling_summary_label()
        self.log_message(f"[CRIBADO] Auto-descartadas {discarded_now} tomas defectuosas (viento/nubes/foco).")

    def auto_select_best_reference(self, *args, silent: bool = False):
        """Selecciona y fija automáticamente la toma con mejor calidad estelar y menor FWHM como referencia."""
        if not self.culling_results:
            self.start_culling_analysis()
            return

        is_silent = silent or (len(args) > 0 and isinstance(args[0], bool) and args[0] is True)
        from core.frame_culling import pick_best_reference_frame
        best = pick_best_reference_frame(list(self.culling_results.values()), excluded_paths=self.excluded_lights)
        if best is None and self.culling_results:
            best = pick_best_reference_frame(list(self.culling_results.values()), excluded_paths=None)

        if not best or not best.filepath:
            if not is_silent:
                self.log_message("[REFERENCIA] No se pudo determinar una toma óptima.")
            return

        best_path = best.filepath
        if best_path in self.lights_list:
            self.current_ref_path = best_path
            self.table_widget_lights.set_reference_file(best_path)
            self.load_frame_to_canvas(best_path)
            fwhm_str = f"{best.fwhm:.2f} px" if (best.fwhm and best.fwhm > 0) else "N/D"
            score_str = f"{best.score:.1f}" if (best.score is not None and not np.isnan(best.score)) else "N/D"
            self.log_message(
                f"✓ [REFERENCIA ÓPTIMA] Base fijada: {os.path.basename(best_path)} "
                f"(Score: {score_str}, FWHM: {fwhm_str}, Estrellas: {best.star_count})"
            )

    def on_light_double_clicked(self, *args):
        selected_path = None
        if args and hasattr(args[0], 'row'):
            row = self.table_widget_lights.table.row(args[0])
            if 0 <= row < len(self.lights_list):
                selected_path = self.lights_list[row]
        if not selected_path:
            selected_path = self.table_widget_lights.selected_file() or (self.lights_list[0] if self.lights_list else None)
        if selected_path:
            self.load_frame_to_canvas(selected_path)
            self.open_blink_viewer()

    def open_blink_viewer(self):
        """Abre el visor interactivo Blink para revisar tomas a alta velocidad y cribar con teclado."""
        lights = self.lights_list
        if not lights:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay tomas cargadas para inspeccionar en Visor Blink.")
            return

        from gui.dialog_blink import BlinkDialog
        curr_idx = 0
        sel_row = self.table_widget_lights.selected_row()
        if 0 <= sel_row < len(lights):
            curr_idx = sel_row
        elif self.current_ref_path and self.current_ref_path in lights:
            curr_idx = lights.index(self.current_ref_path)

        meta_cache = getattr(self.table_widget_lights, "_metadata_cache", None)
        dlg = BlinkDialog(
            file_list=lights,
            excluded_files=self.excluded_lights,
            culling_results=self.culling_results,
            current_index=curr_idx,
            metadata_cache=meta_cache,
            parent=self
        )
        dlg.exclusion_changed.connect(self._on_blink_exclusion_changed)
        dlg.selection_applied.connect(self._on_blink_selection_applied)
        dlg.order_changed.connect(self._on_blink_order_changed)
        dlg.exec()
        if dlg.file_list != self.table_widget_lights.files_list:
            self._on_blink_order_changed(dlg.file_list)
        elif hasattr(self.table_widget_lights, "_refresh_all_rows"):
            self.table_widget_lights._refresh_all_rows()

    def _on_blink_order_changed(self, new_order: list):
        self.table_widget_lights.files_list = list(new_order)
        self.table_widget_lights._user_sorted = True
        self.table_widget_lights._refresh_all_rows()
        self.table_widget_lights.files_changed.emit(self.table_widget_lights.files_list)

    def _on_blink_exclusion_changed(self, filepath: str, is_included: bool):
        if is_included:
            self.excluded_lights.discard(filepath)
        else:
            self.excluded_lights.add(filepath)
        self.table_widget_lights.set_excluded_files(self.excluded_lights)
        self._update_culling_summary_label()

    def _on_blink_selection_applied(self, excluded_set: set):
        self.excluded_lights = set(excluded_set)
        self.table_widget_lights.set_excluded_files(self.excluded_lights)
        self._update_culling_summary_label()

    def _sync_row_inclusion_checkbox(self, filepath: str, is_included: bool):
        self.table_widget_lights.set_excluded_files(self.excluded_lights)

    def _is_lens_preview_active(self) -> bool:
        lens_w = getattr(self, "lens_widget", None)
        btn = getattr(lens_w, "btn_preview", None) if lens_w is not None else None
        return bool(btn is not None and btn.isChecked())

    def _display_ref_image(self, raw_ref: np.ndarray) -> None:
        display_img = raw_ref
        if self._is_lens_preview_active():
            cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None
            if cfg:
                from core.lens_profiles import apply_lens_correction_to_frame
                preview = apply_lens_correction_to_frame(raw_ref, cfg)
                if (preview < 0.0).any():
                    preview = np.where(preview < 0.0, 0.0, preview)
                display_img = preview
        self.canvas.load_image(display_img)
        if hasattr(self, 'canvas_footer') and display_img is not None:
            h_img, w_img = display_img.shape[:2]
            self.canvas_footer.set_image_info(w_img, h_img, "32-bit Float", "RGB")

    def load_frame_to_canvas(self, path: str):
        from gui.base_worker import run_latest_wins

        self.current_ref_path = path
        self.log_message(f"Cargando toma de referencia: {os.path.basename(path)}...")
        self.setCursor(Qt.WaitCursor)

        def _ok(img):
            self.unsetCursor()
            self._ref_canvas_raw = img
            if img is not None:
                self._display_ref_image(img)
            else:
                self.canvas.load_image(img)
            self.log_message(f"Vista previa activa: {os.path.basename(path)}")

        def _err(msg: str):
            self.unsetCursor()
            self.log_message(f"[ERROR] Al cargar {os.path.basename(path)}: {msg}")
            QMessageBox.critical(self, "Error al cargar imagen", f"No se pudo cargar {path}:\n{msg}")

        # La lectura RAW/FITS pesada va fuera del hilo UI; solo cuenta la última selección
        run_latest_wins(self, "ref_preview", lambda: load_image_as_float32(path), _ok, _err)

    def _on_lens_preview_toggled(self, enabled: bool):
        raw_ref = getattr(self, "_ref_canvas_raw", None)
        if raw_ref is None:
            return
        self.setCursor(Qt.WaitCursor)
        try:
            self._display_ref_image(raw_ref)
        finally:
            self.unsetCursor()

    def on_ground_double_clicked(self, *args):
        selected_path = None
        if args and hasattr(args[0], 'row'):
            row = self.table_widget_ground.table.row(args[0])
            if 0 <= row < len(self.ground_list):
                selected_path = self.ground_list[row]
        if not selected_path:
            selected_path = self.table_widget_ground.selected_file() or (self.ground_list[0] if self.ground_list else None)
        if selected_path:
            self.load_frame_to_canvas(selected_path)
            self.log_message(f"[SUELO] Vista previa de suelo: {os.path.basename(selected_path)}")
