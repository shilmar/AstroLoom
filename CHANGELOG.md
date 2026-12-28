# Changelog

Todas las novedades, mejoras y correcciones notables de **AstroLoom** (anteriormente *Apilator*) se documentan en este archivo.
El formato se basa en [Keep a Changelog](https://keepachangelog.com/es-ES/1.0.0/) y este proyecto se adhiere a [Semantic Versioning](https://semver.org/lang/es/).

## [0.24.0] - 2026-12-28

### Añadido
* **Empaquetado Linux AppImage, `core` sin Qt, Puente de Logs Rust y CI (`9a1b447`):**
  - Añadida generación de paquete portable **Linux AppImage**, puente de registros desde `astroloom_rs` hacia `LogHub`, desacoplamiento de `core` (`i18n` y `log_hub` sin dependencia de `PySide6`) y verificación automatizada con `ruff` + marcador `local_data` en CI.
* **GPU `WgpuSessionRs` con PCC, Bandas `row_offset` para `GpuPacer` y Especialización WGSL (`// #if`) (`astroloom_rs/src/photometry.rs`, `astroloom_rs/src/gpu/`, `gui/developer/pipeline_stages.py`, `gui/developer/tile_engine.py`, `tests/test_wave3_4_gpu_pcc_bands_spec.py`):**
  - **PCC residente en GPU (`pcc_kr`/`pcc_kb`):** añadido `compute_pcc_bg_rgb()` en Rust y soporte de ganancias fotométricas con preservación exacta de fondo neutro P10 en Stage 0 de `proxy_fused.wgsl` (`WgpuChainConfig`, `PrefixCache`, `run_developer_chain`, `run_chunked_developer_chain` y `render_tile_u8`), levantando el bloqueo de PCC en `is_state_wgpu_eligible()` y propagando `pcc_bg` global desde `compute_global_pipeline_stats()` para teselas 1:1 sin costuras.
  - **División por bandas `row_offset` en shaders WGSL:** añadidos `GpuPacer::recommended_band_rows()` y soporte `row_offset`/`row_end` bit-exacto en `deconv_rl.wgsl`, `atrous_wavelets.wgsl` y los 5 kernels $O(r)$/$O(r^2)$ de `sharpen_and_fx.wgsl` (`gauss_1ch_h/v`, `gauss_rgb_h/v`, `morph_ellipse_1ch`), manteniendo una única pasada sin sobrecoste en imágenes pequeñas/rápidas y con override `ASTROLOOM_WGPU_MAX_BAND_ROWS` para pruebas deterministas.
  - **Especialización de shaders WGSL (`// #if`, `§3.7`):** añadido `wgsl_spec.rs` con preprocesador `// #if` y caché LRU de 6 variantes compiladas en segundo plano (`SpecializedComposeCache`, con el shader completo como *fallback* instantáneo sin pausas) sobre los 5 bloques condicionales (`HAS_MASK`, `HAS_LUMA`, `HAS_TOP`, `HAS_LUT`, `HAS_BIF`) de `compose_layers.wgsl`.
* **Robustez IA (`fp16`), Micro-pulido 1:1, Deduplicación `.devloom`, *Spill* LZ4 en Historial y Coordinador RAM/VRAM (`core/ai_denoise.py`, `core/buffer_cache.py`, `core/memory_coordinator.py`, `core/project_io.py`, `gui/canvas/`, `gui/developer/`, `gui/tab_developer.py`, `tests/test_wave1_2_robustness_and_memory.py`):**
  - **Validación de finitud `fp16` en denoiser IA (`§857`):** verifica `np.isfinite(...).all()` tras cada lote ONNX de NAFNet (degradando a CPU si DirectML/GPU produce `NaN`/`Inf`), antes de cachear `_cache_starless_ai`/`_cache_ground_ai` y antes de persistir en `.devloom` (`70d959e`).
  - **Micro-pulido 1:1 en Revelador:** añadida píldora discreta `"Refinando 1:1..."` en el pie del lienzo durante el refinado de teselas/borrador y movida la extracción inicial 0.5× de `_request_zoom_100_draft_scrub` fuera del hilo UI mediante `_ZoomDraftCropWorker` con clave versionada (`70d959e`).
  - **Escalado de memoria extrema y `.devloom` ligero:** deduplicación por firma `blake2b` de máscaras/rasters idénticos al guardar `.devloom` (retrocompatible), conteo sin doble cómputo de referencias compartidas en `_estimate_history_entry_bytes`, `SpillArrayStore`/`SpillToken` LZ4 para volcar snapshots pesados antiguos de `undo_stack` sin perder pasos de historial, y nuevo `MemoryCoordinator` ligero por prioridades (`tiles 1:1` → `buffer_cache` → `undo_spill` → `onnx` → `wgpu_vram`) invocado automáticamente ante presión de RAM (`70d959e`).
* **Brillo Individual por Meteoro y Modos Creativos en Startrails (`core/meteors.py`, `gui/tab_meteors.py`, `core/startrails.py`, `gui/tab_startrails.py`, `tests/test_meteor_boost_and_startrails_creative.py`):**
  - **Brillo individual por meteoro:** añadido `flux_boost: float = 1.0` a `MeteorCandidate` y `flux_boost_map` en `compose_meteor_shower_image`, `export_meteor_layered_psd` y `render_meteor_proxy_at_time` (con re-composición en RAM de los parches ROI pre-warpeados sin releer RAWs), preservando el gradiente longitudinal de cada traza y con persistencia retrocompatible en `.meteorloom`. Expuesto en `MeteorTab` con el deslizador **`Brillo Individual`** (`0.25x`–`3.00x`, doble clic `1.00x`) y columna **`Brillo`** en la galería de culling.
  - **Modos creativos de trazas en Startrails:** ampliado `compute_comet_weights()` con los perfiles temporales `fade_in` (fundido inicial), `fade_out` (fundido final), `flash_in` (destello inicial) y `flash_out` (destello final), combinables con las curvas `linear`, `smooth` y `exponential` y expuestos en **`Estilo / Dirección`** de `StartrailsTab`.
* **CLI Headless, Exportación *Overwrite if changed* y NRGF sin Sesgo de Perfil (`Hermite`/`PCHIP`) (`core/headless_cli.py`, `run_app.py`, `core/viewer_io.py`, `gui/tab_settings.py`, `gui/developer/io_project_manager.py`, `config.default.json`, `astroloom_rs/src/eclipse/nrgf.rs`, `tests/test_ux_tools_2_2_ce.py`):**
  - **CLI headless (`python run_app.py export ...`):** renderiza y exporta proyectos `.devloom` o lotes RAW/FITS/TIFF (+ `--preset` JSON opcional) a `tiff16`, `tiff32`, `png` o `jpg` con perfil ICC sin importar `PySide6` ni levantar `QApplication`.
  - **Modo *Overwrite if changed*:** caché de firma `blake2b` (`.astroloom_export_cache.json`) para omitir renders sin cambios en lotes y comparación atómica de bytes (`atomic_write_if_changed`) que preserva el archivo y su `mtime` cuando la salida es idéntica; expuesto también como ajuste persistente **`export_overwrite_if_changed`** en **9. Configuración / Ajustes** para las exportaciones del Revelador.
  - **NRGF sin sesgo de perfil (`Hermite`/`PCHIP`):** sustituido el binning entero de 1 px + suavizado gaussiano 1D + interpolación lineal en `compute_nrgf_profiles_and_detail_rs` por anillos de 2 px centrados en su radio medio exacto $\bar{r}_k$, spline cúbico monótono de Hermite (`PchipSpline`) con desesgo de curvatura interna para $\mu(r)$ y PCHIP en $\log \sigma(r)$ sobre residuos centrados en el perfil continuo (compatible con `partial_annuli="chain"` y `valid_mask`), eliminando anillos concéntricos espurios en coronas empinadas $r^{-3}$.
  - Corregido en `core/viewer_io.py` el nombre de atributo `deconv_iterations` y el orden canónico de tintes/modos Orton en `_render_devloom_final()`.
* **Focus Peaking, Óptica Física (Bloom / Halation / Difusión) e Inpainting Libre + Control de Donante (`astroloom_rs/src/renderer.rs`, `astroloom_rs/src/nonlocal.rs`, `core/optical_fx.py`, `core/dust.py`, `gui/canvas/`, `gui/developer/`, `gui/widgets/viewer_toolbar.py`, `gui/tab_viewer.py`, `tests/test_ux_tools_2_2_abd.py`):**
  - **Focus Peaking (GPU GLSL + CPU Rust):** botón conmutable **`Foco`** (`Shift+F` en el Revelador y botón en `ViewerToolbar` / **Visor**) que resalta en verde (`#00f273`) los bordes de alto gradiente sin alterar el pipeline ni la exportación.
  - **Óptica Física en luz lineal (`core/optical_fx.py`):** nueva sección colapsable **Óptica Física (Resplandor / Halación / Difusión)** en el Revelador con selector de **Ámbito** (`Solo Estrellas`, `Fondo sin Estrellas (Starless)`, `Solo Cielo (sin suelo)`, `Imagen Completa`), compuerta suave de altas luces, dispersión multi-octava $O(N)$ de núcleo estrecho + cola larga calibrada para estrellas puntuales en sensores 24–60 MP (con margen dinámico en teselas 1:1 y relleno de frontera `pad_outside_mask`), *halación* espectral cálida/rojiza y difusión *Niebla / Pro-Mist* conservadora de energía, integrada con `DeveloperState`, Undo/Redo, presets y `.devloom`.
  - **Inpainting no local libre y parche donante interactivo:** segmentación de ROI por componentes conexos y preservación de rango HDR (`> 1.0`) en `inpaint_nonlocal_poisson_rs`, port de `pick_donor_source_rs` a Rust y exposición en `DustPanel` / `MaskCanvas` del **Pincel Trazas** (`InpaintBrushTool`, trazos normalizados compatibles con Zoom 1:1, Recorte, Undo y `.devloom`) más el botón **Nuevo Donante** (`Alt+Clic` y arrastre manual del parche cian).
* **Ajuste Fotométrico Conjunto y Viñeteado Radial Compartido en Panorámicas (`core/panorama/photometry.py`, `core/panorama/stitcher.py`, `core/panorama/models.py`, `core/panorama/__init__.py`, `gui/tab_panorama.py`, `tests/test_panorama_photometry.py`):**
  - Sustituido `cv2.detail_BlocksGainCompensator` (`uint8`, monocanal) por `solve_joint_photometry()` en `float32`: estima conjuntamente sobre los solapamientos ganancias independientes por panel y canal RGB junto al modelo radial compartido $\log V(r) = a r^2 + b r^4$ mediante IRLS con pesos Huber y descarte de outliers severos (paralaje, nubes o trazas), con regularización por canal y cotas físicas (`[0.65, 1.55]` en ganancia y realce de esquina acotado a `2.5×`).
  - Añadido `apply_photometric_vignette()` in-place por bandas de 256 filas (`O(1)` RAM) y `PanoramaSettings.vignette_auto` conectado al checkbox **Auto (Medir)** de `PanoramaTab`: en modo automático ajusta viñeteo y ganancias conjuntamente (desactivando el término de viñeteo si ya está activo `lens_config.apply_vignette`), y en modo manual aplica el deslizador de viñeteo junto a las ganancias RGB estimadas (`5360863`).
* **Toasts por Ranura y *Hover Preview* de Presets (`gui/widgets/toast.py`, `gui/tab_developer.py`, `gui/dialog_presets.py`, `gui/developer/history_presets.py`, `gui/developer/ai_workers_controller.py`, `gui/developer/io_project_manager.py`, `tests/test_toasts_and_preset_hover.py`):**
  - Añadido `ToastManager` flotante inferior-centrado, transparente al ratón (`WA_TransparentForMouseEvents`), con reemplazo por `slot` (`preset`, `pcc`, `export`, `project`), duraciones por nivel (`4 s` info/success, `8 s` warning/error), recolocado automático al redimensionar y limpieza de temporizadores en `DeveloperTab.shutdown()`.
  - Integrado `show_toast()` al guardar/aplicar/importar/exportar presets, completar o fallar calibración PCC, finalizar exportaciones y guardar proyectos `.devloom`.
  - Añadidas señales `hovered`/`unhovered` en `PresetCardWidget` y previsualización temporal con debounce de `120 ms` en `PresetManagerDialog`: previsualiza en el lienzo sin cambiar el preset seleccionado ni registrar pasos en el historial, restaura el seleccionado al salir y cancela limpiamente al refrescar, cerrar o desactivar la vista previa en vivo.
* **Reloj Global de Interacción e Hilo `"dropper"` (`core/interaction_clock.py`, `core/buffer_cache.py`, `gui/developer/render_engine.py`, `gui/developer/tile_engine.py`, `gui/widgets/mask_layers_widget.py`, `tests/test_interaction_clock_and_dropper.py`):**
  - Añadido `core/interaction_clock.py` con reloj monotónico compartido (`mark_interaction()`, `should_yield_background()`, `background_retry_delay_ms()` con backoff exponencial acotado) para que el prefetch de teselas (`_start_prefetch_ring`, `_start_background_concentric_prefetch`) y la reconstrucción de miniaturas de capas (`_on_thumb_rebuild_timeout`) cedan automáticamente ante interacción reciente sin depender de flags booleanas que puedan quedarse activas.
  - Añadido el hilo demonio `"dropper"` (`drop_async()` / `flush_dropper()`) para liberar buffers CPU descartados fuera del hilo de UI/worker en `RenderMixin._invalidate_pipeline_caches()` (tras liberar VRAM en el hilo dueño y excluyendo `QPixmap`), `TileCache.clear()` y `PipelineBufferCache.clear()`.
* **Log Estructurado por Etapa, `OutOfMemory` Tipado con Retry/Backoff/Banner, Factor Dinámico `k` y Fuzz CPU↔GPU (`astroloom_rs/src/gpu/`, `core/gpu_backend.py`, `core/io_utils.py`, `core/fits_io.py`, `gui/developer/pipeline.py`, `gui/developer/render_engine.py`, `gui/developer/history_presets.py`, `gui/main_window.py`, `tests/test_pipeline_stage_log.py`, `tests/test_gpu_oom_and_recovery.py`, `tests/test_dynamic_k_finiteness_and_fuzz.py`):**
  - Añadida `ChainTiming` en `ComputeEngine` / `WgpuSessionRs.last_chain_timing()` y `format_stage_log()` bajo `AstroLoom.Pipeline`: emite una única línea por render/exportación separando `on CPU`, `on GPU`, `queued on GPU in`, `given up on GPU after` y `between stages` (en `INFO` para exportaciones/fallbacks y `DEBUG` para previsualizaciones), sin `poll_wait` ni *readbacks* extra (`070b897`).
  - Añadido `GpuError::OutOfMemory` tipado (mapeado a `MemoryError` en Python) con `with_oom_retry` (limpia `prefix_cache`, `layer_vram_cache` y `pool` y reintenta una vez en operaciones sin estado). En Python, `handle_wgpu_error()` e `is_wgpu_backed_off(pixels)` aplican backoff exponencial por resolución (30 s → 5 min) sin desactivar la GPU para imágenes o teselas más pequeñas; los fallos de dispositivo activan `btn_retry_gpu` (**Reintentar GPU**, un único reintento permitido) junto a `lbl_gpu_fallback` en `MainWindow`.
  - Añadidos `compute_dynamic_downsample_k()` y `downsample_by_k()` en `pipeline.py` para reducir borradores de arrastre pesado por el mayor entero `k` que mantenga la imagen ≥ tamaño físico del visor (`devicePixelRatioF()`), leyendo `image_32bit` en paneles 4K mayores que `preview_proxy` y evitando re-renders duplicados al soltar sliders si el último frame completo ya aterrizó.
  - Añadida `sanitize_finite_f32()` en `core/io_utils.py` (sin copia cuando ya es finito), aplicada en `read_fits()` y `read_fits_with_bitpix()`, junto con tests fuzz deterministas de paridad CPU↔GPU y finitud (`atrous`, `denoise`, `compose_layers` y cadena completa con curvas, claridad y USM).
* **Scopes en Vivo Ponderados por Máscara y Lecturas RGB/L Ancladas (`core/histogram.py`, `gui/widgets/live_histogram.py`, `gui/canvas/readouts.py`, `gui/canvas/widget.py`, `gui/canvas/viewport_render.py`, `gui/developer/render_engine.py`, `gui/tab_developer.py`, `tests/test_scopes_and_readouts.py`):**
  - Añadido `compute_scopes()` con modos **Histograma RGB**, **Waveform** (`3 × 256 × 256`), **RGB Parade** y **Vectorscopio** (`208 × 208` Cb/Cr Rec.709 en escala log con gratícula de anillos 25 %/50 %, ejes y línea de tono piel a 123°), más el toggle **`Máscara`** (*Solo selección*) que pesa cada píxel con el valor `[0..255]` de la máscara seleccionada normalizando a la masa total y manteniendo piso `>= 1` únicamente en los extremos `0`/`255` (~6–7 ms en 1600×1066 con máscara).
  - Añadidas lecturas RGB/L ancladas (*Pinned Readouts*) vía **`Ctrl + Clic Derecho`** (conservando el clic derecho normal para Zoom 1:1): menú para añadir/quitar/limpiar puntos y alternar `RGB + L (0–255)`, `Solo L (0–255)` o `Lineal [0..1]`; arrastrables sobre el visor, muestreadas desde el buffer de vista previa/lineal sin readbacks GPU (píxel más cercano a la media 3×3), sincronizadas con Zoom/Pan y ocultas automáticamente en la mitad "Antes" del *Split View*.
* **Ergonomía de Sliders (`Shift` + zona muerta), *Hold* de Historial, *Hover* de Máscara e Histograma de Entrada en Curvas (`gui/widgets/precision_slider.py`, `gui/developer/history_presets.py`, `gui/tab_developer.py`, `gui/widgets/mask_layers/layer_list_view.py`, `gui/widgets/mask_layers/mask_definition_panels.py`, `gui/widgets/mask_layers_widget.py`, `gui/developer/canvas_tools/layer_tools.py`, `gui/widgets/curve_widget.py`, `gui/developer/render_engine.py`, `tests/test_developer_ux_curves.py`):**
  - Nueva subclase `_FineSlider(QSlider)` en `PrecisionSliderRow`: zona muerta de 4 px sin salto inicial al agarrar el tirador y ajuste fino `1/10` manteniendo **`Shift`** (re-anclando al valor recortado `[0, 1]` al pulsar/soltar en mitad del arrastre), con cierre seguro en `focusOutEvent`/`hideEvent`.
  - `_on_undo_debounce_timeout()` pospone la consolidación del historial mientras `_is_slider_pressed` esté activo (un arrastre = un paso de Undo incluso con pausas >500 ms), y `on_tab_deactivated()` limpia el estado defensivamente.
  - Previsualización temporal de máscara en rojo al pasar el ratón sobre filas de `LayerListView` (`hoveredRowChanged`, debounce de 60 ms, `compute_preview_mask_for_layer()`), restaurando el overlay previo sin alterar selección ni historial.
  - `CurveWidget` muestra ahora el histograma de **entrada** pre-curva (`_cache_ms_stretch_img`, respetando `curve_scope_idx` y propagado por la LUT RGB en `MODE_LUMA_SAT` vía `propagate_histogram_through_lut()` sin efecto peine), excluye extremos `0`/`255` al normalizar altura y desacopla las alertas de clipping (sincronizadas desde la salida en `live_histogram`).
* **Pacing Adaptativo de GPU y Transferencias CPU↔GPU en Bandas de 16 MB (`astroloom_rs/src/gpu/kernels/pace.rs`, `astroloom_rs/src/gpu/kernels/transfer.rs`, `astroloom_rs/src/gpu/kernels/mod.rs`, `astroloom_rs/src/gpu/kernels/engine.rs`, `astroloom_rs/src/gpu/kernels/stages_core.rs`):**
  - Añadido `GpuPacer` con presupuesto temporal `SUBMIT_BUDGET_S = 0.250 s` (1/8 del TDR de 2 s de Windows), crecimiento acotado a `<= 2x` el último lote y escalado por píxel/iteración; integrado en `run_rl_deconv_wgpu` y corte por tiempo en `BatchSubmitter`.
  - Añadidas `upload_f32_banded` y `readback_f32_banded_into` con doble *staging buffer* de 16 MB en *ping-pong* reciclado del `VramBufferPool`, copia paralela con Rayon en bloques de 256 KB y espera por `SubmissionIndex` para solapar DMA PCIe y empaquetado CPU (buffers `< 1 MB` mantienen la ruta directa).

### Corregido
* **Auditoría Integral del Apilador (Críticos, Altos y Medios — Bloques 1.1–1.8 y 2.1–2.15, `aee22f7`..`05418b4`):**
  - Corregidos los fallos críticos, altos y medios detectados en la auditoría del Apilador (calibración, registro, gestión de máscaras, concurrencia, limpieza de recursos y consistencia de resultados) junto a la poda de código e imports muertos del bloque 3 (`3bcaea4`).
* **Borde Hann en StarNet++, Cancelación Cooperativa en AIHorizon y Viewport GPU/Cursores (`7268ebf`, `c572672`, `4955ffd`):**
  - Corregido el desplazamiento de borde en `assemble_starnet_tiles_rs` cuando `use_hann=True`, añadido `cancel_check` cooperativo en `core/ai_horizon` / `gui/ai_workers` con emisión de `cancelled` ante `InterruptedError`, y endurecida la suite de pruebas (tolerancias medidas CPU↔GPU y marcadores `gpu`/`perf`/`local_data`).
  - Añadida copia previa del búfer de pixmap en el viewport GPU para evitar referencias colgantes (*dangling view*) y corregidos los cursores en `MaskCanvas` para mantener la mano durante paneo con `Espacio` y el cursor divisor sobre la cortina *Split View* con pinceles activos.
* **EXIF Rápido Rust en Serie, Doble Calibración en Startrails y Ciclo de Vida `rawpy` en Calibración CFA (`core/exif_utils.py`, `core/startrails.py`, `core/stacking/calibration.py`, `tests/test_exif_utils.py`, `tests/test_ola1_optimizations.py`, `tests/test_ola3_rust_kernels.py`):**
  - Corregido el desajuste de claves entre `scan_raw_metadata_rs` y `read_fast_exif()` (`f_number` → `aperture`, `focal_length` → `focal_length_mm`, `focal_length_35` → `focal_length_35mm`, `lens` → `lens_model`, `datetime` → `timestamp`), habilitada la ruta rápida para FITS y consumidos los metadatos por lote en `core/startrails.py` (`381d0fd`).
  - Eliminada la doble calibración en tomas no-RAW de `generate_startrail()` y garantizado el volcado `uint16` de `raw.raw_image` dentro de `with rawpy.imread(...)` en `_median_stack_chunked()` para evitar *use-after-free* del búfer interno de `libraw`.
* **Cancelación de Fusión en Lluvias de Meteoros (`gui/tab_meteors.py`, `tests/test_meteor_boost_and_startrails_creative.py`):**
  - El botón **`FUSIONAR LLUVIA DE METEOROS`** ahora permanece habilitado como **`DETENER FUSIÓN`** durante la carga previa del fotograma maestro y la ejecución de `MeteorWorker("fuse_meteors")`, permitiendo cancelar en ambos tramos y comprobando `_is_cancelled` entre etapas previas y antes de emitir el resultado final.
* **Revisión Integral de Reducción de Gradientes y Contaminación Lumínica en el Revelador (`core/background_extraction.py`, `core/stretch.py`, `core/light_pollution.py`, `astroloom_rs/src/developer.rs`, `gui/developer/panels/panel_light_pollution.py`, `gui/developer/ai_workers_controller.py`, `gui/developer/canvas_tools/pipettes.py`, `gui/developer/render_engine.py`, `tests/test_background_extraction.py`, `tests/test_light_pollution.py`):**
  - **Auto Gradiente 1-Clic (ABE) y DBE Manual (RBF):** sustituido el umbral fijo de luminancia (`>= 0.85`) y el P25 por canal por rejilla `12×9` con caja adaptativa a la resolución, exclusión directa de suelo por fracción de máscara (`>= 75%`), mediana por *kappa-sigma clipping*, descarte de estructura local (MAD sin pendiente lineal anclada al P30) y *sigma-clipping* espacial iterativo asimétrico (escala en mitad inferior + exceso de canal dominante). Cambiados ABE y DBE manual de `multiquadric (smoothing=0.15)` a `thin_plate_spline (smoothing=0.015)` con pedestal neutro de cielo oscuro (P20) en modo sustracción, y añadido registro del conteo de muestras limpias/descartadas en el log.
  - **Extracción Polinómica (Grado 1 y Grado 2):** eliminado el recorte `[p5, p60]` en `extract_background_polynomial()` (que descartaba la propia cúpula de LP) en favor de 4 pasadas de *sigma-clipping* asimétrico conjunto en RGB, pedestal neutro P20 y mezcla directa con `sky_mask` (sin el `GaussianBlur` de 27 px que sangraba halos hacia el suelo).
  - **Cúpula 2D Paramétrica (Python + Rust):** añadido suelo suave no recortado en modo *Sustracción Física* (rango ampliado a `0.25×` preservando estrellas sin clipear cielo lineal oscuro a negro) y protección suave de altas luces en *Atenuación Suave* con paridad exacta `apply_parametric_light_pollution_rs` ↔ Python; corregido `estimate_light_pollution_center()` mediante apertura morfológica anti-estrellas y convolución normalizada con `BORDER_REPLICATE` (evita el sesgo hacia arriba/adentro causado por los ceros del suelo); pipeta *Muestrear Color* actualizada a mediana `11×11`; corregida la desincronización de `panel_lp.set_center()` tras *Auto-Detectar* / *Pinchar Centro* y completadas las claves LP en las firmas de caché de `render_engine.py`.
* **Estabilidad de Tests de Timing GPU y Throughput de Meteoros (`tests/test_pipeline_stage_log.py`, `tests/test_meteor_config_threads.py`):**
  - `test_wgpu_session_reports_last_chain_timing()` ya no exige `sess.last_chain_timing() is None` (el singleton compartido `WgpuEngine` conserva el timing de tests GPU previos en el mismo proceso); ahora valida la transición respecto al valor previo e invariantes de tiempos.
  - Ajustado el umbral *end-to-end* de `test_meteor_real_dataset_throughput()` de `4.5` a `3.0` fps (40 RAW + alineación Tier 2 oscilando entre `3.78` y `5.24` fps según caché de disco/CPU).
* **Relleno Local de Horizonte, MTF de Cielo y Solape Opcional en StarNet / NAFNet (`core/ai_denoise.py`, `core/starnet_onnx.py`, `gui/widgets/mask_layers/special_layers_panels.py`, `gui/widgets/mask_layers_widget.py`, `gui/developer/ai_workers_controller.py`, `tests/test_ai_tiling.py`, `tests/test_horizon_integration.py`):**
  - Añadido `_fill_ground_for_inference()` en `core/ai_denoise.py`: extrapola el color local del cielo hacia el suelo mediante desenfoque gaussiano iterativo normalizado (a resolución reducida) antes de la inferencia de bloques que cruzan el horizonte, evitando costuras rectangulares y halos cromáticos en las copas de árboles o siluetas. En NAFNet activa `match_noise=True` en suelo profundo (`mask <= 0.05`) para igualar la varianza del cielo real y transfiere únicamente el residuo de ruido en la franja suave (`mask < 0.99`), manteniendo el suelo final intacto al bit.
  - Reutilizado `_fill_ground_for_inference(..., match_noise=False)` en `core/starnet_onnx.py` en lugar de la mediana global `bg_color`, eliminando los halos residuales de borde en `stars.png`, y calculado `(bp, m)` de MTF en modo lineal únicamente sobre píxeles válidos de cielo (`mask > 0.5` y `max(RGB) > 1e-4`).
  - Añadido el checkbox opcional **`Mayor solape NAFNet (128 px, anti-costuras)`** (`chk_sl_ai_high_overlap`, desactivado por defecto) en Columna 3 → `Fondo Nebular (Starless)` bajo `Reducción Ruido:`, que eleva el solapamiento de NAFNet de `64` a `128 px` cuando se necesita suavizar transiciones complejas.
  - Añadidos tests de regresión `test_nafnet_fills_ground_locally_in_horizon_tile` y `test_run_starnet_onnx_fills_ground_locally_without_global_cliff`.
* **Ocultado Checkbox `Invertir` en Capas de Pincel y Migración `.devloom` (`gui/widgets/mask_layers_widget.py`, `core/project_io.py`, `tests/test_project_io.py`):**
  - Ocultado y deshabilitado `chk_layer_invert` cuando `layer.mask_type == MASK_TYPE_BRUSH` para evitar duplicidad y cancelaciones con el botón **Invertir** (`Ctrl+I`) del panel de pincel (el resto de capas mantienen el checkbox para invertir su selección base).
  - Añadida migración automática al cargar proyectos `.devloom` en `load_devloom_project()`: si una capa `brush` llega con `inverted=True`, `brush_mask` presente y `limit_mask` en `"none"`, hornea `1.0 - brush_mask`, establece `inverted=False` y alterna `brush_mode` (`paint` ↔ `erase`), cubierto por `test_legacy_inverted_brush_mask_migrated_on_load`.
* **Ocultado Selector `Limitar a:` en la Capa de Estrellas (`gui/widgets/mask_layers/mask_definition_panels.py`, `gui/widgets/mask_layers/layer_list_view.py`, `core/mask_layers/masks.py`, `core/mask_layers/composer.py`, `tests/test_developer_layer_sync.py`):**
  - Retirado `MASK_TYPE_IMAGE_STARS` de `_LIMITABLE_MASK_TYPES` para ocultar el desplegable **`Limitar a:`** y su *badge* cielo/suelo únicamente en la capa **Estrellas** (el resto de capas lo conservan).
  - Ignorado `limit_mask` para `MASK_TYPE_IMAGE_STARS` en `compute_layer_mask()` y en las rutas GPU/CPU de `composer.py` para que la capa actúe siempre sobre la imagen entera incluso en proyectos antiguos que guardasen `sky` o `ground`.

### Cambiado
* **Refactorización Arquitectónica del Revelador y Monolitos `core` (`2803efc`):**
  - Migrados los 6 mixins de `DeveloperTab` a composición pura sobre `QWidget` con controladores explícitos (`LayerSyncController`, `AIWorkersController`, `ProjectIOController`, `CanvasToolsController`, `HistoryPresetsController` y `RenderController`) y entrega `QueuedConnection` en el worker de borrador 1:1.
  - Divididos los monolitos `core/stacking.py`, `core/meteors.py` y `core/eclipse_collage.py` en subpaquetes estructurados (y extraído `core/panorama/blending.py`), manteniendo compatibilidad completa mediante re-exports en `__init__.py`.
* **Optimización del Apilador y Sub-stacking (Bloques 4.1–4.8, `c9650cc`, `6727937`, `2987946`):**
  - Decodificación RAW única en sub-stacking, caché `clean_sky` y espera `FIRST_COMPLETED`; precalculado de pedestales, detección de estrellas por LUT, ingesta asíncrona, *clamp* *in-place* y lectura en una sola pasada de `data_view` en `kappa_sigma_kernel` (Rust).
* **Optimización Integral del Apilador, Startrails y Lluvias de Meteoros — Olas 1–3 (`astroloom_rs/src/{stacking,streaming_io,meteors,lib}.rs`, `astroloom_rs/src/spatial_filters/{blur,horizon}.rs`, `core/stacking/`, `core/substacking.py`, `core/startrails.py`, `core/meteors/`, `core/panorama/geometry.py`, `core/io_utils.py`, `core/work_gate.py`, `gui/worker.py`, `gui/stacker/`, `gui/tab_startrails.py`, `gui/tab_meteors.py`, `gui/widgets/lens_profile_widget.py`, `tests/test_ola{1,2,3}_*.py`):**
  - **Ola 1 y limpieza §2.2 (`00965dc`, `beb0279`):** podados fallbacks muertos y aliases obsoletos del Apilador; SDF precalculado + composición *in-place* en `substacking.py` y `compose_three_region_with_anti_ghosting`; `build_eroded_star_mask` y arrays en memoria compartida con propagación `icc_profile` en `StackingWorker`; eliminado popup modal bloqueante al finalizar Sub-stacking; *resize* previo a composición en Time-Lapse de Startrails; *true LRU* + deduplicación *in-flight* + pre-siembra en `ThreadSafeFrameCache`, deformación solo de ROI en PSD de meteoros y *culling* de proxy en RAM sin reconstrucción completa.
  - **Ola 2 — Desbloqueo asíncrono Qt y control de concurrencia (`9deebfe`):** `LensProfileWidget.detect_from_image_async()`, `AIHorizonWorker(lens_config=...)`, `limit_opencv_threads()` y `AsyncVideoFrameWriter` en Startrails/Sub-stacking; migración a workers asíncronos de envíos al Revelador, proyectos `.meteorloom`/`.stackloom`, máscaras IA, retoque de color y preview de lente/tiempo virtual; progreso y cancelación en `stream_stack_auto` y calibración de `substacking.py`; `WorkGate` en Startrails, Culling y Meteoros; paralelización de *Focus Stack* de suelo, Tier 1/3 de astrometría y productor-consumidor agrupado por archivo en `compose_meteor_shower_image`.
  - **Ola 3 — Kernels nativos Rust (`astroloom_rs`):** tiling L1 (`64` elementos) en `kappa_sigma_kernel`/`percentile_kernel`/`median_kernel`, nuevo `median_kernel_u16` con binarios CFA `uint16` (50% menos I/O y RAM), `prepare_star_detection_u8_rs` (reutilizando `gray_u8` en alineación), `accumulate_weighted_window_inplace_rs` y paralelización + submuestreo 4× de `compute_sky_ground_weights` (`horizon.rs`); `ground_acc` `float32` fusionado en `accumulate_startrail_step_rs`, `blend_sky_ground_inplace_rs`, `recover_star_trail_colors_rs` con `scratch::take` y `fast_gaussian_blur_2d` O(1), `extract_dilated_stars_rs` (dilatación elíptica dispersa) y `replace_streaks_rs`; rebanado por filas activas + paso homográfico incremental en `blend_meteor_capsule_lighten_rs`, lectura RGB en una pasada en `estimate_channel_percentile_rs`, proyección O(1) en `merge_collinear_segments_rs`, kernels fusionados `extract_meteor_net_patch_rs` y `meteor_detect_preprocess_rs`, y `ndarray int32` directo en `build_star_asterisms`.
  - **Ola 4 — Poda de código muerto en Startrails (§2.1, `30f05e3`) y Meteoros/Rust (§2.2) (`core/startrails.py`, `gui/tab_startrails.py`, `core/meteors/`, `gui/tab_meteors.py`, `astroloom_rs/src/meteors.rs`, `tests/test_ola1_optimizations.py`):** en Startrails se eliminaron métodos duplicados (`add_darks_files`, `_on_load_darks_clicked`), `_refresh_darks_table`/`_refresh_flats_table`/`_refresh_calibration_list`, `lbl_view_status`, `_apply_styles`, 6 `QLabel` ocultos, 9 aliases legacy, 21 imports muertos, `gc`, contadores write-only, guardias `HAS_RUST` y la rama inalcanzable `ref_frame is None` (`+31 / -137`). En Meteoros se eliminaron `MeteorSessionConfig`, `HAS_RUST = True` y guardias `hasattr`, el fallback Python muerto de `merge_collinear_segments`, 13 re-exports internos sin uso en `core/meteors/__init__.py`, el alias `btn_save_psd`, imports muertos y el Caso 2 redundante de `blend_meteor_capsule_lighten_rs` en Rust (`+25 / -162`), actualizando `test_detect_streaks_skips_unconditional_timestamp_read` (`101 passed`, `39 passed` en `cargo test --lib`). Se conservan por compatibilidad o cobertura `min_streak_length`, `max_length_px`, `meteor_positive_diff_and_stats_rs` y los campos `.meteorloom` de `MeteorCandidate`.
  - **Mejoras §3 del Apilador — Bloques A y B (`5e68249`, `astroloom_rs/src/streaming_io.rs`, `core/stacking/io.py`, `core/stacking/calibration.py`, `gui/stacker/mask_and_project.py`, `gui/dialog_metadata_inspector.py`, `tests/test_streaming_io.py`, `tests/test_metadata_inspector.py`, `tests/test_stacker_critical_fixes.py`):** escaneo unitario `scan_raw_metadata_rs` en `get_raw_cfa_dimensions`/`get_image_dimensions`, reutilización de búfer de 256 KB por hilo con `map_init` en `scan_raw_batch_metadata_rs`, prefetch I/O de franjas en `_median_stack_chunked` con cancelación y limpieza segura de `mmap`, y migración fuera del hilo UI de `apply_direct_brush`, `expand_ground`, `save_mask`, `load_mask` (`run_callable_task_modal`) y `MetadataInspectorDialog._load_source_index` (`run_latest_wins`).
* **Reducción de Operaciones por Deslizador en el Revelador y Readback GPU `u8` para Vista Fit (`gui/canvas/viewport_render.py`, `gui/developer/render_engine.py`, `gui/developer/history_presets.py`, `gui/developer/panels/panel_starnet.py`, `gui/developer/pipeline_stages.py`, `gui/widgets/curve_widget.py`, `core/ghs.py`, `astroloom_rs/src/gpu/`, `tests/test_ui_audit_verification.py`):**
  - **Lote A (`ae24707`):** `MaskCanvas.load_image()` omite `render_canvas_frame_rs()` y `QPixmap.fromImage()` en viewport GPU marcando `_base_pixmap_stale = True` y evita copias `np.ascontiguousarray` redundantes (`4.64 → 3.11 ms` en `f32`); `_do_update_stretch_preview()` captura `DeveloperState` una sola vez por tick (`3 → 1` llamadas, `3.91 → 2.93 ms`) y corta temprano si `image_32bit is None`; conectados `interaction_started`/`interaction_finished` de `panel_starnet`, `panel_dust` y `curve_widget.interactionStarted` (solo al arrastrar nodos) para habilitar modo borrador y pausar histogramas de curva durante el arrastre; `_cache_ms_linear_*` en WGPU Fit solo se invalida cuando cambia `key_linear`.
  - **Lote B:** `compute_ghs_lut()` en `core/ghs.py` usa `@lru_cache(maxsize=16)` marcando la tabla como `writeable=False`, evitando recalcular 65 536 floats en cada tick cuando no cambian parámetros GHS (`build_wgpu_chain_config`: `1.10 → 0.02 ms`, **58.8×**).
  - **Lote C:** añadido `ghs_sig` opcional (`blake2b` 64 bits sobre `(sp, d, b, hp, lp, bp, 65536)`) en `WgpuChainConfig` / `prefix_cache.rs` con fallback por contenido; añadido kernel WGSL `pack_rgb_u8` (`stretch_and_resample.wgsl`) + `run_resident_chain_u8` / `readback_u8_packed` / `WgpuSessionRs.run_developer_chain_u8` para devolver `uint8` directamente solo en visualización Fit sin capas activas (`return_u8=(not active_layers)`), manteniendo 100 % `float32` en el procesado interno, composición con capas y exportación. Paridad `u8` vs `f32`: `max_diff=0`.
  - **Benchmark `FPS_audit.devloom` (RTX 4060 Vulkan):** `WGPU GHS sharp tick` `8.49 → 6.94 ms` (`readback_ms` `7.38 → 6.47 ms`), `canvas.load_image` con viewport GPU `4.64 → ~0.005 ms` (`u8`), reduciendo el tick completo Fit GHS+WGPU+GPU-viewport de `~13.1 ms` (~76 FPS) a `~6.95 ms` (~144 FPS).
  - Normalizada la comparación `uint8 → float32` en los tests de paridad de `test_ui_audit_verification.py`.
* **Optimización del Revelador y Entrada Progresiva en Zoom 1:1 (`astroloom_rs/src/`, `core/`, `gui/developer/`, `tests/`):**
  - **Tokens de versión y claves VRAM por recorte (`f61b048`, `e3d925d`, `5918da8`):** `TileCache` guarda `_milestone_versions` (`get_milestone_version()`), `apply_developer_pipeline` / `run_composition_and_layers_stage` propagan `spatial_base_version` y `stretched_stars_version` (desde `_stars_ver_map` en `render_engine.py` y `pre_stars_ver` en `tile_engine.py`), y `vram_token_id()` incluye `crop_rect` opcional para reutilizar `base_key`/`st_key` en VRAM sin colisiones entre recortes del mismo tamaño. Además `compute_global_pipeline_stats()` muestrea `airlight_p95` y `ond_pedestal` con `[::4, ::4]` (`44.9 → 20.6 ms`).
  - **Kernels Rust/WGSL fusionados (`e3d925d`, `64da1ac`, `5130c9f`):** `suppress_horizon_halos_rs` añade pre-escaneo `row_state` (salta bandas puras de cielo/suelo), `offsets` ordenados por distancia y `scratch::take` (`16.1 → 9.7 ms`); `fast_guided_filter_rs` migra a `scratch::take` y se añaden `refine_mask_guided_cross_rs` (`42.0 → 10.5 ms`) y `apply_texture_clarity_rs` (`29.9 → 7.2 ms`) con paridad `< 1e-5`; `deconv_rl.wgsl` incorpora pases separables 1D+1D (`rl_sep_h`, `rl_sep_v_ratio`, `rl_sep_v_update`) con `init_copy` fusionado y umbral GPU en `core/deconvolution.py` reducido a `1_000_000` px / `iterations >= 3` (`deconv RL` Preview: `35.3 → 25.0 ms`; kernel puro Gaussian `15×15`: `22.5 → 13.2 ms`).
  - **Poda de trabajo muerto y onda progresiva en Zoom 1:1 (`0aeb5d7`, `73861d8`):** `gnd_dn` clásico y su mezcla operan solo sobre filas de suelo (`±32 px`); eliminada la condición muerta `gnd_dn` del paso 5 y añadidos *early-exits* para tiles puros de cielo/suelo en `lp`, paso 5, curvas con ámbito, `contrast_starless`, `RL` (`stars_only` sin estrellas), `render_stars_layer`, `sharp`, `clarity_log`/`texture_log` y `antihalo`; `composer.py` omite capas con máscara vacía y cachea LUTs de 4096 floats bajo `_MASK_CACHE_LOCK`, mientras `_STATIC_MASK_NONEMPTY` evita reescanear máscaras cacheadas (`_try_build_layer_specs` caliente: `2.66 → 0.71 ms`). `AsyncTileManager` emite una onda intermedia al completar la mitad central de teselas únicamente en la entrada inicial a Zoom 1:1 (`emit_incomplete=True`), manteniendo *pan* y *scrub* atómicos.
  - **Benchmark `FPS_audit.devloom` (RTX 4060, `scripts/benchmark_developer.py` actualizado con tokens de versión y ruta Rust real en `graded`):** *Scrub* capa TOP Preview `43.1 → 9.3 ms` (**107 FPS**), *Scrub* capa TOP Zoom 1:1 (con `spatial`) `47.3 → 8.7 ms` (**115 FPS**), *Scrub* capa TOP Zoom 1:1 (8 teselas) `132.0 → 18.6 ms` (**53.7 FPS**), entrada fría 8 teselas `377.2 → 179.5 ms` (*warm-mask* `147.6 → 107.2 ms`), `Texture Clarity` `29.9 → 7.3 ms`, `Refinar bordes` `42.0 → 10.5 ms`, `anti-halo` `16.1 → 9.8 ms`, `graded` (alineado a Rust) `46.0 → 4.2 ms`.


## [0.23.0] - 2026-12-21

### Cambiado
* **Tokens de Caché Estrictamente Versionados en Capas y VRAM (`core/mask_layers/cache.py`, `core/mask_layers/model.py`, `core/mask_layers/constants.py`, `core/mask_layers/masks.py`, `core/mask_layers/composer.py`, `gui/developer/`, `gui/tab_developer.py`, `tests/test_points_10_and_12.py`):**
  - Eliminada la heurística de 5 píxeles y `id()` en `_array_cache_token` / `vram_token_id` (que podía generar *stale hits* en CPU y en `WgpuSessionRs.layer_vram_cache` ante mutaciones in-place o reutilización de direcciones tras GC). Sustituida por `next_array_version()` + `(shape, dtype, strides)` y el sentinela `_UNCACHEABLE` para buffers sin versión explícita.
  - Añadidos contadores monotónicos `image_data_version` y `custom_mask_version` en `MaskLayer` (excluidos de JSON/`to_dict()`), `set_custom_mask()`, `_STATIC_MASK_VERSIONS` para máscaras estáticas en GPU y el descriptor `_VersionedArrayField` en `DeveloperTab` para los buffers propietarios.
  - Añadidos `target_scope`, `full_image_shape` y `pipeline_version` a `_compute_subcomposite_key`, congelación `setflags(write=False)` en las salidas almacenadas en caché, y sustitución de `id(layer.image_data)` por `image_data_version` en `_cached_resized`.
* **Unificación de Orden de Capas con `pipeline_version` en `.devloom` y Bloqueo de Fondo (`core/project_io.py`, `core/mask_layers/composer.py`, `gui/developer/developer_state.py`, `gui/developer/history_presets.py`, `gui/developer/io_project_manager.py`, `gui/widgets/mask_layers_widget.py`, `gui/tab_developer.py`, `tests/test_points_10_and_12.py`):**
  - Añadido `pipeline_version` al manifiesto `.devloom` (`1` por defecto al abrir proyectos antiguos sin el campo, `2` en sesiones nuevas), `DeveloperState` y `DeveloperTab`.
  - En **Revelador v2**, `_try_build_layer_specs`, `apply_all_mask_layers` y `get_canvas_below_layer` evalúan siempre de abajo hacia arriba (*bottom-up*, coincidiendo con la lista UI y la exportación PSD), con `_SUBCOMPOSITE_CACHE` y recorte `[0, 1]`. Los proyectos **v1** sin capas de imagen conservan el orden legado *top-down*.
  - Añadido el botón **`Migrar a Revelador v2 (orden inferior→superior)...`** (visible solo cuando `pipeline_version < 2`) con diálogo de confirmación de posibles cambios visuales, reordenación de capas de ajuste situadas por debajo del fondo e integración completa con Deshacer/Rehacer (`Ctrl+Z` vuelve a `v1`).
  - Bloqueado el fondo (`image_base` / `image_starless`) en la parte inferior de la pila en `_move_selected_up`, `_move_selected_down`, `_duplicate_selected` y `add_raster_layer` (manteniendo intacta la carga de proyectos `.devloom` antiguos).
* **Incrustación Automática de Imagen Base en `.devloom` para Temporales de Transferencia (`gui/developer/io_project_manager.py`, `tests/test_project_io.py`):**
  - Añadidos `_TEMP_EMBED_BASE_FILENAMES` y `_should_embed_base_image()` para incrustar `image_32bit` en el hueco existente `base/cropped_base.png` (PNG de 16 bits, sin cambios de esquema) cuando la sesión procede de temporales de transferencia sobrescribibles o en `%TEMP%`: `eclipse_hdr_base_32bit.tif`, `eclipse_processed_32bit.tif`, `eclipse_collage_temp_developer.tif`, `startrail_processed_32bit.tif`, `meteoros_transferencia_dev.tif` y `astroloom_panorama_*.tif` (evitando desalineaciones o estiramientos al sobrescribir el TIFF externo o limpiar `%TEMP%`).
  - Añadido `_has_embedded_base` en `DeveloperTab` para conservar la base incrustada al re-guardar; al abrir un `.devloom` con `base/cropped_base.png`, `load_project()` la usa directamente sin leer el TIFF externo ni solicitarlo si fue eliminado o movido.


### Añadido
* **Inspector Flotante de Metadatos FITS / EXIF / `.devloom` (`gui/dialog_metadata_inspector.py`, `core/viewer_io.py`, `gui/icons.py`, `gui/developer/canvas_tools/toolbar.py`, `gui/developer/io_project_manager.py`, `gui/tab_developer.py`, `gui/stacker/ui_panels.py`, `gui/stacker/files_culling.py`, `gui/dialog_blink.py`, `tests/test_metadata_inspector.py`):**
  - Añadido `MetadataInspectorDialog` (ventana flotante no modal de solo lectura) con tira superior resumen (`extract_metadata_summary`: `EXPTIME`, `GAIN`, `ISO`, `CCD-TEMP`, `FILTER`, `DATE-OBS`, `RA`/`DEC`, cámara/lente, `Versión pipeline`, etc.), buscador en vivo, tabla `Grupo / Campo / Valor`, botón **Copiar** (fila seleccionada o tabla filtrada en TSV) y cierre con `Esc`.
  - Integrado en el **Revelador** (botón **`Info`**, atajo **`Alt+I`**, selector **`Imagen origen` / `Proyecto .devloom`** y refresco automático al cargar imagen o proyecto), en el **Apilador** (botón **`Info / FITS`** sobre la pestaña activa: `Lights`, `Darks`, `Flats`, `Bias` o `Suelo`, sincronizado con la fila seleccionada) y en el **Visor Blink** (botón **`Info / FITS`**, atajo **`I`**, actualización al cambiar de fotograma y cierre limpio).
  - Corregido `_read_fits_header_cards()` en `core/viewer_io.py` para soportar tarjetas **`HIERARCH`**, continuación multilínea **`CONTINUE`** y desescapado de comillas simples **`''`**, y añadido **`Versión pipeline`** en la lectura de manifiestos `.devloom`.
* **Auto-STF 1 Clic no Destructivo en el Revelador (`gui/developer/canvas_tools/toolbar.py`, `gui/developer/render_engine.py`, `gui/developer/io_project_manager.py`, `gui/developer/history_presets.py`, `gui/tab_developer.py`, `tests/test_developer_auto_stf.py`):**
  - Añadido el botón conmutable **`Auto-STF`** en la barra superior del lienzo del Revelador reutilizando `calculate_mtf_params(..., target_background=0.20)` y `compute_combined_stf_lut` sobre `canvas.update_display_u16_lut` para inspeccionar tomas lineales FITS/RAW solo en pantalla sin alterar los deslizadores, `DeveloperState`, el historial ni la exportación.
  - Compatible con **Fit**, **Zoom 1:1** (recortando `image_32bit` con los `(bp, mtf)` globales) y **Split View** (izquierda lineal identidad vs. derecha Auto-STF), con etiqueta `Auto-STF (solo pantalla)` en el pie del lienzo, limpieza automática al cargar/restablecer sesión y salida limpia ante cualquier edición real de revelado.
* **Fusión de Capas en Nueva Capa — *Stamp Visible* (`gui/widgets/mask_layers_widget.py`, `gui/developer/io_project_manager.py`, `gui/tab_developer.py`, `tests/test_stamp_visible.py`):**
  - Añadido el botón de icono **`Estampar visible`** en la barra de acciones de capas y el atajo **`Ctrl+Alt+Shift+E`**.
  - Extraído `_compose_export_base_and_mask()` (compartido con `_execute_export_job`) y añadido `compute_stamp_visible_image()` / `stamp_visible_layer()` ejecutado en `CallableTaskWorker` a resolución nativa: compone hasta el final de la etapa 14 (`mask_layers`) omitiendo las etapas post-capa 14b–16 (`sharp_amount`, ondículas, `clarity_log`/`texture_log`, `gnd_antihalo_val`, `dust_visualize`) para evitar doble aplicación al insertar la capa `MASK_TYPE_IMAGE_RASTER` (`normal`, opacidad `1.0`) en `position=0`.
  - Avisa en el registro si la capa estampada supera 500 MB (p. ej. ~720 MB en 60 MP) y se protege contra doble ejecución concurrente.
* **Nuevos Presets Adaptativos v1.2 de Fábrica (`core/developer_presets.py`, `tests/test_presets_system.py`):**
  - Añadidos 3 presets integrados al final de `get_builtin_presets()`: **`Núcleo Sagitario Dorado (Adaptativo)`** (`builtin_sagittarius_core_gold`), **`Paisaje Nocturno Equilibrado (Adaptativo)`** (`builtin_nightscape_balanced`, sin requerir StarNet++) y **`Vía Láctea Invernal / Cygnus (Adaptativo)`** (`builtin_winter_milky_way_cool`), todos con `auto_mtf=True`, `target_scope="all"`, `texture_clarity`/`clarity_log` y cobertura de validación en `test_builtin_adaptive_v12_presets_resolve_cleanly`.
* **Auto-nivelación de Horizonte y Regla Interactiva de Nivel en el Recorte del Revelador (`core/masking.py`, `gui/developer/panels/panel_crop.py`, `gui/developer/canvas_tools/crop.py`, `gui/canvas/crop_tool.py`, `gui/canvas/widget.py`, `gui/tab_developer.py`, `tests/test_horizon_autolevel.py`):**
  - Añadido el botón **`Auto-nivelar`** en `CropToolbar` respaldado por `estimate_horizon_angle()`: cuando existe máscara de cielo (`proxy_mask` / `current_mask`), extrae la transición subpíxel `0.5` cielo→suelo por columna a resolución reducida ($\le 512\text{ px}$) y ajusta la recta dominante con RANSAC determinista (`_fit_horizon_ransac`) para ignorar picos montañosos o árboles puntuales; sin máscara, aplica estirado por percentiles, apertura morfológica `5×5` para atenuar estrellas, Canny y `cv2.HoughLinesP` filtrado a `±25°` con mediana ponderada por longitud.
  - Añadido el botón conmutable **`Regla`** (y atajo directo **`Ctrl + arrastrar`** en el lienzo dentro del modo Recorte) para trazar una línea guía estilo Lightroom sobre el horizonte o una referencia vertical: `compute_level_line_delta()` detecta automáticamente el eje más próximo (`H` o `V`), muestra la corrección en vivo (`H: ±X.X°` / `V: ±X.X°`) y suma el delta al ángulo actual (`crop_angle`), permitiendo afinado iterativo en múltiples trazos.
* **Panel de Historial Visual y Salto Multi-Paso en el Revelador (`gui/developer/panels/panel_history.py`, `gui/developer/history_presets.py`, `gui/tab_developer.py`, `gui/developer/canvas_tools/crop.py`, `gui/icons.py`, `locales/`, `tests/test_developer_history_panel.py`):**
  - Añadida la sección plegable **`Historial`** (cerrada por defecto, situada encima del histograma RGB en vivo) con lista cronológica desplazable (`QListWidget`), indicador del estado actual (`●`), visualización atenuada de pasos disponibles para rehacer (`redo_stack`) y botón contextual **`Deshacer / Rehacer N pasos hasta aquí`** (más doble clic directo).
  - Implementado etiquetado automático legible por operación (`_describe_state_diff()`, `_PARAM_META`, `_get_history_entry_label()`) y coalescencia de ajustes consecutivos sobre el mismo parámetro escalar (o atributo escalar de capa / canal de curva) en un único paso, limpiando pasos redundantes al volver al valor previo.
  - Implementado `jump_to_history()` para retroceder o avanzar múltiples pasos de golpe: colapsa rachas paramétricas consecutivas en un único `_restore_state()` y ejecuta secuencialmente con `defer_render=True` las operaciones especiales (`crop`, `bg_extract`, `lens_correction`, `starnet_separation`, `starless`, `mask`, `preset`) antes de realizar un único refresco de proxy, lienzo e histograma.
* **Focus Stack de Suelo en el Apilador (`core/stacking.py`, `gui/worker.py`, `gui/widgets/series_table_widget.py`, `gui/stacker/`, `locales/`, `tests/test_ground_focus_stacking.py`):**
  - Añadido el modo **`Focus Stack de Suelo (Pestaña Suelo)`** en `combo_ground` (activo en `Trípode Fijo`; inhabilitado en `Star Tracker`), auto-seleccionado al cargar $\ge 2$ tomas activas en la pestaña **Suelo**.
  - Incorporada la columna de casillas **`Usar`** en `SeriesFilesTableWidget(mode="ground")` con persistencia de exclusiones (`excluded_ground`) en `.stackloom`.
  - Implementado `focus_stack_ground_frames()`: evaluación de nitidez (Laplaciana sobre luminancia suavizada vía `cv2.cvtColor`) restringida a `1 - sky_mask` con banda de seguridad en el horizonte, alineación afín ECC (`cv2.WARP_INVERSE_MAP`) para compensar *focus breathing*, actualización *in-place* con `np.copyto` y fusión en pirámide Laplaciana acelerada en Rust mediante `astroloom_rs.MultiBandBlenderRs` (con respaldo OpenCV/NumPy y caché temporal `.bin` para mantener memoria $O(1)$).
* **Exportación Comparativa para Redes y Divulgación en `WebExportDialog` (`gui/dialog_web_export.py`, `gui/developer/io_project_manager.py`, `gui/tab_panorama.py`, `tests/test_ui_audit_verification.py`):**
  - Añadido el bloque **`Comparativa / Redes (Opcional)`** con salida en **Imagen partida 50/50 (Vertical / Horizontal)** con línea divisoria opcional (`build_split_comparison_image`) y **Carrusel de 2 imágenes** sincronizadas en dimensiones, enfoque, perfil ICC sRGB y calidad.
  - Soportadas las variantes **`Foto limpia vs Anotaciones (Plate Solver)`** (Revelador y Panorámica), **`Sin revelar (Base lineal) vs Revelado`** (Revelador) y **`Toma única externa`** (`load_external_compare_image` con auto-estirado MTF si la entrada es lineal).
* **Modo Portable Autocontenido y Migración (`core/config_manager.py`, `core/log_hub.py`, `core/lens_profiles.py`, `gui/tab_settings.py`, `run_app.py`, `build_exe.bat`, `.github/workflows/release.yml`):**
  - Unificada la detección de modo portable (`is_portable_mode()` vía `portable.flag` o `ASTROLOOM_PORTABLE=1`) manteniendo `config.json`, `logs/`, `models/`, `lens_profiles/`, `presets/` y rutas de trabajo relativas dentro de la propia carpeta de la aplicación.
  - Añadida la inclusión automática de `portable.flag` y `presets/` en el paquete portable, apertura directa de imágenes y proyectos desde línea de comandos / «Abrir con...» (`open_startup_paths`), y los botones **Importar ajustes y modelos de versión anterior...** e **Enviar presets al portable...** en `9. Configuración`.
* **Traducción Completa ES ↔ EN en Tiempo Real (`locales/es.json`, `locales/en.json`, `core/i18n.py`, `gui/ui_translator.py`):**
  - Añadida retraducción dinámica de toda la interfaz (`retranslate_widget_tree`), cubriendo pestañas, combos, secciones plegables, paneles de máscaras, visores Blink/Visor y avisos de lienzo.
* **Proxy de Descargas, StarNet v2 y Modo Offline (`core/config_manager.py`, `core/starnet_onnx.py`, `core/ai_denoise.py`, `core/ai_horizon.py`, `core/plate_solver.py`, `core/lens_profiles.py`, `gui/tab_settings.py`):**
  - Añadido soporte de proxy HTTP/HTTPS (`download_proxy` + `open_url`) compartido para todas las descargas online.
  - Añadidos botones dedicados en `9. Configuración` para **Descargar StarNet v2** automáticamente y **Preparar modo offline (Descargar pendientes)** (modelos ONNX, catálogos estelares y base Lensfun).
* **Comprobador Discreto de Actualizaciones (`core/update_checker.py`, `gui/main_window.py`, `core/config_manager.py`):**
  - Consulta en segundo plano tras el arranque a GitHub Releases (respetando `download_proxy`, caché de 24 h `last_update_check_ts`, `check_updates_on_startup` y fallo silencioso sin red), mostrando una píldora discreta junto a `lbl_engine_badge` que abre la página de descarga en el navegador.
* **Máscara de Capa Opcional en Capas de Ajuste (`core/mask_layers/model.py`, `core/mask_layers/masks.py`, `core/psd_export.py`, `gui/widgets/mask_layers_widget.py`, `gui/widgets/mask_layers/mask_definition_panels.py`, `gui/widgets/mask_layers/layer_thumbnails.py`, `gui/developer/history_presets.py`, `tests/test_adjustment_layer_masks.py`):**
  - Extendido el soporte de máscara de recorte secundaria (`supports_layer_mask`, `TiledMask256`) a las capas de **Gradiente Radial**, **Gradiente Lineal**, **Luminancia** y **Color HSV**, combinando $\text{máscara}_{\text{base}} \times \text{máscara}_{\text{capa}}$ en `compute_layer_mask()`, composición CPU/GPU y exportación PSD (`export_developer_psd`).
  - Añadida doble miniatura en la lista de capas (selección base / gizmo vectorial a la izquierda y máscara de recorte B/N `+ M` a la derecha) con conmutación automática entre gizmo de gradiente y pincel al seleccionar el objetivo de edición.
  - Ocultados los deslizadores del pincel (`container_brush_controls`) hasta crear la máscara de recorte (`+ Revelar Todo`, `+ Ocultar Todo`, `+ Máscara Suelo`, `+ Máscara Cielo` o clic en `+ M`), manteniendo independiente `layer.inverted` para la selección base y protegiendo `Ctrl+I` cuando aún no existe máscara de recorte.
* **Suavizado Guiado de Frontera e Inspección de Horizonte 1:1 (`gui/developer/panels/panel_ground_sky.py`, `gui/widgets/mask_layers/special_layers_panels.py`, `gui/tab_developer.py`, `core/masking.py`, `gui/developer/developer_state.py`):**
  - Añadido deslizador **Suavizado Frontera** (`gnd_feather_val`, 0–20 px) sincronizado entre el panel de Paisaje/Suelo y la tarjeta de capa de Suelo para refinar la transición mediante `prepare_horizon_mask`.
  - Añadido botón **Inspeccionar Borde 1:1** (`_inspect_horizon_border_1_1`) para centrar la vista 1:1 directamente sobre la transición del horizonte.
  - Añadido botón dedicado `↻` (y soporte `Ctrl+Clic` en el botón principal NAFNet) para forzar el recálculo de la reducción de ruido IA en *Starless* o *Suelo* sin perder ni re-estirar la escena.
* **Presets 50 % y 25 % sin Interpolación en Exportación Web (`gui/dialog_web_export.py`, `tests/test_ui_audit_verification.py`):**
  - Añadidos los perfiles `50% sin interpolación (2×2)` y `25% sin interpolación (4×4)` en `WebExportDialog` (`_bin_downsample`), que reducen por promediado entero exacto de bloques `2×2` o `4×4` sin interpolación cruzada ni halos Lanczos en estrellas (descartando 1–3 px del borde derecho/inferior solo si la dimensión original no es múltiplo exacto), aplicando también el mismo binning cuando una resolución coincide exactamente con un divisor `2×` o `4×`.
* **Alineación de Reflejos de Estrellas en Agua — 3.ª Región en el Apilador (`core/stacking.py`, `gui/worker.py`, `gui/canvas/`, `gui/stacker/`, `core/project_manager.py`, `tests/test_water_reflection_stacking.py`):**
  - Añadida una tercera región opcional de alineación y apilado para reflejos en lagos/mar en modo `Trípode Fijo` (`detect_reflection_stars` con filtro gaussiano + umbral MAD + piso mínimo `0.004` + NMS `9×11`, `estimate_mirror_homography_prior` respecto al plano medio cielo/agua, respaldo por asterismos Rust `build_star_asterisms` / `match_star_asterisms`, validación `_is_sane_homography` y refinamiento elástico `compute_tps_remap_grid` desbloqueado específicamente para la región de reflejo).
  - Integrado en `StackingWorker` reutilizando la calibración y corrección óptica `.lcp` por toma, protegiendo el perímetro suavizado (`refl_mask <= 0.02` en referencia y `safe_refl_env` desde `> 0.05` para evitar halos oscuros de borde), ajustando `evaluate_storage_mode(..., has_reflection=...)` y componiendo las tres capas con `compose_three_region_with_anti_ghosting` y respaldo automático al suelo estándar si hay `< 8` estrellas detectables en el agua.
  - Añadida en la Sección 5 del Apilador la casilla **`Alinear reflejos en agua (3.ª región)`**, el selector **`Editar Horizonte`** / **`Editar Reflejo Agua (Cian)`**, la paleta dedicada de trazos **Cian / Magenta** en `MaskCanvas` (`scribble_palette="reflection"`), botones y estilos contextuales en panel y barra superior (`Agua (Cian)`, `Excluir / Orilla (Magenta)`, `Refinar Reflejo`, `Aplicar al Reflejo`, `Contraer Agua (-2px)`, `Expandir Agua (+2px)`, `Limpiar Reflejo`) y persistencia de `reflection_mask.png` de 16 bits dentro de `.stackloom`.
* **Deslizador de Instante del Cielo en Lluvias de Meteoros (`core/meteors.py`, `gui/tab_meteors.py`, `tests/test_meteor_alignment.py`, `tests/test_meteor_and_startrails_lens_ui.py`, `tests/test_meteor_star_tracker_session.py`):**
  - Añadido el control **`Instante Cielo:`** en la Sección `6. Fusión Fotométrica y Acabado` (visible en modo `Trípode Fijo (Suelo Estático)`, con lectura `HH:MM:SS` y doble clic para volver a la toma de referencia) respaldado por interpolación continua en `SO(3)` (`predict_so3_at_timestamp`, `compute_virtual_time_homographies`, `warp_sky_to_time`), actualizando en vivo las retículas y el radiante mientras el paisaje permanece fijo bajo `ground_mask`.
  - Previsualización proxy *O*(1) en tiempo real (`build_meteor_proxy_cache`, `render_meteor_proxy_at_time` a `<=1200 px`): extracción paralela rápida `half_size=True` en segundo plano (`MeteorWorker("build_proxy")`) sobre dos lienzos ampliados (`shower_flux_pad` y `sporadic_flux_pad` con margen exterior para trazas fuera del encuadre de referencia), bordes superiores oscuros sin halo gris y fusión nativa 1:1 bajo demanda al pulsar **FUSIONAR LLUVIA DE METEOROS** usando el fotograma real más cercano al instante elegido.
  - Mejorada `extract_frame_timestamp` priorizando `extract_shot_exif`, añadida recuperación `SO(3)` por SVD (`_rotation_from_homography`, `build_astrometry_from_homographies`) para sesiones sin plate solving o `.meteorloom` previas, y persistencia de `astrometry` y `target_time_ts` en `.meteorloom` y en exportación PSD.
* **Pruebas Unitarias y Contratos de Empaquetado (`tests/test_portable_and_i18n.py`, `tests/test_ci_contracts.py`, `tests/test_horizon_anti_streak.py`, `tests/test_horizon_integration.py`):**
  - Cobertura de aislamiento cielo/suelo (`pad_outside_mask`), anti-halo bidireccional y croma acotada, recuperación de follaje fino bajo gradientes, omisión de teselas 100 % suelo en NAFNet, `gnd_feather_val`, recálculo NAFNet sin re-estirar y transiciones entre Zoom 1:1 / **Inspeccionar Borde 1:1** / Fit.
  - Cobertura de rutas portables, migración de ajustes/presets, cambio de idioma ES ↔ EN en vivo, proxy/StarNet, comprobador/píldora de actualizaciones, `opencv-python-headless`, filtro de plugins/traducciones Qt6 y roundtrips LZ4/TIFF con `imagecodecs` recortado.
  - Pruebas de recuperación conectada de follaje fino bajo gradientes de polución lumínica, rechazo Kappa-Sigma iterativo frente a oclusiones oscuras y supresión de motas aisladas en la fusión anti-ghosting.
* **Mejoras Eclipse HDR (`core/eclipse/`, `astroloom_rs/src/eclipse/`, `gui/eclipse/`, `gui/eclipse_worker.py`, `tests/test_eclipse_ael_1_6.py`):**
  - **Igualación fotométrica entre exposiciones (`compute_frame_gain_fields`, `chk_match_frames`):** Normaliza discrepancias reales de obturador/transparencia en celdas de 16 px suavizadas a 48 px (aplicando el umbral de ruido tras la mediana de celda para evitar sesgo en tomas cortas).
  - **Radio lunar único desde la toma más corta no saturada (`select_shared_lunar_radius`):** Evita que la corona desbordada de tomas largas encoga el radio lunar compartido en lote y HDR.
  - **Campo común sin `BORDER_REPLICATE` (`compute_common_valid_mask`):** Rellena con 0 al alinear (`BORDER_CONSTANT`) y excluye bordes fuera de cobertura común en la fusión HDR.
  - **Anclaje de cadena NRGF hacia dentro (`nrgf.rs`):** Ancla `partial_annuli='chain'` en el primer anillo $\ge 90\%$ completo y encadena hacia el interior y exterior.
  - **Límite interno automático (`compute_inner_limit_map`, `chk_inner_limit`):** Excluye borde blanco del limbo, protuberancias H-alfa y perlas de Baily del soporte de los filtros coronales, limpia la neblina H-alfa para el cálculo de detalle y preserva la base original sin halos.
  - **Ajuste polinómico local de orden 2 en MGN (`local_fit_mean_order2_rs`, `chk_mgn_unbiased`):** Reduce halos en los bordes de la máscara lunar manteniendo invarianza de escala.
  - **Rechazo temporal de píxeles calientes en HDR solar (`reject_hot_pixels`, `chk_reject_hot_pixels`):** Descarta picos aislados presentes en una sola exposición (píxeles calientes por temperatura o rayos cósmicos) evitando patrones repetidos tras la deriva mientras preserva estrellas reales y protuberancias.

### Modificado
* **Optimización de Fluidez y Rendimiento del Visor Blink (`core/viewer_io.py`, `gui/dialog_blink.py`, `gui/widgets/session_timeline_widget.py`, `tests/test_blink_dialog_phase1.py`, `tests/test_session_timeline_widget.py`):**
  - **Carga proxy previa y estirado por LUT:** añadido `_downsample_for_proxy()` y el parámetro opcional `max_dim=0` en `_to_float01_rgb()` / `load_raster_float01()` para reducir resolución antes de convertir a `float32`, aplicar `nan_to_num`, triplicar canales mono y calcular `min`/`max` (RAW con `fast_proxy=True` y `max_dim > 0` decodifica con `output_bps=8`); `_fast_load_and_stretch()` calcula los percentiles en una sola llamada y sustituye `np.power` píxel a píxel por una LUT de 4096 entradas.
  - **UI no bloqueante y caché en `BlinkDialog` / `BlinkCanvas`:** cargas asíncronas vía señal `_frame_loaded` (sin bloquear el hilo UI en cache miss), `_on_play_step()` espera al fotograma si aún no está listo en caché, pool de metadatos EXIF separado (`_meta_executor`), precarga ampliada (`+8` delante, `-2` atrás) respetando `chk_play_filtered`, caché de 120 fotogramas sincronizada con `_pixmap_cache`, caché del `QPixmap` escalado en modo Fit, desactivación de `SmoothPixmapTransform` solo durante el paneo y eliminación de `setMouseTracking(True)` y del repintado completo redundante de la tabla.
  - **Caché de fondo y hover en `SessionTimelineWidget`:** capa estática cacheada en `_bg_pixmap` (solo se redibujan la aguja y el indicador activo al avanzar o arrastrar), búsqueda binaria `O(log N)` en `_find_closest_frame()` y tooltip con clave `_last_hover_key` (reiniciada en `leaveEvent`).
  - **Controles por defecto:** selector de velocidad actualizado a `1 / 3 / 5 / 10 fps` (`1 fps` por defecto) y casilla **Auto-Estirado (LUT)** desactivada por defecto.
  - **Pruebas:** añadido `test_blink_perf_caches_and_async_play` y actualizado `test_blink_dialog_fps_and_timeline_integration`.
* **Optimización de Rendimiento y Fluidez en el Revelador Multicapa (Prioridades 1–7, `astroloom_rs/src/`, `core/`, `gui/developer/`, `tests/`):**
  - **Cachés y fusiones Rust (P1–P4):** ampliado `_MAX_SUBCOMPOSITE_CACHE` (`64→128`, `256→384 MB`) evitando copias innecesarias en hits y en `fast_draft`; añadida caché `_STATIC_MASK_CACHE` para máscaras de pincel y máscaras estáticas; añadido `masked_median_f32_rs` y sustituidos blends NumPy de suelo/starless por `apply_blend_mode`; elevado el umbral WGPU de Richardson-Lucy (`262 144→2 000 000` px) porque CPU Rust supera a Vulkan en Preview/Draft; paralelizado `fast_guided_filter_rs` (`box_blur_h`/`v` en `f64`) y `horizon.rs`, y añadidos los kernels fusionados `compute_edge_mask_rs` y `apply_unsharp_mask_rs` (`core/sharpening.py`).
  - **Composición GPU en un único envío con caché VRAM (P5):** añadido `LayerVramCache` LRU en `ComputeEngine`, máscara de luminancia en vivo inline en `compose_layers.wgsl`, envío único (`max_passes=64`), soporte `zero_gain` y `vram_token_id`, habilitando la ruta GPU para pilas con `image_starless`, `image_base`, `image_ground`, `image_stars` sin ajustes y capas de luminancia (`tests/test_gpu_compose_layers.py`).
  - **Deconvolución RL separable SIMD y estimación MAD rápida (P6):** añadidos `try_factor_separable`, `SepConvolver` y `convolve_sep_reflect` (*row-major* vertical) en `astroloom_rs/src/deconv.rs` para PSF impares de rango 1 (`ksize <= 31`, tol `1e-6 * max_val`); luminancia mediante `cv2.transform` y submuestreo `2×` previo a `cv2.medianBlur(f32, 3)` para imágenes `>= 65 536` px en `core/deconvolution.py` (`18.36 ms` vs `25.97 ms` FFT en `1596×1064`, `1.41×`).
  - **Compositor CPU de capas fusionado en Rust (P7):** añadido `compose_layers_fused_rs` en `astroloom_rs/src/developer.rs` (una sola pasada paralela por filas sin buffers intermedios, paridad `float32` con WGSL para los 6 modos de fusión, `Blend If`, `luma_flags`, `zero_gain` y `curve_lut`) y unificada la construcción/despacho en `core/mask_layers/composer.py` (`GPU → CPU Rust fusionado → CPU legado`; `67.19→17.49 ms` CPU fusionado `3.84×`, `10.76 ms` GPU VRAM `6.24×`).
  - **Métricas en `FPS_audit.devloom` (RTX 4060 Vulkan):** `preview.total_cold` `215.38→167.52 ms` (`413.23 ms` en `phase2_rust`), `deconv` (7 iters) `59.84→32.10 ms`, `mask_layers` (9 capas cold) `80.69→35.99 ms`, `sharpening_usm` `42.79→13.40 ms`, scrub capa superior/media/baja `9.13 / 10.08 / 8.01 ms`, entrada Zoom 1:1 `438.47→332.67 ms` y scrub Zoom 1:1 `98.33→33.53 ms`.
  - **Pruebas:** añadido `tests/test_deconv_sep_and_cpu_compose.py` (5 tests) y actualizados `test_2b_shared_sharpening_luma` (verifica `0` llamadas a `_extract_sharpening_luma` y uso de kernels fusionados Rust) y `test_richardson_lucy_wgpu_parity_deringing_rgb_and_abort` (`1280×1600`, `≥2 MP` para cubrir la ruta real WGPU).
* **Auditoría — Cierre Técnico GPU/WGSL, Cargas UI Asíncronas y Hardening Qt (`astroloom_rs/src/gpu/`, `gui/base_worker.py`, `gui/dialog_blink.py`, `gui/tab_startrails.py`, `gui/tab_meteors.py`, `gui/eclipse/processing.py`, `tests/test_audit_part14_gpu.py`, `tests/test_audit_lote2_async_loads.py`):**
  - Privatizado el histograma de `quantile.wgsl` en `var<workgroup> wg_hist: array<atomic<u32>, 4096>` (16 KiB) con escala no lineal `sqrt` (`u * u * scale` en `resolve_quantile`); alineado `contrast_starless` con CPU midiendo el pivote post-curva en `chain.rs` (rutas resident y chunked); envuelta `run_rl_deconv_wgpu` en `with_error_scopes` por chunk fuera de `Python::with_gil` y eliminados los `.unwrap()` de `from_shape_vec` en `gpu/mod.rs`.
  - Migradas las 9 cargas síncronas `load_image_as_float32` del hilo UI en Startrails (`_load_frame_preview_async`), Eclipses (`processing.py` reutilizando `"brack_preview"`) y Meteoros (`_preview_frame`, `_launch_fuse_worker`, `_on_load_sky_stack_clicked`, `_launch_ai_mask_worker`) a `run_latest_wins`; endurecido `run_latest_wins` con `weakref` + `shiboken6.isValid` para descartar callbacks si el `owner` Qt ya fue destruido, y endurecido el cierre de `BlinkDialog` (`_shutdown_event`, `weakref` en `_scan_worker`, `disconnect` idempotente).
  - Verificado con `cargo test --lib` (23/23), `cargo clippy --lib -- -D clippy::correctness`, `maturin develop --release`, suite completa `pytest` (`998 passed, 1 skipped` + `test_meteor_fix.py` corregido) y build de PyInstaller (`Astroloom.spec`, 365.2 MB, 0 warnings de módulos propios).
* **Auditoría — Blindaje CoW de Máscaras, Lista de Capas `QListView`/Delegate y Plugins de Herramientas en `MaskCanvas` (`core/mask_layers/`, `core/masking.py`, `gui/widgets/mask_layers/layer_list_view.py`, `gui/widgets/mask_layers_widget.py`, `gui/widgets/split_view_helper.py`, `gui/canvas/tool_plugins.py`, `gui/canvas/`, `tests/test_audit_part5_2a.py`, `tests/test_audit_part5_2b.py`, `tests/test_audit_part5_2c.py`):**
  - Eliminadas las materializaciones `to_dense()` evitables de `TiledMask256` en `compute_layer_mask` (`refine_edges`), `estimate_horizon_angle` (`extract_region` directo a `≤512 px`), `composer.py` (evaluación *eager* en `getattr`), `mask_definition_panels.py` (`max_val()`) y `layer_tools.py`; unificado el comparador Split-View de `MaskCanvas` sobre `SplitViewHelper` (`get_split_rects` + `draw_chrome`, −145 LOC duplicadas).
  - Migrada la pila de capas de `MaskLayersWidget` (−213 LOC) de `QListWidget`/`setItemWidget` a `QListView` + `LayerListModel(QAbstractListModel)` + `LayerItemDelegate(QStyledItemDelegate)` con geometría de hit-test compartida (doble miniatura `+ M`, ojo, badge de límite y tooltips) sin destruir/recrear widgets por fila en cada clic.
  - Extraídas las herramientas y overlays de dominio de `MaskCanvas` (`widget.py` −117 LOC, `overlays.py` −301 LOC) a `gui/canvas/tool_plugins.py` (`CanvasToolPlugin`, `DustSpotTool`, `BgSampleTool`, `MeteorOverlayPlugin` + `register_tool_plugin()`), preservando la API pública y la precedencia de eventos.
* **Auditoría  — Limpieza de `gui/worker.py`, Blindaje de `BlinkDialog` y Exportaciones Asíncronas (`gui/worker.py`, `gui/dialog_blink.py`, `core/viewer_io.py`, `gui/export_utils.py`, `gui/tab_*.py`, `tests/test_audit_part5_5b.py`):**
  - Migrados los 10 puntos de importación de workers IA a `gui.ai_workers` eliminando los re-exports en `gui/worker.py`, y heredados `StackingWorker` y `SubstackingWorker` de `BaseCancelableWorker`.
  - Blindado `BlinkDialog` con `_cache_lock`, `_in_flight` y `_cache_gen`, cierre no bloqueante `_shutdown_executor` y carga de fotogramas delegada a `core/viewer_io.py::load_raster_float01`.
  - Añadidos `ExportTaskWorker` y `run_async_export` en `gui/export_utils.py` y migrados los guardados TIFF/PNG/JPEG/PSD de Startrails, Panorámicas, Meteoros y Eclipses fuera del hilo UI; diferida la normalización `float→uint8` en `WebExportDialog` para buffers `>4 MP` (apertura instantánea en panorámicas).
  - Implementada la exportación PSD/PSB multicapa por paneles proyectados + máscara de costura en `export_panorama_layered_psd` (con spill temporal en disco y limpieza automática, sin capas duplicadas) y actualizado `astroloom_rs/src/psd_writer.rs` a escritura en streaming directo a disco con soporte **PSB v2 (`u64`)** y promoción automática `.psd → .psb` >1.95 GB / 30 000 px.
* **Auditoría  — `BaseCancelableWorker`, Desombreado de `QThread.finished` y `shutdown()` Seguro (`gui/base_worker.py`, `gui/main_window.py`, `gui/tab_*.py`, `gui/eclipse_worker.py`, `gui/widgets/series_table_widget.py`, `tests/test_audit_part5_5a.py`):**
  - Creado `gui/base_worker.py` con `BaseCancelableWorker`, `stop_qthread_safe` (cancelación cooperativa + espera acotada + desvinculación segura para evitar `QThread: Destroyed while thread is still running`) y `stop_qthreads_on`.
  - Migrados los 6 `QThread` que sombreaban `QThread.finished` (`EclipseWorker`, `EclipseAnalysisWorker`, `MeteorWorker`, `PanoramaStitchWorker`, `StartrailWorker`, `MetadataScanWorker`) a `BaseCancelableWorker` con señal `task_finished`.
  - Implementado el contrato `shutdown()` en las 9 pestañas e invocado automáticamente desde `MainWindow.closeEvent` junto con el cierre seguro de `_update_worker`.
* **Auditoría — Unificación de Primitivas Rust (`common.rs`, `ScratchPool`) y `WgpuChainConfig` (`astroloom_rs/src/`, `gui/developer/`, `tests/test_audit_part5_3.py`):**
  - Consolidadas en `astroloom_rs/src/common.rs` las utilidades compartidas de desenfoque gaussiano separable (`gaussian_kernel_1d`, `gaussian_blur_1d_reflect`, `gaussian_blur_2d_separable`) y motor FFT 2D real (`next_fast_len_235`, `transpose_complex_blocked`, `RealFft2dPlan` con `ScratchPool` y `for_each_init`), eliminando código duplicado en `eclipse/mod.rs`, `spatial_filters/blur.rs`, `spatial_filters/horizon.rs`, `streaming_io.rs`, `deconv.rs` y `eclipse/nafe.rs`.
  - Extendido `ScratchPool` a los buffers temporales internos de `eclipse/wow.rs`, `eclipse/nafe.rs`, `panorama.rs`, `nonlocal.rs` y `spatial_filters/blur.rs`.
  - Introducido `astroloom_rs.WgpuChainConfig` en `astroloom_rs/src/gpu/mod.rs` (compatible con `config=WgpuChainConfig | dict` y `**kwargs` con validación estricta de claves) para sustituir los 38–55 parámetros posicionales de `run_developer_chain`, `run_chunked_developer_chain` y `render_tile_u8`, y unificada su construcción Python en `build_wgpu_chain_config` (`gui/developer/pipeline_stages.py`) para `render_engine.py` y `tile_engine.py`.
* **Auditoría — Stack Técnico, ICC sin LittleCMS, `constraints.txt` y Actualización `PyO3`/`wgpu` (`core/icc_manager.py`, `core/viewer_io.py`, `core/meteors.py`, `Astroloom.spec`, `constraints.txt`, `.github/workflows/`, `build_exe.bat`, `astroloom_rs/`, `tests/test_audit_part4_3.py`):**
  - Eliminada la dependencia de `PIL.ImageCms` (`LittleCMS2`) en `core/icc_manager.py` mediante lectura binaria directa de tags ICC v2/v4 (`desc`, `mluc`, `text`) con `struct`, acotado `_extract_pillow_exif` en `core/viewer_io.py` a extensiones ráster (`.jpg/.jpeg/.png/.bmp/.webp`), borrado el import muerto de Pillow en `core/meteors.py` y excluido `PIL._imagingcms` en `Astroloom.spec`.
  - Añadido `constraints.txt` multiplataforma (Windows x64 y Linux Ubuntu 22.04) y alineados `ci.yml`, `release.yml` y `build_exe.bat` a Python `3.13` con `-c constraints.txt` y `--no-build-isolation ./astroloom_rs`.
  - Actualizado `astroloom_rs` a `pyo3 0.24.2`, `numpy 0.24.0`, `wgpu 25.0.2` y `naga 25.0.1`, sustituyendo `Maintain` por `PollType` y propagando errores mediante `poll_wait()` sin `.unwrap()`.
* **Auditoría — Higiene, Purga de Código Muerto y Unificación de Utilidades (`core/io_utils.py`, `core/psd_export.py`, `core/gpu_backend.py`, `astroloom_rs/src/common.rs`, `gui/icons.py`, `gui/dialog_blink.py`, `tests/test_lote5_unified_utils.py`):**
  - Centralizadas en `core/io_utils.py` las extensiones RAW (`RAW_EXTENSIONS`), lectura/escritura Unicode-safe para OpenCV (`imread_unicode`, `imwrite_unicode`) y carga rápida `half_size` de RAWs, reemplazando implementaciones duplicadas en `core/` y `gui/`.
  - Consolidada en `astroloom_rs/src/common.rs` la biblioteca compartida de `median`, `reflect_101` y `smoothstep` usada por 10 módulos Rust, y purgadas ~935 LOC de código muerto en Rust (`PagedGpuSurface`, `GLOBAL_CTX` y 6 `#[pyfunction]` sin registrar).
  - Unificada la validación/preparación de capas PSD en `core/psd_export.py`, eliminados backends GPU fantasma (`cupy`, `torch`, OpenCL) y `astropy` en `core/exif_utils.py`, limpiados ~724 imports sin usar en mixins GUI y añadido soporte HiDPI (`devicePixelRatio`) e iconos corregidos en `gui/icons.py` / `gui/dialog_blink.py`.
* **Lector EXIF Rápido Unificado con Caché Compartida (`core/exif_utils.py`, `core/startrails.py`, `core/meteors.py`, `core/eclipse/disk_align.py`, `core/panorama/models.py`, `core/lens_profiles.py`, `tests/test_exif_utils.py`):**
  - Centralizada la extracción de metadatos EXIF en `read_fast_exif` (`tifffile` para RAW/TIFF basados en TIFF, `PIL.Image` para formatos estándar y `astroloom_rs.scan_raw_metadata_rs` para RAWs) con caché LRU *thread-safe* de 512 entradas por `(ruta, mtime_ns, tamaño)` y fallbacks lentos (`rawpy.extract_thumb`, `rawpy.other`, FITS) ejecutados solo bajo demanda según los campos solicitados.
  - Migrados `extract_shot_exif`, `extract_frame_timestamp`, `extract_exposure_info`, `extract_panel_metadata` y `extract_optical_exif` al lector común, acelerando la carga de series RAW (p. ej. 40 `.NEF` en ~0.02 s en frío y <0.5 ms en lecturas posteriores desde caché) y recuperando `DateTimeOriginal` y `FNumber` reales en Eclipse y Panorámicas.
* **Sesiones Autocontenidas en Contenedor ZIP Único (`.meteorloom` y `.stackloom`) (`core/meteors.py`, `core/project_manager.py`, `tests/test_meteor_star_tracker_session.py`, `tests/test_ci_contracts.py`):**
  - Unificado el formato `.meteorloom` en un único archivo contenedor ZIP (`session.json` con `ZIP_DEFLATED` + `mask_ref.png` y `mask_fXXXX.png` deduplicadas con `ZIP_STORED`), eliminando la generación de `<nombre>_masks.zip` aparte y escribiendo de forma atómica (`tempfile` + `os.replace`).
  - Unificado el formato `.stackloom` (`ProjectManager`) en un único archivo contenedor ZIP (`session.json` + máscara PNG de 16 bits `mask.png` integrada), evitando máscaras sueltas y colisiones de nombres en `sesiones/mascaras/`.
  - Mantenida retrocompatibilidad completa en `load_meteor_session()` y `ProjectManager.load()` para abrir sesiones legacy en JSON plano (con `_masks.zip` o PNGs externos), con cobertura en tests unitarios.
* **Reducción y Compresión del Portable (`requirements.txt`, `Astroloom.spec`, `.github/workflows/release.yml`):**
  - Sustituido `opencv-python` por `opencv-python-headless>=4.8.0` (ahorro en Linux y ausencia de choques Qt5/Qt6 manteniendo `cv2.VideoWriter`).
  - Excluidos en `Astroloom.spec` (`_keep_pyside6_entry`) los plugins C++ Qt6 no usados (`qtvirtualkeyboardplugin`, `qpdf`, `qtuiotouchplugin`), sus librerías (`Qt6Quick`, `Qt6Qml*`, `Qt6Network`, `Qt6Pdf`, `Qt6VirtualKeyboard`) y traducciones Qt distintas de `es`/`en` (**-26.01 MB** en `PySide6`).
  - Recortados los submódulos sobrantes de `imagecodecs` (`_KEPT_IMAGECODECS_SUBMODULES`) conservando LZ4 y códecs estándar de `tifffile`/DNG (**-38.23 MB** en `imagecodecs`; `_internal` pasa de `411.71 MB` a `346.86 MB` en Windows).
  - Reemplazado `Compress-Archive` por `7z a -tzip -mx=9` en `.github/workflows/release.yml` para el archivo portable de Windows (con fallback a `Compress-Archive`).
  - Consolidada y endurecida la suite `tests/` en modo *headless* mediante [tests/conftest.py](tests/conftest.py) (`qapp`, `wait_until`, `close_widget` y purga de `DeferredDelete` en teardown), eliminando archivos redundantes/CSS y ajustando `.gitignore` para excluir únicamente benchmarks pesados y tests ligados a imágenes locales.
* **Modularización de Módulos Monolíticos (`core/mask_layers/`, `core/eclipse/`, `gui/canvas/`, `gui/developer/canvas_tools/`, `gui/eclipse/`, `gui/stacker/`, `astroloom_rs/src/gpu/kernels/`, `astroloom_rs/src/spatial_filters/`):**
  - Fragmentados en subpaquetes cohesivos manteniendo compatibilidad total de APIs, reexportaciones y `monkeypatch`: `core/mask_layers.py`, `core/eclipse.py`, `gui/canvas.py`, `gui/developer/canvas_tools.py`, `gui/tab_eclipse.py`, `gui/tab_stacker.py`, `astroloom_rs/src/gpu/kernels.rs` y `astroloom_rs/src/spatial_filters.rs`.
* **Controles de Máscaras de Capa y Restricción Cielo/Suelo (`gui/widgets/mask_layers/mask_definition_panels.py`):**
  - Extendido el selector **`Limitar a:`** (`Sin límite`, `Imantar / Solo Cielo`, `Imantar / Solo Suelo`) a capas de **Pincel**, **Luminancia**, **Color HSV**, **Ráster** y **Estrellas** (antes solo visible en gradientes lineales y radiales), actualizando en vivo la previsualización de máscara al cambiarlo.
  - Mantenidas visibles las acciones **`+ Máscara Suelo`** y **`+ Máscara Cielo`** en capas ráster y de estrellas aunque ya dispongan de máscara de capa, y habilitadas también en capas de **Pincel** para inicializar la máscara a partir del horizonte de la escena o detección IA.
* **Corrección Óptica de Lente en Lluvias de Meteoros y Reordenación en Startrails (`gui/tab_meteors.py`, `core/meteors.py`, `gui/tab_startrails.py`, `locales/*.json`):**
  - Añadida la sección **`2. Corrección Óptica de Lente (.lcp)`** (`LensProfileWidget`) en Meteoros entre la ingesta y la máscara de horizonte, integrando `lens_config` en previsualización, máscara IA sin doble rectificado, `ThreadSafeFrameCache`, `rebase_meteor_homographies`, `compose_meteor_shower_image` y `export_meteor_layered_psd`.
  - Reordenado el panel lateral de Startrails para situar **`2. Fusión de Suelo Limpio (Separación Cielo / Suelo)`** antes que **`3. Algoritmo de Trazas (Cielo)`** tras seleccionar el perfil de lente.
* **Logs en la Carpeta de la Aplicación por Defecto (`core/log_hub.py`, `tests/test_activity_log.py`):**
  - Actualizada `get_logs_dir()` para guardar `astroloom.log` y `crash.log` en `<app_root>/logs` por defecto (tanto en modo portable como en instalación estándar o ejecución desde código fuente), comprobando escritura real antes de devolver la ruta y manteniendo `%LOCALAPPDATA%\AstroLoom\logs` / `~/Library/Logs/AstroLoom` / `$XDG_STATE_HOME/AstroLoom/logs` como respaldo si la carpeta de la aplicación es de solo lectura.
  
### Corregido
* **Aislamiento de Caché de Teselas y Limpieza de Comparador `Antes/Después` en el Revelador (`core/mask_layers/composer.py`, `gui/developer/pipeline.py`, `gui/developer/io_project_manager.py`, `tests/test_tile_engine.py`, `tests/test_developer_toolbar.py`):**
  - Añadidos `crop_rect` y `full_shape` a la clave de `_PREPARED_MASK_CACHE` y omitido `vram_token_id` para `base_key`/`st_key` cuando `crop_rect is not None`, evitando colisiones de caché entre teselas del mismo tamaño que comparten versión global.
  - Limpiados `has_custom_snapshot`, `snapshot_before_pixmap`, `split_view_enabled` y `btn_split_view` en `clear_session()`, y recalculados `initial_*` + `_generate_before_reference()` tras cargar un proyecto `.devloom`.
* **Protección de Proyecto Abierto al Enviar Imágenes al Revelador (`gui/main_window.py`, `gui/developer/io_project_manager.py`, `gui/developer/history_presets.py`, `gui/eclipse/processing.py`, `gui/tab_eclipse_collage.py`, `gui/tab_meteors.py`, `gui/tab_startrails.py`, `gui/tab_panorama.py`, `tests/test_developer_transfer_guard.py`):**
  - Centralizada la comprobación de cambios sin guardar antes de cualquier envío externo al Revelador (Apilador, Eclipses HDR plano/multicapa, Collage, Startrails, Meteoros y Panorámicas) con `confirm_developer_replace()` / `cancel_developer_replace()` y `_consume_developer_replace_confirmation()`: si hay cambios sin guardar se pregunta una sola vez (antes de escribir el TIFF temporal o lanzar el worker coronal); si el proyecto ya está guardado se reemplaza en silencio.
  - Añadido `mark_as_new_project` en `load_image_direct()` y `load_coronal_stack()`: las imágenes recibidas desde otros módulos desvinculan `current_project_path = None`, marcan `_is_dirty = True` y actualizan la etiqueta a `Proyecto: Sin guardar *`, obligando a elegir nombre al guardar y avisando al cerrar; eliminada la limpieza duplicada en `open_image_file()` / `_on_canvas_files_dropped()`.
  - Corregida la actualización de la etiqueta de proyecto (`_update_project_ui_status()`) al ejecutar `clear_session()`.
* **Higiene de RAM, Limpieza `paging.rs` y `valid_mask`/Alertas en Eclipses (`astroloom_rs/src/project_codec.rs`, `astroloom_rs/src/gpu/`, `astroloom_rs/src/eclipse/`, `core/eclipse/`, `core/meteors.py`, `gui/eclipse/`, `gui/eclipse_worker.py`, `tests/test_eclipse_filter_dispatch.py`):**
  - Eliminada la copia `s.to_vec()` por imagen contigua al guardar proyectos `.devloom` (`TaskData::Borrowed(&[f32])` en `write_devloom_project_rs`) y sustituido `np.indices((h, w))` por ejes 1D `np.arange` con *broadcasting* en `core/eclipse/dark_structures.py` y `gui/eclipse_worker.py`.
  - Añadido `logger = logging.getLogger("AstroLoom.Meteors")` en `core/meteors.py` para trazar los 11 bloques `except Exception:` silenciosos (`debug`/`warning`) y sustituir `traceback.print_exc()` por `logger.exception(...)` (manteniendo intacta la limpieza temporal + `raise` de `.meteorloom`).
  - Eliminado el struct sin uso `PagingStats` de `astroloom_rs/src/gpu/paging.rs` / `chain.rs` / `mod.rs` y retiradas las referencias obsoletas a `PagedGpuSurface` (manteniendo los 4 helpers activos de *chunking*).
  - Propagado `valid_mask` (soporte `inner_valid`) a `apply_larson_sekanina`, `apply_wow_edge_aware` (`wow.rs`) y `apply_nafe` (`nafe.rs`) con validación de dimensiones `(h, w)`. En `apply_larson_sekanina`, corregido además el sangrado de píxeles enmascarados calculando `hdr_scale` sobre `img_raw[vm_bool]` y usando desenfoque gaussiano normalizado (`_masked_blur`).
  - Añadido aviso visual (`⚠ ` + color `STATUS_WARNING` + tooltip con `ΔR` y `Δpos`) en `table_brack` para las tomas *outlier* desmarcadas automáticamente por `batch_detect`, con limpieza automática al re-detectar.
* **Bloqueo de FXC en DX12 y Pruebas (`astroloom_rs/src/gpu/kernels/engine.rs`, `tests/test_activity_log.py`, `tests/test_developer_phase4a.py`):**
  - Desactivado `zero_initialize_workgroup_memory` (`no_wg_zero`) en los pipelines con memoria *workgroup* (`clarity`, `deconv_rl`, histogramas de `quantile` y `sharpen_and_fx`) para evitar bloqueos de varios minutos en el compilador FXC de DX12 (los arreglos *workgroup* ya se inicializan en shader antes de la barrera).
  - Actualizado `tests/test_activity_log.py` para parchear `core.config_manager.get_app_root` tras el refactor `e5355c1f`, y añadido test de reutilización/invalidación de caché para máscaras 3D y horizonte en `tests/test_developer_phase4a.py`.
* **Auditoría Bloque 1 (P0) — Corrección, Precisión Matemática y Estabilidad Nativa (`Astroloom.spec`, `core/`, `gui/`, `astroloom_rs/`, `tests/test_audit_block1_p0.py`):**
  - Empaquetado e ICC: incluidos `core/icc_profiles` en `Astroloom.spec`, excluidos `torch`/`cupy`/`astropy` y `.bak`, eliminado `**kwargs` silencioso en `save_tiff_with_icc` y corregidos los llamadores de collage (`uint16`) y meteoros (`color_space="srgb"`).
  - Core Python: corregido `NameError` de `_smoothstep` en máscaras de estrellas (`core/mask_layers/masks.py`), desplazamiento `(x, y)` al borrar trazas de satélites en `core/startrails.py`, muestreo RGB completo en `_compute_image_stats` de NAFNet (`core/ai_denoise.py`), `cv2.medianBlur` directo en `float32` en `core/deconvolution.py`, guard `NaN`/`Inf` en `core/frame_culling.py`, sustracción de `master_bias` y desempaquetado seguro `knnMatch` en `core/stacking.py` / `core/substacking.py`, y doble opacidad en capas de suelo (`core/mask_layers/composer.py`).
  - Revelador y GUI: corregida escala `deconv_deringing / 1000.0` y orden PSF (`moffat`/`gaussian` + `beta`), cálculo full-res en `_get_stretched_base_for_ai` para NAFNet de suelo, slicing 2D/3D de máscara en `tile_engine.py`, signo de `gnd_bp_val` al restaurar historial, caché de `dust_spots`, `active_filepath` en plate solving, normalización `uint8`/`uint16` en histograma de curvas, sincronización `kappa`/`default_kappa` con escritura atómica en `config_manager.py`, y entrecomillado de las 16 reglas `url("...")` en `gui/theme.py`.
  - Rust y WGSL (`astroloom_rs`): corregidos los 4CC PSD `*b"mul "` y `*b"sLit"`, añadidas validaciones de forma y guardias de dimensión 0 en fronteras PyO3 (evitando aborts con `panic = "abort"`), eliminadas lecturas OOB eager en `select()` de 4 shaders WGSL y envueltos `run_atrous_oneshot` / `run_astro_denoise_oneshot` en `with_error_scopes`.
* **Paso Duplicado de Historial tras Estirado Adaptativo Starless (`gui/developer/ai_workers_controller.py`, `gui/developer/history_presets.py`, `gui/tab_developer.py`):**
  - Detenido `_undo_debounce_timer` y sincronizado `_last_committed_state = _capture_state()` tras `on_auto_stretch_starless_requested()`, extracción de fondo (`_bg_worker`), `_on_apply_lens_correction()` y en todas las ramas de `_apply_history_step()`, evitando que el temporizador de 500 ms añadiera un segundo paso espurio (`Ajuste: starless_is_stretched`) después de registrar el paso `"starless"`.
* **Rendimiento de Escaneo EXIF en Lluvias de Meteoros (`core/meteors.py`, `core/startrails.py`):**
  - Optimizada `extract_frame_timestamp` leyendo `DateTimeOriginal` / `DateTimeDigitized` / `DateTime` directamente desde cabecera TIFF/EXIF (`tifffile` para RAW/TIFF y `PIL.Image` para formatos estándar) antes de recurrir a `extract_shot_exif`, reduciendo la lectura en `.NEF` de ~0.3 s a <1 ms y recuperando el rendimiento > 4.5 fps en `test_meteor_real_dataset_throughput` (5.65 fps en 40 tomas).
  - Cacheado `timestamps` de forma *thread-safe* dentro de `resolve_meteor_homographies` (`_get_ts`) para evitar lecturas EXIF redundantes entre Tier 1, Tier 2 y `astrometry_out`.
  - Corregido en `extract_shot_exif` el manejo de `raw.other.timestamp` cuando `rawpy` devuelve `datetime.datetime` en lugar de *float* epoch (evitando que cayera al `mtime` del archivo).
* **Integración y Aislamiento Cielo/Suelo en el Revelador (`core/masking.py`, `core/mask_layers/adjustments.py`, `core/sharpening.py`, `core/stretch.py`, `core/orton.py`, `core/ai_horizon.py`, `core/ai_denoise.py`, `astroloom_rs/src/spatial_filters/horizon.rs`, `gui/developer/`):**
  - Aislados los filtros espaciales respecto a la frontera cielo/suelo mediante `pad_outside_mask` (con restauración exacta de los píxeles originales fuera de la máscara activa en `apply_guided_log_clarity_texture` y `apply_dehaze`, manteniendo la paridad GPU/CPU de `test_p1_05_gpu_cpu_usm_and_clarity_parity`), y enmascarado `st_stretched` tras `star_diffusion`.
  - Mejorado `suppress_horizon_halos_rs` en Rust con supresión bidireccional (erosión interior, percentil $P_{75}$ en roca/suelo y mediana en cielo con validación de luminancia) y mezcla cromática guiada con pendiente acotada `[-0.75, 0.75]` y `eps = 0.01` para evitar amplificar ruido de color en follaje poroso.
  - Reforzado `_recover_fine_foliage` con estimación local del nivel de suelo y recuperación 8-conexa de huecos de cielo entre ramas sin perforar roca iluminada.
  - Pasado `sky_mask` al worker de NAFNet en *Starless* y fijado `ground_floor_strength=0.0`, preservando el suelo intacto y omitiendo teselas 100 % suelo.
  - Corregido el estado de transición en Zoom `1:1` / **Inspeccionar Borde 1:1** (`on_canvas_zoom_toggled`, `center_on_image_point`, `set_zoom_100`, `restore_base_pixmap`) para no sobrescribir `_fit_view_pixmap` ni dejar `_zoom_crop_rect` / `_zoom_factor` residuales al re-centrar o volver a Vista Fit.
* **Máscara Radial en Zoom 1:1 y Previsualización de Máscara de Estrellas (`gui/canvas/mask_tools.py`, `gui/canvas/widget.py`, `gui/widgets/mask_layers/mask_definition_panels.py`, `gui/developer/canvas_tools/layer_tools.py`, `core/mask_layers/masks.py`, `astroloom_rs/src/developer.rs`, `tests/test_canvas_radial_ctrl.py`, `tests/test_gradient_masks.py`):**
  - Corregido el dibujado, *hit-test* y arrastre del gizmo radial (y punto medio/banda B del lineal) en Zoom `1:1` externo (`_gradient_ref_dims`) para tomar las dimensiones del sensor completo (`external_full_shape`) en lugar del tamaño del mosaico del viewport.
  - Vinculados los deslizadores **Semieje X (Ancho)** y **Semieje Y (Alto)** (`MaskDefinitionWidget`) a `radial_radius_x` / `radial_radius_y` (antes usaban `radial_rx` / `radial_ry`), protegida `update_gradient_ui_from_layer` con `_updating_ui` y añadido refresco en vivo de la previsualización al ajustar deslizadores o arrastrar el gizmo.
  - Escalado el paso de muestreo por `(cx2 - cx1) / w` y `(cy2 - cy1) / h` en `compute_linear_gradient_*` y `compute_radial_gradient_*` (Rust y Python) para evitar desplazamientos durante el borrador `0.5x` en Zoom `1:1`.
  - Corregida `compute_effective_layer_mask` para devolver la máscara espacial completa en `MASK_TYPE_IMAGE_STARS` sin aplicar la compuerta heredada `SCOPE_TARGET_STARS` (`star_gate`), permitiendo mostrar en rojo el área activa de la **Capa de Estrellas** con **Previsualizar Máscara en Lienzo**.
* **Eclipses HDR — Centrado Subpíxel, Rendimiento, Visor Blink y Línea de Tiempo (`core/eclipse/limb.py`, `core/eclipse/coronal_filters.py`, `astroloom_rs/src/eclipse/hdr.rs`, `gui/eclipse/bracketing.py`, `gui/widgets/session_timeline_widget.py`):**
  - Corregida la estabilidad subpíxel en `detect_eclipse_disk` con escaneo radial comprimido en 2 pasadas (`_radial_limb_scan`) y rechazo de tomas atípicas mediante `limb_signal_status`, además de suavizado *antialiasing* de `1 px` (`mr - 1.0`) en el borde lunar de `hdr.rs`.
  - Optimizado `compute_inner_limit_map` mediante recorte ROI alrededor del disco y cálculo 1D por radios (`0.189 s` en 24 MP).
  - Reutilizada la caché de metadatos EXIF (`_blink_metadata_cache`) al abrir el visor Blink (`open_blink_viewer`) para evitar reescaneos repetidos de ISO y exposición.
  - Corregido el `NameError` por `STATUS_ERROR` al pasar el cursor sobre la línea de tiempo (`_update_hover_tooltip`).
* **Re-estirado Adaptativo RGB en Capa Starless (`gui/widgets/mask_layers/special_layers_panels.py`):**
  - Corregidos los nombres de clave devueltos por `StarlessSpecialPanel.get_autostretch_params()` (`target_bg`, `shadow_clip_sigma`, `saturation_boost`, `feather_radius`) para coincidir con `on_auto_stretch_starless_requested()`, evitando que los reajustes del usuario volvieran a los valores por defecto.
* **Presets, Capas y Renderizado del Revelador (`core/developer_presets.py`, `core/display_transfer.py`, `core/dust.py`, `core/mask_layers.py`, `gui/canvas.py`, `gui/developer/render_engine.py`, `gui/dialog_presets.py`, `gui/widgets/mask_layers/`):**
  - Añadidos `clarity_log` y `texture_log` a `LAYER_PARAM_SPECS` y corregida la inferencia de `requires_sky_mask` / `requires_starnet` en `DeveloperPreset.from_dict` cuando llegan como `None`.
  - Unificado `_get_layer_image_shape` (`MaskDefinitionWidget` / `MaskLayersWidget`) para priorizar las coordenadas del lienzo maestro, y aplicado el recorte por máscara/refinamiento en `MASK_TYPE_IMAGE_RASTER` dentro de `apply_all_mask_layers` aunque tenga máscara de pincel.
  - Propagado `mtf_hp_val` hasta `compute_combined_stf_lut` en `_do_update_stretch_preview`, y corregida la lectura de `current_params` y umbral auto-MTF en `_init_thumbnail_data` (`PresetManagerDialog`).
  - Reemplazado el hash por submuestreo `16x16` en `visualize_dust_spots` por hash completo `blake2b` sobre el buffer contiguo (con caché acotada a `<= 32 MiB`), y normalizada a `uint8` la ruta CPU de `MaskCanvas.set_before_image` para evitar salidas negras con matrices `float32`.
* **Eliminación de Estelas de Desplazamiento Terrestre en Horizonte y Follaje (`core/ai_horizon.py`, `core/masking.py`, `core/stacking.py`, `gui/worker.py`, `astroloom_rs/src/stacking.rs`, `astroloom_rs/src/spatial_filters.rs`):**
  - Mejorado `_recover_fine_foliage` (IA 1-Click, algoritmo de respaldo y `refine_mask_guided`) con alcance adaptativo (hasta ~260 px según resolución), estimación local del cielo libre de estrellas resistente a gradientes de polución lumínica, recuperación bidireccional de ramas finas 8-conexas al suelo y de valles/bolsones de cielo 4-conexos al cielo abierto.
  - Pre-neutralizado el suelo en las tomas móviles mediante una envolvente cerrada guiada por luminancia (`build_sky_exclusion_mask`: detección de puntas sub-píxel + cierre morfológico + margen contra viento en `safe_sky` separada de la máscara fina de composición), nivelación del gradiente atmosférico 2D pre-warp (`estimate_smooth_sky_background` / `apply_sky_gradient_offset` en `fixed_tripod`) y sustracción uniforme de polución en la copia de cielo (`preprocess_subframe_lp`) para evitar huecos claros entre ramas.
  - Actualizado `kappa_sigma_kernel` (Rust y respaldo Python) a rechazo Kappa-Sigma iterativo (hasta 3 pasadas) para expulsar ramas móviles o residuos oscuros en el horizonte sin inflar la MAD.
  - Actualizado `compute_sky_ground_weights` en `compose_sky_ground_sdf_rs` (y respaldo Python) con *matting* de borde guiado por la luminancia local de `ground_layer` por franjas horizontales, filtrado de motas aisladas de 1 px y suavizado fino `3x3` preservando opaco el núcleo de ramas y hojas sin halos claros.

## [0.22.1] - 2026-12-09

### Añadido
* **Modo Star Tracker y Máscara Dinámica en Lluvias de Meteoros (`gui/tab_meteors.py`):**
  - Añadido selector de **Montura** en la Sección 3 (`Trípode Fijo (Suelo Estático)` / `Star Tracker (Seguimiento)`): en modo `Star Tracker` se omiten la extracción de asterismos, el *plate solving* y el cálculo/rebaseo de homografías (`H = None`), manteniendo las trazas en sus coordenadas originales.
  - Añadido selector de **Máscara Suelo** para `Star Tracker` (`Fija (Referencia / Actual)`, `Dinámica IA (Cada 4 frames)` reutilizando la clave anterior y `Dinámica IA (Cada frame)`), fijando la máscara del frame de referencia como máscara activa para la fusión final y reutilizando las máscaras en caché cuando no cambian los ficheros activos ni el modo.
* **Sesiones `.meteorloom` con ZIP Único de Máscaras (`core/meteors.py`, `gui/tab_meteors.py`):**
  - Añadidos botones **Guardar Sesión...** y **Cargar Sesión...** en la Sección 1 para persistir archivos, exclusiones, toma de referencia, parámetros, candidatos detectados (`MeteorCandidate`), homografías y radiante en formato `.meteorloom`.
  - Empaquetado de todas las máscaras de la sesión (referencia y por frame en PNG blanco/negro de 8 bits, deduplicadas) dentro de un único archivo `<nombre>_masks.zip` junto al `.meteorloom`.
* **Pruebas Unitarias (`tests/test_meteor_star_tracker_session.py`):**
  - Cobertura de serialización/carga `.meteorloom` con ZIP único, validación de tipo de sesión, omisión de homografías en `Star Tracker`, cálculo cada 4 frames y reutilización de máscaras en caché.

### Modificado
* **Sincronización de Versión (`v0.22.1`):**
  - Actualizada la versión a `0.22.1` en `core/__init__.py`, `astroloom_rs` (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`), `packaging/AstroLoom.iss`, `README.md`, `MANUAL_DE_USUARIO.md` y `CHANGELOG.md`.

## [0.22.0] - 2026-12-08

### Añadido
* **Nuevo Módulo `8. Visor` (`gui/tab_viewer.py`, `core/viewer_io.py`, `gui/main_window.py`):**
  - Pestaña dedicada entre **Panorámicas** y **Configuración** con carga perezosa, *drag & drop* (1 archivo o 2 simultáneos para comparar) y traducciones en `locales/es.json` y `locales/en.json`.
  - Carga rápida multi-formato (JPG, PNG, BMP, WebP, TIFF, RAW, FITS, XISF) en vista previa ágil y transición automática en segundo plano a resolución nativa completa al activar Zoom `1:1` o ≥ 85%.
  - Soporte para proyectos **`.devloom`** mostrando únicamente el acabado final renderizado en modo *headless* (reconstrucción de base recortada StarNet, `process_starless_base_array`, curvas `rgb`/`hue_sat`/`luma_sat`, PSF y `cached_ground_ai`).
  - Extractor unificado de metadatos (`extract_file_metadata`) con tabla filtrable en panel lateral para cabeceras FITS completas (tarjetas de 80 bytes hasta `END`), EXIF, tags TIFF, XISF y resumen del manifiesto `.devloom`.
  - Estirado rápido en pantalla (STF) acelerado por LUT de 16 bits en GPU, activado automáticamente en tomas lineales FITS/XISF.
  - **Comparador A/B sincronizado:** cortina divisoria vertical/horizontal sobre `MaskCanvas` (`split_view_enabled`), intercambio rápido `A ↔ B` (`Espacio`), selector de metadatos A/B y botón `Solo 1 imagen` en la barra superior.
  - Modo **Max. Visor (`F11` / `Esc`)** y panel lateral plegable (`F7` / `[`) para dedicar el máximo espacio posible a la imagen.
* **Zoom Continuo en `MaskCanvas` (`gui/canvas.py`):**
  - Añadido zoom continuo con `Ctrl + Rueda` (y con rueda simple cuando `wheel_zoom_enabled=True` sin herramientas activas) y paneo escalado por nivel de zoom, respetando la prioridad de pinceles, lupa y el visor Blink.
* **Pruebas Unitarias (`tests/test_viewer_tab.py`):**
  - Cobertura para extracción de metadatos FITS/PNG, carga en `load_viewer_image`, precedencia de rueda/pincel vs `Ctrl + Rueda` en `MaskCanvas` y flujo de `ViewerTab` (comparador A/B, filtrado y maximizado).

### Modificado
* **Sincronización de Versión (`v0.22.0`):**
  - Actualizada la versión a `0.22.0` en `core/__init__.py`, `astroloom_rs` (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`), `packaging/AstroLoom.iss`, `README.md`, `MANUAL_DE_USUARIO.md` y `CHANGELOG.md`.

## [0.21.2] - 2026-12-07

### Añadido
* **Cobertura de Pruebas y Validación en CI (`.github/workflows/ci.yml`, `astroloom_rs/src/`, `tests/`):**
  - Activada la ejecución real de `cargo test --lib` y `pytest` en modo *headless* (`QT_QPA_PLATFORM=offscreen`) en el flujo de integración continua.
  - Añadidos tests unitarios en Rust para parsers y validación de entrada (`fits_io.rs`, `nonlocal.rs`, `plate_solver.rs`, `project_codec.rs`, `rank.rs`, `psd_writer.rs`, `streaming_io.rs`, `lens_correction.rs`, `eclipse/wow.rs`) y validación Naga de los 10 shaders WGSL + alineación a 16 bytes de structs *uniform* en `gpu/kernels.rs`.
  - Añadidas pruebas de regresión de desbloqueo del hilo UI y máscaras 2D (`tests/test_developer_ui_unblock.py`), y migrado `tests/test_meteor_fix.py` a `pytest`.

### Modificado
* **Desbloqueo Completo del Hilo UI Qt y Optimización de Máscaras 2D (`gui/developer/`, `gui/tab_developer.py`):**
  - Añadidos `run_callable_task_modal` y soporte de cancelación cooperativa en `CallableTaskWorker` (`async_worker.py`).
  - Trasladadas fuera del hilo principal de Qt las operaciones pesadas `load_project` (con limpieza `deleteLater()` de `QProgressDialog`), `start_astro_reveal` (`1-Click Start Astro-Reveal`), `_apply_crop` (Lanczos4 multi-array) y `_do_save_project`, con guardas anti-reentrada y progreso en vivo.
  - Mantenidas las máscaras del Revelador en 2D `(H, W)` de extremo a extremo en `render_engine.py`, `tile_engine.py`, `pipeline_stages.py` y exportación TIFF/Web, eliminando expansiones redundantes a 3 canales y campos de caché duplicados en `DeveloperTab` y `LayerSyncBridge`.
* **Endurecimiento de Lanzadores y Scripts de Compilación Windows (`astroloom.bat`, `astroloom_debug.bat`, `build_exe.bat`):**
  - Añadido reenvío de argumentos (`%*`), activación automática de `ASTROLOOM_DEBUG=1` y rutas reales de logs en `%LOCALAPPDATA%\AstroLoom\logs\` (`astroloom_debug.bat`), además de comprobación de códigos de error y ruta correcta `dist\AstroLoom\AstroLoom.exe` en `build_exe.bat`.
* **Sincronización de Versión (`v0.21.2`):**
  - Actualizada la versión a `0.21.2` en `core/__init__.py`, `astroloom_rs` (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`), `packaging/AstroLoom.iss` y documentación.

### Corregido
* **Seguridad, Validación FFI en Rust e Integridad de E/S (Remediaciones de Auditoría P0–P3):**
  - Endurecida la frontera PyO3 en `astroloom_rs/src/` (`gpu/mod.rs`, `developer.rs`, `background.rs`, `deconv.rs`, `nonlocal.rs`, `photometry.rs`, `rank.rs`, `spatial_filters.rs`, `eclipse/nafe.rs`, `eclipse/wow.rs`) validando matrices no vacías, coincidencia de máscaras y kernels PSF impares mediante `PyResult` explícito sin `unwrap()` susceptibles de *panic*.
  - Añadida validación anti-overflow, comprobación de offsets/índices en catálogos astrométricos `ALCAT` (`plate_solver.rs`), codec `.devloom` (`project_codec.rs`, `core/project_io.py`) y `get_fits_bitpix` (`core/fits_io.py`, `astroloom_rs/src/fits_io.rs`).
  - Bloqueo de `DTD`/`<!ENTITY>` y límites de tamaño al parsear XML `.lcp`/Lensfun (`core/lens_profiles.py`), validación contra *path traversal* en `core/i18n.py` y `core/eclipse_collage.py`, descargas atómicas con `tempfile.mkstemp` + `os.replace` (`ai_denoise.py`, `ai_horizon.py`, `starnet_onnx.py`, `plate_solver.py`) y escritura temporal atómica al exportar desde `io_project_manager.py`.
* **Paridad Matemática, Calibración CFA, Concurrencia y GPU `wgpu`:**
  - Corregida la calibración pre-debayer CFA (`core/stacking.py`) para detectar si `master_dark` ya incluye la sustracción de bias antes de aplicar `master_bias` con `bias_pedestal`.
  - Corregida la paridad entre CPU, Rust y WGSL en *Blend If* (`_eval_blend_if_np` en `core/mask_layers.py`), *Vibrance* (`compose_layers.wgsl`), orden de saturación local en `apply_pre_curve_adjustments`, rodilla lineal HP en `estimate_ghs_params` (`core/ghs.py`) y guarda de tamaño mínimo de ROI en `inpaint_nonlocal_poisson_rs` (`nonlocal.rs`).
  - Corregida la alineación a 16 bytes de `QuantileParams` y `clear_resident_images` (`gpu/kernels.rs`), compactación de entradas huérfanas en `VramBufferPool` (`vram_pool.rs`), sincronización *thread-safe* con `RLock` en `core/gpu_backend.py`, caché LRU acotada y protegida en `_SOLVE_CACHE` (`core/plate_solver.py`), orden de limpieza en `clear_session()` (`history_presets.py`), correspondencia por `req_id` en `render_engine.py` y cancelación cooperativa sin bloqueos en `EclipseWorker` (`gui/eclipse_worker.py`).

## [0.21.1] - 2026-12-05

### Añadido
* **Motor GPU `wgpu` Paginado `Rgba32Float`, *Prefix Reuse*, Compositor de Capas y Teselas Zoom 1:1 (`astroloom_rs/src/gpu/`, `core/mask_layers.py`, `gui/developer/`):**
  - Añadido `PagedGpuSurface` (`paging.rs`) con texturas `Rgba32Float` paginadas bajo desalojo LRU y proxy global para exportaciones de 65+ MP (`~58.5 MP/s`) sin superar `max_storage_buffer_binding_size`.
  - Añadido `PrefixCache` de 3 etapas en VRAM (`prefix_cache.rs`) para reutilizar etapas previas al mover deslizadores de detalle tardío (`~2.0×` más rápido).
  - Añadido compositor de capas y *Blend If* en WGSL (`compose_layers.wgsl`, paridad `MAE = 0.000000`) y ruta thread-safe de teselas Zoom 1:1 en GPU (`render_tile_u8`, `~4.0×` más rápida que CPU).
* **Claridad Guiada Multi-escala, Textura Fina en $\log_2(Y)$ y *Blend If* (`astroloom_rs/src/spatial_filters.rs`, `blend.rs`, `gpu/shaders/sharpen_and_fx.wgsl`, `gui/widgets/mask_layers_widget.py`):**
  - Implementada `Claridad (Sin Halos)` (4 bandas guiadas en $\log_2 Y$ con *Guided Upsampling* $O(1)$) y `Textura Fina` (6 sigmas Gaussianas) en CPU Rust y GPU WGSL, con soporte en panel global y capas locales (incluida la capa *Starless*).
  - Añadido *Blend If* (fusión condicional por `Gris / R / G / B` en *Esta capa* y *Capa subyacente* con difuminado dividido).
* **Inpainting No-Local + Membrana de Poisson 32-bit y Fenwick Rank Filter (`astroloom_rs/src/nonlocal.rs`, `rank.rs`, `core/dust.py`):**
  - Añadido `poisson_heal_donor_rs`, `inpaint_nonlocal_poisson_rs` e `inpaint_mask_nonlocal` para eliminar motas de polvo y trazas preservando el grano natural del cielo en `f32`.
  - Añadido `apply_rank_filter_fenwick` (`Fenwick4096`, vecindarios `disc`/`square`/`diamond` hasta radio 250, complejidad $O(r\log B)$).
* **Pool de Memoria `scratch::Buf` y Cuantiles GPU sin Readback (`astroloom_rs/src/scratch.rs`, `quantile.wgsl`, `stacking.rs`):**
  - Añadido pool reciclado de 512 MiB con liberación automática tras 2 s de inactividad (`-65%` *page faults*), `percentile_kernel` $O(N)$ con `select_nth_unstable_by` e histograma GPU de 4096 bins (`quantile.wgsl`).

### Modificado
* **Curvas RGB `f32` de 4096 Muestras y Desbloqueo de `TileContext` (`astroloom_rs/src/developer.rs`, `gui/widgets/curve_widget.py`, `gui/developer/render_engine.py`, `tile_engine.py`):**
  - Elevada la LUT de curvas RGB a 4096 muestras `f32` (`4.4–5.0×` más rápida, sin *banding* en sombras profundas) y diferido `_build_tile_context` fuera del hilo UI Qt (`29.3 ms → 0.22 ms`).
* **Sincronización de Versión (`v0.21.1`):**
  - Actualizada la versión a `0.21.1` en `core/__init__.py`, `astroloom_rs` (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`), `packaging/AstroLoom.iss` y documentación.

### Corregido
* **Caché de Teselas Zoom 1:1 con Capas de Pincel (`core/mask_layers.py`):**
  - Estabilizada la clave de subcompuesto con `(has_brush_mask, brush_mask_shape, brush_mask_version)` y auto-incremento en `_BrushMaskDescriptor.__set__`, evitando invalidaciones espurias al reentrar en una misma zona a Zoom 1:1.

## [0.21.0] - 2026-12-04

### Añadido
* **Motor de Cómputo GPU `wgpu` y Pool de VRAM Reciclado (`astroloom_rs/src/gpu/`, `core/gpu_backend.py`, `core/denoise.py`, `gui/developer/`):**
  - Integrado backend de cómputo GPU `wgpu` (Vulkan / DX12 / Metal) con gestor de memoria VRAM reciclado (`vram_pool.rs`), cadena de *scrubbing* residente en GPU y shaders WGSL dedicados (`astro_denoise.wgsl`, `atrous_wavelets.wgsl`, `clarity.wgsl`, `deconv_rl.wgsl`, `proxy_fused.wgsl`, `stretch_and_resample.wgsl`), con conmutación automática a CPU Rayon ante fallos de dispositivo y liberación del pool al cerrar.
* **Control de Concurrencia por RAM (`WorkGate`), Caché con Spill LZ4 y Máscaras Dispersas CoW (`core/work_gate.py`, `core/buffer_cache.py`, `core/tiled_mask.py`, `astroloom_rs/src/tiled_mask.rs`):**
  - Añadido semáforo ponderado `WorkGate` en Apilador y Meteoros para limitar la memoria transitoria en vuelo según la RAM disponible y evitar picos OOM en sensores de alta resolución.
  - Añadida `SpillBufferCache` con compresión LZ4 y omisión de volcado a disco en borradores y previsualizaciones para proteger la vida útil (TBW) del SSD, con limpieza automática al salir.
  - Añadido motor nativo de máscaras dispersas `TiledMask256Rs` en Rust con semántica *Copy-on-Write* (CoW) para pincel y máscaras ráster.

### Modificado
* **Planificador `JobPool` por Slot y Equivariancia Log-Luminancia (`gui/developer/async_worker.py`, `core/stretch.py`, `astroloom_rs/src/spatial_filters.rs`):**
  - Implementado `JobPool` por slot con coalescencia y aborto de trabajos obsoletos sin acumulación en cola, pincel CoW en lienzo y caché `_LOG_DETAIL_CACHE` con kernel `compute_log_luma_detail_rs` para evitar recálculos espaciales al variar la exposición.
* **Unificación de Claridad y Controles de Interfaz (`gui/developer/`, `core/developer_presets.py`, `gui/tab_startrails.py`):**
  - Eliminada la claridad gaussiana heredada (`clarity_val`) en favor de la claridad de textura/detalle multiescala unificada.
  - Alineados los deslizadores de saturación (`0.00x` a `2.00x`) en el Revelador y capas locales, y reubicado el botón principal de ejecución en Startrails antes de la sección de exportación.
* **Sincronización de Versión (`v0.21.0`):**
  - Actualizada la versión a `0.21.0` en `core/__init__.py`, `astroloom_rs` (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`), `packaging/AstroLoom.iss` y documentación.

### Corregido
* **Paridad Tonal en Zoom 1:1, Máscaras de Capa y Exportación PSD (`gui/developer/`, `core/psd_export.py`, `gui/widgets/mask_layers/mask_definition_panels.py`):**
  - Corregida la paridad de contraste y tono en Zoom 1:1 entre el motor de teselas y el pipeline principal.
  - Corregida la sincronización de máscaras opcionales en capas de Estrellas y Ráster (incluyendo su exportación en PSD) y corregida la fuente estirada al previsualizar máscaras de luminancia.
* **Importación al Revelador, Auto-MTF con Bordes Negros y Cancelación en Apilador (`core/stretch.py`, `gui/main_window.py`, `gui/developer/io_project_manager.py`, `gui/tab_stacker.py`):**
  - Omitido el auto-estirado MTF al enviar imágenes ya estiradas desde otras pestañas al Revelador, ignorados los bordes negros de relleno en `calculate_sky_mtf_params` para no colapsar la mediana en panorámicas sin recortar, y corregido el estado del botón de cancelación y la ruta de salida en el Apilador.

## [0.20.1] - 2026-12-02

### Añadido
* **Kernels Nativos en Rust para Contaminación Lumínica, PCC y Deconvolución RGB (`astroloom_rs/src/developer.rs`, `photometry.rs`, `deconv.rs`):**
  - Añadidos `apply_parametric_light_pollution_rs` (`562.9 ms → 31.4 ms` en 24 MP), `estimate_background_median_mad_rs` mediante `select_nth_unstable` (`243.3 ms → 13.1 ms` en PCC) y `richardson_lucy_deconv_rgb_rs` compartiendo un único `Fft2dConvolver` entre R, G y B.
* **Streaming por Micro-Lotes en StarNet ONNX (`astroloom_rs/src/ai_preprocessing.rs`, `core/starnet_onnx.py`):**
  - Añadidas `prepare_starnet_stream_rs`, `extract_starnet_tile_batch_rs` y `write_starnet_tile_batch_inplace_rs` manteniendo intactas las funciones batch previas.

### Modificado
* **Desbloqueo del Hilo UI Qt en el Revelador (`gui/developer/`, `gui/widgets/mask_layers/`, `gui/dialog_presets.py`):**
  - Preprocesado Starless movido a `PipelineWorker`; refinado inmediato asíncrono tras soltar deslizadores, controles y gradientes; histogramas de capa muestreados a `256 px` con debounce de `80 ms`; y ejecución en `CallableTaskWorker` para ABE/RBF, Auto-PSF, pincel, horizonte IA/ráster, guardado `.devloom`, exportación y miniaturas de presets.
* **Estabilidad de Cachés, Exactitud Matemática y Zoom 1:1 (`gui/developer/`, `core/display_transfer.py`, `core/sharpening.py`, `core/dust.py`):**
  - Claves estables (`key_pre_lp`, `key_stars`), LUT `uint16` perezosa, milestones `linear`/`graded` en `tile_engine.py`, margen dinámico de tesela (`0..192 px`), alineación exacta de sigmoide en `compute_combined_stf_lut` (`pivot=0.35`, error máximo `0.3943 → 0.0044`), luminancia 2D compartida en USM y caché de `visualize_dust_spots`.
* **Paralelización ONNX y Exportación PSD (`core/starnet_onnx.py`, `core/ai_denoise.py`, `gui/developer/io_project_manager.py`):**
  - Micro-lotes `batch_size=4` (con fallback a `batch=1`) en StarNet y NAFNet ONNX, solapamiento de acumulación Hann en NAFNet y reutilización de hitos `shared_spatial`/`proc_sl` al exportar PSD.
* **Reducción del Consumo de RAM (`core/mask_layers.py`, `astroloom_rs/src/project_codec.rs`, `gui/developer/`):**
  - `_SUBCOMPOSITE_CACHE` (`256 MiB`) y `_REFINED_MASK_CACHE` (`96 MiB`) convertidas a `OrderedDict` LRU con clave reforzada (`_array_cache_token`) y bypass en exportación full-res.
  - Codec `.devloom` en lotes acotados (`DEVLOOM_CODEC_BATCH = 2`) con streaming PNG por filas (`-1447.7 MB` de pico WorkingSet en 24 MP), streaming StarNet ONNX (`528 MB` / `~2.1 GB` en 2× → `12 MB`), *Copy-on-Write* en `raw_linear_starless` y `ResolutionPyramid(max_levels=3)`.
* **Sistema de Tokens de Tema y Feedback en Barra de Progreso (`gui/`):**
  - Migración completa de colores, diálogos y widgets a tokens de tema e iconos SVG, fuente base `12 px`, paneles laterales colapsables a `340 px` y sustitución de modales de guardado/exportación/avisos por mensajes en barra de estado/progreso.
* **Sincronización de Versión (`v0.20.1`):**
  - Actualizada la versión a `0.20.1` en `core/__init__.py`, `astroloom_rs` (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`), `packaging/AstroLoom.iss` y documentación.

### Corregido
* **Exportación PSD Multicapa y Orton (`core/psd_export.py`, `gui/developer/pipeline_stages.py`):**
  - Corregido el orden de capas UI → PSD respetando capas intercaladas (`Fondo Starless`, `Suelo`, `Estrellas`), restauradas las máscaras algorítmicas (`compute_effective_layer_mask`), eliminado el doble estirado mediante lienzo acumulado (`running_canvas`) y corregida la doble aplicación de Orton cuando `image_starless` está presente.
* **Estabilidad de Eventos Qt (`gui/widgets/mask_layers/common.py`):**
  - Protegido `_GroupBoxResetPositioner.eventFilter` frente a eventos tardíos durante el cierre de widgets.

## [0.20.0] - 2026-12-01

### Añadido
* **Corrección Óptica de Lente con Perfiles `.lcp` y Lensfun (`core/lens_profiles.py`, `astroloom_rs/src/lens_correction.rs`, `gui/widgets/lens_profile_widget.py`):**
  - Parser de perfiles `.lcp` y base de datos XML de **Lensfun** (con descarga integrada `↓ Lensfun` y soporte `ptlens`/`poly3` TCA), lectura EXIF óptica, resolución en cascada, caché ACR, filtro por marca real de lente (53 marcas ACR) e integración transversal en Apilador, Revelador (con soporte Undo/Redo completo), Panorámicas, Startrails, Meteoros, Eclipses HDR y Collage.
  - Motor nativo en Rust (`LensRemapGrid`) con remapeo Lanczos-3, corrección de aberración cromática transversal (TCA con `ScaleFactor`), viñeteo (`VignetteModel` anidado) y Auto-Crop, además de bloqueo de Master Flat en el Apilador y rectificación previa de miniaturas panorámicas antes de máscara IA, borrador y ajuste astrométrico (`k1`/`k2` en BA).
* **Viewport GPU OpenGL (GLSL 330) y Superficies Desacopladas (`gui/canvas_viewport.py`, `gui/canvas.py`):**
  - Desacoplamiento del lienzo en superficies CPU/GPU con fallback automático a CPU en plataformas `offscreen` o entornos sin soporte OpenGL.
  - Shader GLSL 330 para LUT STF de 16 bits, alertas de clipping, comparador Antes/Después (`split-view`) y rotación en GPU, con invalidación de caché de `QImage` al pintar máscaras en OpenGL.
* **Alineación Astrométrica de Meteoros en 3 Niveles (`core/meteors.py`, `gui/tab_meteors.py`):**
  - Nueva resolución de homografías en cascada (`resolve_meteor_homographies`): **Nivel 1** (*Plate Solving* offline + interpolación temporal EXIF en SO(3) mediante `homography_from_so3` y `predict_so3_from_timestamps`), **Nivel 2** (asterismos/ORB con máscara de cielo `extract_sky_mask` y rechazo de enganches estáticos sobre el paisaje) y **Nivel 3** (encadenamiento adyacente para series largas sin solape directo).
  - Rebase dinámico de homografías al cambiar la toma de referencia (`rebase_meteor_homographies`) y recálculo automático del radiante.

### Modificado
* **Compactación de Interfaz en el Revelador (`gui/tab_developer.py`, `gui/widgets/collapsible_section.py`, `gui/widgets/precision_slider.py`, `gui/widgets/mask_layers_widget.py`):**
  - Diseño vertical compacto con deslizadores y secciones colapsables optimizadas, barra de creación de capas y botones de reinicio por grupo.
* **Modularización Arquitectónica y Portado a Rust (`core/panorama/`, `gui/ai_workers.py`, `gui/eclipse_worker.py`, `gui/developer/pipeline_stages.py`, `astroloom_rs/src/eclipse/nrgf.rs`, `core/icc_manager.py`):**
  - División de `core/panorama.py` en paquete modular (`geometry.py`, `models.py`, `session.py`, `stitcher.py`), extracción de workers dedicados (`ai_workers.py`, `eclipse_worker.py`) y etapas del pipeline (`pipeline_stages.py`).
  - Portado de la cadena NRGF y conversión `u8` ICC a Rust, junto con unificación del despacho de filtros coronales.
* **Sincronización de Versión (`v0.20.0`):**
  - Actualizada la versión a `0.20.0` en `core/__init__.py`, `astroloom_rs` (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`), `packaging/AstroLoom.iss` y documentación.

### Corregido
* **Estabilidad de Lienzo, Apilado y Panorámicas (`core/stacking.py`, `gui/canvas.py`, `core/panorama/`):**
  - Corregido el formato de puntos TPS en apilado, refresco de caché de textura/pixmap GL e ignorado del perfil problemático Irix 21mm.

## [0.19.4] - 2026-11-29

### Añadido
* **Presets Adaptativos con Capas Preparadas (`core/developer_presets.py`, `gui/dialog_presets.py`, `gui/developer/history_presets.py`, `gui/widgets/mask_layers_widget.py`):**
  - Nuevo formato `DeveloperPreset v1.2` con selección granular de bloques al guardar (`Tono y Suelo`, `Color`, `Estrellas y Detalles`), soporte de **Auto-MTF** automático sobre imágenes lineales, requisitos explícitos de máscara IA de cielo y StarNet++, y guardado/aplicación de capas de máscara preparadas.
* **Límite Dinámico de Resolución según RAM en Panorámicas (`core/panorama.py`, `gui/tab_panorama.py`):**
  - Nuevo selector de megapíxeles máximos del lienzo (`Auto` calculado según la RAM disponible a ~75 MB/MP pico, topes fijos o `Sin límite`).
* **Atajos de Navegación y Modo Debug (`gui/tab_developer.py`, `gui/developer/canvas_tools.py`, `gui/canvas.py`, `gui/tab_settings.py`, `core/log_hub.py`):**
  - Añadidos `Ctrl+1` (Zoom 1:1 nativo), `Ctrl+0` (Ajustar a pantalla) y `\` como alternativa a `Y` para el comparador Antes/Después, además de gestión robusta de foco al mantener `Espacio`.
  - Añadidos **Modo Debug** y botón **Abrir carpeta de logs** en Configuración (`gui/tab_settings.py`).

### Modificado
* **Fusión Multibanda y Composición Anti-Ghosting en Rust (`astroloom_rs/src/panorama.rs`, `astroloom_rs/src/spatial_filters.rs`, `core/panorama.py`, `core/stacking.py`):**
  - Integrados `MultiBandBlenderRs` y `scatter_voronoi_panel_rs` en Rust con liberación progresiva de niveles de pirámide (`std::mem::take`) para reducir el pico de memoria en mosaicos grandes.
  - Nueva función `compose_sky_ground_sdf_inplace_rs` para componer cielo y suelo *in-place* sin duplicar búferes de imagen.
* **Sincronización de Versión (`v0.19.4`):**
  - Actualizada la versión a `0.19.4` en `core/__init__.py`, `astroloom_rs` (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`), `packaging/AstroLoom.iss` y documentación.

## [0.19.3] - 2026-11-28

### Añadido
* **Instalador de Windows con Inno Setup (`packaging/AstroLoom.iss`, `.github/workflows/release.yml`):**
  - Nuevo instalador por usuario (`AstroLoom-Setup-x64.exe`, sin requerir UAC) junto al paquete portable `AstroLoom-windows-x64-portable.zip` y el archivo `AstroLoom-linux-x86_64.tar.gz`.

### Modificado
* **Empaquetado `one-dir` y Resolución de Rutas Frozen (`Astroloom.spec`, `core/config_manager.py`, `run_app.py`):**
  - Migración de PyInstaller `--onefile` a modo `one-dir` (`exclude_binaries=True` + `COLLECT`) con `gui/assets` incluido y `upx=False`.
  - `APP_ROOT` y `ROOT_DIR` resuelven `os.path.dirname(sys.executable)` cuando `sys.frozen` está activo.
* **Plantilla de Configuración y Control de Versiones (`config.default.json`, `.gitignore`):**
  - Añadido `"presets_dir": "presets"` a `config.default.json`; excluidos `config.json` y `ROADMAP.md` del seguimiento de Git y retirado `ROADMAP.md` junto a su enlace en `README.md`.
* **Sincronización de Versión (`v0.19.3`):**
  - Actualizada la versión a `0.19.3` en `core/__init__.py`, `astroloom_rs` (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`), `packaging/AstroLoom.iss` y documentación.

### Corregido
* **Sobrescritura Silenciosa de `config.json` (`core/config_manager.py`):**
  - `load_config()` ya no llama a `save_config()` cuando solo normaliza o repara rutas en memoria; únicamente persiste automáticamente cuando `config.json` no existía en disco.

## [0.19.2] - 2026-11-28

### Añadido
* **Deconvolución Óptica FFT 2D Nativa en Rust (`astroloom_rs/src/deconv.rs`, `core/deconvolution.py`):**
  - Nuevo convolucionador FFT 2D real (`realfft` + `rustfft` + `Rayon`) con frontera reflectiva exacta y pre-cálculo único del espectro de la PSF (`PSNR > 135 dB`, 2–3,3× más rápido que OpenCV `filter2D`, ~0,98 s en 24 MP con PSF 51×51).
  - Retirada completa de la ruta OpenCV `UMat`/OpenCL y de `_OPENCL_LOCK`, haciendo la deconvolución 100% *thread-safe* e independiente de drivers OpenCL.
* **Runtime ONNX Compartido (`core/onnx_runtime.py`):**
  - Unifica la gestión de sesiones ONNX, caché en disco (`models/.cache/`), expulsión/liberación de VRAM, listeners de degradación GPU→CPU, `enable_mem_pattern=False` en DirectML (Windows) y soporte de `CUDAExecutionProvider`/`ROCMExecutionProvider` en Linux para StarNet v2, NAFNet y SkySeg Horizon.
* **Utilidades Compartidas de Exportación (`gui/export_utils.py`) y CI Automatizado (`.github/workflows/ci.yml`, `.github/ci/verify_ci.py`):**
  - Diálogo y guardado unificado (TIFF 16/32-bit con ICC, PNG 16-bit, JPEG 8-bit) compartido entre Eclipses, Startrails, Meteoros y Panorámicas.
  - Pipeline de CI en Windows y Ubuntu (`cargo test --no-run`, `cargo clippy -- -D clippy::correctness`, `py_compile`, smoke tests Rust/Core y GUI `offscreen`).

### Modificado
* **Eliminación Completa de `scipy` (`core/mask_layers.py`, `gui/widgets/curve_widget.py`, `core/panorama.py`, `requirements.txt`, `Astroloom.spec`):**
  - Sustituidos `PchipInterpolator` por interpolación cúbica monótona de Fritsch–Carlson en NumPy puro (diferencia máxima `8.12e-16`) y `scipy.optimize.least_squares` por un solver Levenberg–Marquardt IRLS `soft_l1` con cotas (misma precisión RMS y ~10× más rápido). Ahorro estimado de 100–130 MB en el binario final.
* **Poda Masiva de Código Muerto y Fallbacks Python (~4.700 líneas netas eliminadas):**
  - Eliminados fallbacks Python obsoletos de `astroloom_rs` en toda la suite, módulo huérfano `gui/dialog_eclipse_collage.py`, puente CLI legacy `core/starnet_bridge.py`, `CoreMLExecutionProvider`, 7 exports Rust sin uso en `lib.rs` y métodos GUI huérfanos.
  - Activada la caché de configuración en `core/config_manager.py` y modularizado `astroloom_rs/src/eclipse.rs` (3.840L) en 7 submódulos bajo `astroloom_rs/src/eclipse/`.
  - `extract_exposure_info` en `core/eclipse.py` migrado a `astroloom_rs.scan_raw_metadata_rs`; unificados `undo()`/`redo()` en `gui/developer/history_presets.py` y desduplicado `generate_startrail` en `core/startrails.py`.
* **Arranque con Precarga Escalonada (`gui/main_window.py`, `gui/tab_stacker.py`):**
  - Apilador y Revelador se cargan durante el splash y las pestañas 3–8 se precargan de forma escalonada en segundo plano; arrastrar un `.devloom` sobre el Apilador conmuta automáticamente al Revelador.
* **Empaquetado Seguro (`Astroloom.spec`):**
  - `astroloom_rs` ahora es obligatorio en tiempo de build y `scipy` queda explícitamente excluido.
* **Sincronización Global de Versión:**
  - Actualización transversal a `v0.19.2` en `core/__init__.py`, motor Rust (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`) y documentación.

### Corregido
* **Estabilidad FFI en Rust (`astroloom_rs/src/`):**
  - Eliminados más de 50 `.unwrap()` y accesos inseguros (ahora devuelven `PyValueError` en lugar de abortar el proceso bajo `panic = "abort"`), corregido stride `* c` en `compute_red_excess_mask_rs` y `blend_meteor_capsule_lighten_rs`, y envuelto `recover_star_trail_colors_rs` en `py.allow_threads` + Rayon + interpolación circular de Hue.
* **Costuras/Bloques en Zoom 1:1 con Deconvolución y StarNet (`gui/developer/tile_engine.py`, `gui/developer/render_engine.py`):**
  - Corregido el bug por el que un hit en el milestone `pre_stars` pasaba `image_stars=None` al pipeline en modo `Solo Estrellas`/`Solo Fondo`, provocando un fallback `TOPHAT` inconsistente entre teselas. Corregidas también las claves `deconv_aspect_ratio` y `deconv_angle_deg` en `key_spatial`.
* **Paletas Dual-Band OSC y Aviso de Recorte de Negros (`astroloom_rs/src/photometry.rs`, `astroloom_rs/src/renderer.rs`, `core/histogram.py`):**
  - Corregida la normalización de `Foraxx` (percentil 99) y mezcla `Cannistra` para diferenciar claramente las paletas respecto a `HOO`; el aviso de recorte de sombras ahora se dispara si cualquier canal R, G o B cae a 0.
* **Fugas de RAM/VRAM y Bugs de UI/Core:**
  - Corregidos paso de maestros CFA y fuga de `curr_gray` en `core/substacking.py`, tensor 4D in-place en `core/starnet_onnx.py`, caché `_MASK_3D_CACHE` por `id()` y slider `unclip_stars_val` en `gui/developer/pipeline.py`, `key_pre_lp` en `render_engine.py`, refresco tras NAFNet, `_timer_ram` al cerrar, Drag & Drop de Collage/Stacker, señal `cancelled` en `QualityCullingWorker`, `before_u8` en split-view y preview PSD en `core/eclipse_collage.py`.

## [0.19.1] - 2026-11-27

### Añadido
* **Motor de Teselas Asíncrono 512×512 para Zoom 1:1 (`gui/developer/tile_engine.py`, `gui/developer/render_engine.py`, `gui/tab_developer.py`):**
  - Rejilla fija de teselas 512×512 con caché LRU, caché de hitos por tesela (`spatial`, `stars`, `linear_u16`) y ruta rápida LUT 1:1.
  - Prefetch concéntrico progresivo en segundo plano durante reposo (*Phase 3C*) con cancelación instantánea (0 ms) al interactuar.
* **Kernels Espaciales Nativos en Rust — Fases 2 y 3B (`astroloom_rs/src/spatial_filters.rs`, `astroloom_rs/src/lib.rs`):**
  - Nuevos kernels Rayon multihilo para ondículas à-trous (`atrous_wavelets_enhance_rs`), claridad (`apply_clarity_rs`), antiniebla (`apply_dehaze_rs`), contraste enmascarado (`adjust_contrast_masked_rs`), filtro autoguiado (`self_guided_filter_rs`), estirado MTF (`manual_stretch_rs`), reducción de ruido astronómica fusionada (`astro_denoise_rs`) y semilla de difusión estelar (`prepare_star_diffusion_seed_rs`), junto con apertura morfológica optimizada a escala 0.5×.
* **Persistencia de Caché AI Denoise en Proyectos `.devloom` (`core/project_io.py`, `gui/developer/io_project_manager.py`):**
  - Guardado y carga en 16 bits de las cachés de reducción de ruido IA (`starless_ai` y `ground_ai`) dentro del archivo de proyecto `.devloom`.

### Modificado
* **Scrubbing Fluido en Vivo 0.5× en Zoom 1:1 (`gui/developer/render_engine.py`, `gui/developer/async_worker.py`, `gui/developer/history_presets.py`):**
  - Previsualización interactiva a escala 0.5× mientras se arrastran los deslizadores en Zoom 1:1, con refinado atómico completo a resolución 1:1 al soltar.
* **Optimización del Pipeline de Revelado (`gui/developer/pipeline.py`, `core/mask_layers.py`, `core/deconvolution.py`, `core/orton.py`, `core/star_diffusion.py`, `core/sharpening.py`, `core/denoise.py`, `core/stretch.py`):**
  - Mejoras en el caché de etapas del pipeline, filtros espaciales y subcomposición de capas.
* **Créditos de Catálogos Astronómicos (`README.md`, `MANUAL_DE_USUARIO.md`):**
  - Añadidos reconocimientos a los catálogos Hipparcos, Tycho-2, Gaia DR3, IAU y HYG.
* **Sincronización Global de Versión:**
  - Actualización transversal a `v0.19.1` en `core/__init__.py`, motor Rust (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`) y documentación.

### Corregido
* **Eliminación de Pop-in y Parpadeos en Zoom 1:1 (`gui/developer/tile_engine.py`, `gui/developer/render_engine.py`, `gui/developer/history_presets.py`):**
  - Intercambio atómico del viewport y coalescencia de deslizadores para evitar aparición progresiva irregular de teselas y destellos de fallback obsoletos.
* **Deconvolución en Imágenes Pequeñas (`gui/developer/pipeline.py`):**
  - Corregida la inicialización de `dw_dec`/`dh_dec` al ajustar parámetros de deconvolución en imágenes de ≤800 px.

## [0.19.0] - 2026-11-26

### Añadido
* **Motor de Plate Solving Offline en Rust (`astroloom_rs/src/plate_solver.rs`, `core/plate_solver.py`):**
  - Resolución astrométrica completamente offline mediante índices ALCAT con soporte para catálogos estándar y profundos (*standard/deep*) desde la interfaz de Panorámicas y Revelador.
* **Ajuste Radial Conjunto y Nivelación de Horizonte SO(3) en Panorámicas (`core/panorama.py`, `gui/tab_panorama.py`):**
  - Optimización global mediante *joint radial bundle adjustment* y nivelación geométrica SO(3) del horizonte asistida por plate solving.
* **Capa de Anotaciones Astronómicas (`core/sky_annotations.py`, `core/data/sky_annotations.json`, `gui/widgets/mask_layers_widget.py`, `gui/developer/io_project_manager.py`, `Astroloom.spec`):**
  - Proyección geodésica desde ICRF y renderizado de capa RGBA transparente con las 88 constelaciones IAU, 325 estrellas nombradas y objetos Messier/NGC sobre imágenes resueltas por plate solving (disponible en el Revelador y en Panorámicas).

### Modificado
* **Refinamiento de Eclipses HDR (`astroloom_rs/src/eclipse.rs`, `core/eclipse.py`, `gui/tab_eclipse.py`, `gui/dialog_blink.py`, `gui/dialog_coronal_stack.py`):**
  - Mejoras en la fusión HDR de bracketing, estirado *asinh*, detección del disco solar e interfaz de usuario de Eclipses.
* **Unificación Centralizada de Versión (`core/__init__.py`, `locales/es.json`, `locales/en.json`, `gui/`):**
  - Centralización de la versión en `APP_VERSION` con interpolación dinámica `{version}` en traducciones, ventana principal, pantalla splash y pestaña de ajustes.
  - Actualización transversal a `v0.19.0` en `core/__init__.py`, motor Rust (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`) y documentación.

## [0.18.0] - 2026-11-25

### Añadido
* **Nuevo Diálogo y Motor de Exportación Web y Redes Sociales (`gui/dialog_web_export.py`, `gui/widgets/export_button.py`):**
  - **Plantillas Predefinidas Multiformato:** Exportación optimizada en un clic para Instagram Cuadrado (1:1, 1080x1080), Instagram Retrato (4:5, 1080x1350), Stories / Reels / TikTok (9:16, 1080x1920), Twitter/X Horizontal (16:9, 1200x675), AstroBin (4K UHD) y Web General (Full HD 1920 px).
  - **Conversión de Espacio de Color sRGB y Re-enfoque Adaptativo:** Conversión estricta al estándar sRGB para evitar desviaciones tonales en navegadores web y dispositivos móviles, acompañada de un filtro adaptativo de máscara de enfoque (USM) para compensar la pérdida de nitidez inherente al escalado descendente.
  - **Firma y Marcas de Agua Personalizadas:** Soporte para marcas de agua de texto o logotipos gráficos en PNG transparente con posicionamiento en 9 cuadrantes, escala y opacidad configurables.
  - **Control de Compresión con Estimación en Tiempo Real:** Ajuste fino de calidad JPEG y WebP con estimación interactiva del tamaño de archivo resultante en KB/MB.
  - **Botón de Exportación Unificado (`ExportButton`):** Componente integrado de forma homogénea en los módulos de procesado (Revelador, Eclipses HDR, Eclipses Collage, Startrails, Meteoros y Panorámicas) con menú desplegable para exportación rápida (TIFF 16-bit / PSD / etc.) o exportación web directa.
* **Lanzador de Diagnóstico y Depuración para Windows (`astroloom_debug.bat`):**
  - Nuevo script de arranque por lotes con consola de depuración abierta, detección de entorno virtual, registro exhaustivo de trazas (*stack traces*) y volcado de excepciones no controladas antes del cierre.
* **Modularización de Componentes de Gestión de Series Temporales (`gui/widgets/series_table_widget.py`, `gui/widgets/session_timeline_widget.py`):**
  - **`SeriesFilesTableWidget`:** Componente tabular reutilizable de alto rendimiento con generación asíncrona de miniaturas en memoria, lectura de metadatos EXIF fotográficos (exposición, ISO, apertura, focal), indicadores de calibración y ordenación avanzada.
  - **`SessionTimelineWidget`:** Cronograma temporal interactivo que segmenta tomas en bloques cronológicos de sesión para selección, filtrado, descarte por rangos y navegación reactiva.
  - Integración transversal en el comparador rápido **Blink Viewer**, **Startrails**, **Meteoros** y **Eclipses Collage**.
* **Modernización del Visor de Inspección Rápida y Descarte Blink (`gui/dialog_blink.py`):**
  - Modo de reproducción secuencial cíclica continua (*Blink Loop*) a velocidad regulable en fotogramas por segundo (FPS) y avance paso a paso con teclas de flecha.
  - Inspección de métricas estelares en tiempo real: cálculo de FWHM, excentricidad/redondez de estrellas, conteo estelar y calidad de fondo de cielo.
  - Integración del cronograma temporal de sesión y tabla con miniaturas para filtrado y descarte masivo con la tecla `Espacio`.
* **Arrastrar y Soltar Global (Global Drag & Drop) y Clasificación Inteligente (`gui/main_window.py`, `gui/widgets/drop_widgets.py`, `gui/tab_stacker.py`):**
  - Detección global de arrastre de archivos sobre la ventana principal: apertura inmediata de proyectos `.devloom` en el Revelador y enrutado automático de imágenes astronómicas hacia la pestaña activa.
  - Algoritmo de clasificación astronómica (`classify_astro_files`): catalogación automática por carpetas y nombres en *Darks*, *Flats*, *Bias*, *Suelo* y *Lights*.
  - En el Apilador, soltar archivos sobre el lienzo interactivo los asigna directamente a la pestaña de calibración activa.
* **Calibración Completa en Circumpolares (Startrails, `gui/tab_startrails.py`, `core/startrails.py`):**
  - Pestañas de calibración unificadas (Lights, Darks, Flats, Bias, Suelo) con soporte de calibración por Master Flat antes de la composición de trazas o cometas.
* **Panel de Diagnóstico de Modelos de Inteligencia Artificial (`gui/tab_settings.py`):**
  - Monitorización en tiempo real de la presencia, tamaño en disco y aceleración GPU DirectML de los pesos neuronales de StarNet++ v2 ONNX, NAFNet Denoise y SkySeg Horizon AI, con botón de informe de diagnóstico manual.

### Modificado
* **Resiliencia ante Falta de Memoria (OOM) en Pipelines de Inteligencia Artificial (`core/ai_denoise.py`, `core/starnet_onnx.py`, `gui/developer/ai_workers_controller.py`):**
  - Captura proactiva de `MemoryError` y excepciones de asignación en GPU DirectML y CPU durante la inferencia de StarNet v2 y NAFNet Denoise (cielo y suelo).
  - Recolección de basura forzada (`gc.collect()`) y diálogos explicativos con recomendaciones directas (aumentar el *Stride*, realizar recortes, activar caché en disco o liberar VRAM).
* **Gestión de Cierre de Aplicación y Purga de Archivos Temporales (`gui/main_window.py`):**
  - Confirmación interactiva antes de salir si existen modificaciones sin guardar en el proyecto del Revelador.
  - Limpieza automática y segura de directorios temporales residuales en `%TEMP%` (`starnet_run_*`, `astroloom_pano_burst_*`, `astroloom_temp_*`) y detención de temporizadores de monitorización de RAM.
* **Sincronización Global de Versión:**
  - Actualización transversal a `v0.18.0` en motor Rust (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`), ventana principal, pantalla splash, diálogos y localizaciones multilingües (`es.json`, `en.json`).

### Corregido
* **Restauración de Parámetros Finos en Presets e Historial del Revelador (`gui/developer/history_presets.py`):**
  - Corregida la omisión de controles finos de enfoque/nitidez (radio, detalle, máscara, alcance), balance de color (SCNR verde, desaturación de magentas/unpurple, paleta dualband, balance fotométrico PCC Kr/Kb) y tono de suelo (EV, sombras, punto negro) al aplicar presets o deshacer/rehacer acciones.
* **Marcado de Proyectos Recortados (`gui/developer/io_project_manager.py`):**
  - Asegurada la activación de la bandera `_is_cropped` al recargar proyectos `.devloom` que contenían un recorte espacial previo.
* **Cancelación Reactiva de Segmentación de Horizonte (`gui/worker.py`):**
  - Incorporada señal de cancelación (`cancelled`) y comprobación de parada en `AIHorizonWorker` para evitar bloqueos de interfaz al detener la detección asistida de horizonte.
* **Depuración de Alias y Normalización de Señales (`core/`, `gui/developer/panels/`):**
  - Eliminación de alias obsoletos en submódulos de `core/` y normalización de señales PySide6 en paneles de control del Revelador.

## [0.17.2] - 2026-11-22

### Añadido
* **Aceleración Nativa en Rust para Panorámicas y Corrección Geométrica (`astroloom_rs/src/panorama.rs`, `core/panorama.py`):**
  - **Kernels In-Place de Viñeteo y Ganancia:** Evaluación continua en memoria del modelo polinomial radial de viñeteo (órdenes 4 y 6) y ganancia (`apply_vignette_gain_inplace_rs`), eliminando asignaciones intermedias de arrays en Python.
  - **Curvatura de Arco Zero-Mesh:** Algoritmo analítico de curvatura en Rust Rayon multihilo que modela la deformación vertical suave del arco galáctico o el horizonte terrestre sin discretización por mallas poligonales.
  - **Previsualización Rápida Borrador (*Fast Draft Preview* al 25%, `gui/tab_panorama.py`):** Flujo de trabajo interactivo que computa el mosaico previo a un cuarto de escala en segundos, permitiendo validar alineación, balance de costuras y curvatura antes de ejecutar el cosido final a resolución completa.
  - **Soporte de Arrastre de Archivos (*Drag & Drop*) en Panorámicas:** Habilitada la carga directa de imágenes arrastrándolas sobre la lista de teselas o el lienzo del módulo.
  - **Registro Exhaustivo en LogHub:** Trazabilidad detallada en tiempo real de cada hito del proceso panorámico (detección de puntos clave, emparejamiento, cálculo de homografías, curvatura y fusión).

### Modificado
* **Refactorización Modular de la Arquitectura del Revelador (`gui/developer/`, `gui/tab_developer.py`):**
  - Descomposición limpia del módulo `DeveloperTab` en 6 Mixins especializados con responsabilidades desacopladas:
    - `RenderMixin` (`gui/developer/render_engine.py`): Motor de render asíncrono, pirámide multi-escala de proxies y actualización LUT 1D ultrarrápida.
    - `AIWorkersMixin` (`gui/developer/ai_workers_controller.py`): Orquestación de workers y ciclo de vida para StarNet++ v2, NAFNet denoise cielo/suelo, ABE y calibración PCC.
    - `CanvasToolsMixin` (`gui/developer/canvas_tools.py`): Herramientas interactivas de lienzo, barras flotantes, recorte, máscaras manuales y pipetas.
    - `LayerSyncMixin` (`gui/developer/layer_sync_bridge.py`): Sincronización bidireccional entre capas, máscaras y lienzo, reseteos selectivos y gestión de motas de polvo.
    - `HistoryPresetsMixin` (`gui/developer/history_presets.py`): Pila transaccional de Undo/Redo y gestión de presets.
    - `ProjectIOMixin` (`gui/developer/io_project_manager.py`): Entrada/salida de proyectos `.devloom`, capas ráster y exportación multipropósito PSD/TIFF.
* **Sincronización Global de Versión:**
  - Actualización transversal a `v0.17.2` en motor Rust (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`), ventana principal, pantalla splash, diálogos y localizaciones multilingües (`es.json`, `en.json`).

### Corregido
* **Prevención de Desbordamiento Aritmético en Fusión Multibanda (`core/panorama.py`):**
  - Incorporado un margen de seguridad (*headroom*) de 8192 niveles en `MultiBandBlender` para evitar desbordamiento de enteros con signo de 16 bits en zonas de alta luminosidad y núcleos galácticos.
* **Preservación de Cachés IA y Capas de Máscaras en el Revelador (`gui/developer/pipeline.py`, `gui/tab_developer.py`):**
  - Corregida la invalidación indeseada de las cachés de inferencia StarNet++ / AI Denoise y capas de máscaras durante operaciones de recorte (*crop*) y la navegación por el historial de deshacer/rehacer (*undo/redo*).
* **Conexión de Señales en Panorámicas (`gui/tab_panorama.py`):**
  - Restauradas conexiones de señales que quedaban desconectadas durante la inicialización de la interfaz gráfica.

## [0.17.1] - 2026-11-21

### Añadido
* **Arsenal Coronal Avanzado y Filtros Matemáticos Especializados en Eclipses Solares (`core/eclipse.py`, `astroloom_rs/src/eclipse.rs`, `gui/tab_eclipse.py`):**
  - **Realce de Estructuras Oscuras (*Dark Structure Enhancement*):** Detección y acentuación selectiva de cavidades coronales, canales de filamentos y corredores magnéticos sin empastar las sombras del disco lunar ni generar artefactos de saturación sobre los bucles brillantes de plasma.
  - **Comparador Interactivo en Pantalla Dividida (*Split-View Comparison*):** Modo de previsualización dividida interactiva vertical u horizontal sobre el lienzo principal con deslizador en tiempo real (`SplitViewHelper`), permitiendo contrastar de forma directa el antes y después de cualquier filtro coronal.
  - **Filtro Armónico FNRGF y Supresión de Aliasing Cartesiano:** Eliminación completa de artefactos de rejilla cartesiana en FNRGF mediante transformada de Fourier en sectores angulares equidistantes.
  - **Ecualización de Gradiente Crepuscular (*Twilight Sky Gradient Equalization*):** Supresión matemática del gradiente asimétrico de cielo crepuscular durante la totalidad solar.
  - **Conmutación A/B Instantánea, Radio Lunar Dual y Balance Térmico Solar Dual:** Alternancia de visualización A/B directa, control independiente de radios lunares interior/exterior y compensación térmica solar dual.

* **Documentación Científica y Fundamentos Algorítmicos (`MANUAL_DE_USUARIO.md`):**
  - **Nueva Sección 11: Fundamentos Científicos, Algoritmos y Agradecimientos:** Desglose matemático riguroso de los módulos de Apilador (TPS, Kappa-Sigma ponderado por FWHM, SDF), Revelador (RBF, MTF invertible, GHS, PCC Gaia DR3 Theil-Sen, Wavelets B3-Spline) y Eclipses (Steerable G2, Larson-Sekanina, SWAP, WOW, NAFE, NRGF, MGN).
  - **Agradecimientos Institucionales y Personales:** Reconocimiento expreso a Pere Guerra Serra (autor de Agentic Eclipse Library - AEL y *"A Faithful Corona"*), Raúl Hussein (@rahusga), Miloslav Druckmüller, Chris Gilly, Martin Broser, Nikita Misiura y a las misiones espaciales ESA Gaia y Megvii.
  - **Catálogo Bibliográfico de Referencia:** Incorporación de 15 referencias de papers científicos revisados por pares en astrofísica, procesamiento coronal y visión por computador.

### Rendimiento y Optimización
* **Migración Completa de Filtro NAFE a Rust Nativo (`astroloom_rs/src/eclipse.rs`, `core/eclipse.py`):**
  - Convolución bidimensional nativa mediante `realfft` y evaluación paralela multinivel con Rayon en memoria compartida, acelerando drásticamente el cálculo de la ecualización difusa adaptativa al ruido.
* **Migración Completa de Filtro WOW a Rust Nativo (`astroloom_rs/src/eclipse.rs`, `core/eclipse.py`):**
  - Filtrado de blanqueamiento optimizado de ondículas (*Wavelet-Optimised Whitening*) nativo en Rayon con suavizado gaussiano recursivo IIR.
* **Pipeline Reactivo de Doble Fase (Proxy 50% y Render Final 1:1, `core/eclipse.py`, `gui/tab_eclipse.py`):**
  - Generación de proxy reactivo a media resolución durante el arrastre de deslizadores y renderizado automático 1:1 a resolución completa al confirmar o exportar.

### Modificado
* **Barra de Progreso Unificada en Lienzo (`CanvasFooterBar`, `gui/widgets/viewer_toolbar.py`):**
  - Dimensiones optimizadas a 290x16 px con borde de alto contraste (`#475569`) y tipografía de legibilidad mejorada en todos los módulos de visor.
* **Refinamiento de Filtros SWAP y Larson-Sekanina (`core/eclipse.py`, `astroloom_rs/src/eclipse.rs`):**
  - Incorporada compuerta radial continua de transición y parámetro `radius_max_factor` en SWAP; protección estricta con máscara de disco para prevenir fugas y sombras fantasma en Larson-Sekanina.
* **Sincronización Global de Versión:**
  - Actualización transversal a `v0.17.1` en motor Rust (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`), ventana principal, pantalla splash, diálogos y localizaciones multilingües (`es.json`, `en.json`).
* **Infraestructura y CI/CD:**
  - Actualización a Node 24 en GitHub Actions, soporte de compilación Linux y pipeline de release directo vía pip.

## [0.17.0] - 2026-11-19

### Añadido
* **Purga Inteligente Anti-Satélites por Transformada de Hough Probabilística (`core/startrails.py`, `gui/tab_startrails.py`):**
  - **Detección Geométrica Lineal Rápida:** Algoritmo basado en `cv2.HoughLinesP` para identificar trazas rectilíneas de satélites en órbita baja y trayectorias transitorias de aeronaves en series circumpolares.
  - **Procesamiento Multiescala a 50%:** Reducción previa a media resolución exacta para acelerar drásticamente el escaneo manteniendo una calibración de sensibilidad óptima para trazas tenues.
  - **Evaluación Monocanal:** Análisis sobre canal de luminancia / canal verde que minimiza el consumo de memoria y maximiza la velocidad de cálculo en series densas de cientos de tomas.

* **Integración de Herramientas Estadísticas y de Contraste en el Revelador (`core/stretch.py`, `core/sharpening.py`, `core/background_extraction.py`, `core/mask_layers.py`, `gui/developer/`):**
  - **Estirado Estadístico Adaptativo (*Statistical Stretch*):** Normalización de fondo con detección robusta de mediana y desviación absoluta de la mediana (MAD), estirando el rango dinámico de objetos astronómicos sin sobreexponer estrellas ni saturar núcleos brillantes.
  - **Claridad de Textura y Micro-contraste (*Texture Clarity*):** Realce de micro-estructuras de polvo cósmico y filamentos nebulares mediante filtrado guiado laplaciano de alta fidelidad.
  - **Extracción Automática de Fondo (*Automatic Background Extraction - ABE*):** Modelado polinomial multivariante de superficie 2D para supresión uniforme de gradientes complejos de contaminación lumínica y viñeteo residual.
  - **Ajustes Avanzados de Capas de Composición:** Mayor flexibilidad en la modulación fotométrica independiente por capas de ajuste y máscaras tonales.

* **Ondículas Multiescala / Separación de Frecuencias (*À Trous Wavelet Transform*, `core/sharpening.py`, `gui/developer/panels/panel_sharpening.py`):**
  - **Control de Estructura:** Realce selectivo de planos de frecuencia intermedia correspondientes a bandas de polvo galáctico y filamentos gaseosos de la Vía Láctea sin inflar el tamaño de las estrellas ni amplificar el grano fino.
  - **Control de Atenuar Fondo:** Modulación de la capa residual de frecuencia ultra-baja para rebajar el pedestal lumínico del cielo y acentuar el contraste del espacio profundo.

* **Visor de Inspección de Tomas (*Blink Viewer*, `gui/dialog_blink.py`):**
  - Nueva ventana especializada para revisión secuencial y cribado ágil de series temporales de capturas astronómicas.
  - Reproducción con cadencia regulable (FPS), navegación rápida con teclas de flecha, zoom y desplazamiento sincronizados, e histograma para detección instantánea de ráfagas con nubes, saltos de guiado o paso de satélites.

* **Discriminación de Balizas Aeronáuticas y Resalte Multitrazas en Meteoros (`core/meteors.py`, `gui/tab_meteors.py`):**
  - **Filtro Anti-Aviones por Luces Intermitentes:** Detección de patrones periódicos y espaciados regulares de balizas de navegación aérea para excluirlas automáticamente del catálogo de candidatos a meteoros.
  - **Resalte Multitrazas Global y Sincronizado (`chk_highlight_all`, `btn_view_composite`):** Capacidad de previsualizar simultáneamente todas las trazas detectadas tanto sobre los fotogramas fuente individuales como re-proyectadas sobre la imagen compuesta de referencia.

### Rendimiento y Optimización
* **Pipeline de Exportación Zero-Copy en Rust e In-Place (`astroloom_rs`, `gui/developer/pipeline.py`, `core/psd_export.py`):**
  - Evaluación del grafo de capas en un solo paso fusionado directamente en memoria compartida de Rust Rayon, prescindiendo por completo de arrays y conversiones intermedias de NumPy.
  - Conversión y volcado directo a enteros `uint16` in-place, optimizando en un $40-60\%$ los tiempos de exportación de proyectos `.devloom` y exportación a PSD multicapa de 16 bits.
* **Exportación PSD Multicapa en Paralelo (`core/psd_export.py`, `gui/tab_developer.py`):**
  - Compresión y generación de canales de capas en hilos concurrentes en segundo plano con soporte de cancelación asíncrona.
* **Revelador Proxy de Ultra-Baja Latencia (`gui/canvas.py`, `gui/developer/pipeline.py`):**
  - Generación reactiva de proxies a resolución adaptada para interacción fluida de controles y curvas en imágenes de 24 a 60 MP.
* **Reducción de Ruido Cromático SCNR Optimizada (`astroloom_rs/src/photometry.rs`):**
  - Supresión de tonos verdes espurios en espacio lineal con kernel nativo SIMD de alta velocidad.
* **Saneamiento y Depuración de Código Huérfano:**
  - Poda exhaustiva de funciones huérfanas y código en desuso en los módulos `core/` y `gui/`, reduciendo la complejidad técnica y acelerando la mantenibilidad.

### Modificado
* **Unificación de Interfaz con Barra de Progreso en Lienzo (`CanvasFooterBar`, `gui/widgets/viewer_toolbar.py`):**
  - Supresión de barras de progreso dispersas y heterogéneas, sustituidas por un componente integrado de forma nativa en la parte inferior de cada visor (`MaskCanvas`).
  - Integrado homogéneamente en Revelador, Circumpolares, Meteoros, Panorámicas, Eclipses (HDR y Collage), Apilador y exportación PSD.
* **Sincronización Global de Versión:**
  - Actualización transversal a `v0.17.0` en motor Rust (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`), ventana principal, pantalla splash, diálogos y localizaciones multilingües (`es.json`, `en.json`).

### Corregido
* **Máscaras Continuas en Zoom 1:1:**
  - Saneamiento de arrays de máscara `float32` C-contiguos para evitar fallos de renderizado al inspeccionar a máxima resolución 1:1 con backend nativo de Rust.
* **Estabilidad y Configuración de Pruebas:**
  - Añadido `pytest.ini` consolidando el suite de tests unitarios y de integración con 369 pruebas verificadas en verde.

## [0.16.0] - 2026-11-17

### Añadido
* **Módulo y Panel de Máscara de Enfoque y Nitidez (*Sharpening / USM*, `core/sharpening.py`, `gui/developer/panels/panel_sharpening.py`, `gui/developer/pipeline.py`):**
  - **Motor Matemático de Realce de Altas Frecuencias:** Implementación de *Unsharp Masking* clásico y multiescala para restituir microcontraste en texturas del terreno, polvo interestelar y estructuras de cielo profundo sin generar halos agresivos.
  - **Controles de Precisión de Enfoque:** Deslizadores de *Cantidad* (0% a 150%), *Radio* (0.5 a 3.0 px) y *Detalle* (0% a 100% con supresión adaptativa de sobreimpulso y ruido).
  - **Máscara de Bordes con Previsualización Interactiva Monocroma:** Deslizador de *Máscara* (0% a 100%) que restringe el afilado exclusivamente a contornos y bordes contrastados; incluye botón de inspección visual en blanco y negro y soporte ergonómico para visualizar la máscara en tiempo real manteniendo pulsada la tecla `Alt` mientras se arrastra el deslizador.
  - **Selector de Ámbito Espacial:** Posibilidad de confinar el enfoque a `Solo Suelo (Recomendado)` mediante la máscara semántica de IA, `Cielo sin Estrellas` (protegiendo los centros estelares) o `Todo el Fotograma (Global)`.
  - **Integración No Destructiva en Pipeline:** Incorporado al árbol de renderizado reactivo del Revelador y serializado automáticamente en proyectos `.devloom`.

* **Aceleración Nativa en Rust para Eclipses Solares (`astroloom_rs/src/eclipse.rs`, `core/eclipse.py`, `gui/tab_eclipse.py`):**
  - **Centrado Solar Automático en Rust (`center_solar_disc_rs`):** Detección ultra-rápida del centroide del disco solar mediante umbralizado multihilo, filtrado estadístico de outliers y cálculo de momentos de orden cero y uno, ejecutado en menos de 3 ms por fotograma.
  - **Estirado Arcsinh Basado en Luminancia en Registros (`asinh_stretch_luma_rs`):** Kernel Rayon paralelo que aplica estirado no lineal sobre la señal de luminancia manteniendo intacta la fotometría de color cromático y previniendo quemaduras cromosféricas en el limbo.
  - **Fusión HDR Coronal Multiescala en Rust (`coronal_hdr_fusion_rs`):** Combinación ponderada de series de bracketing coronal ejecutada directamente en memoria contigua en paralelo, acelerando la fusión de series densas de exposiciones y optimizando la respuesta visual.

* **Resiliencia de Hardware: Fallback Dinámico GPU $\rightarrow$ CPU en IA (`core/ai_denoise.py`, `core/starnet_onnx.py`, `gui/main_window.py`):**
  - **Recuperación Automática sin Pérdida de Trabajo:** Detección de agotamiento de memoria gráfica (*CUDA Out of Memory* o excepciones en backends DirectML/TensorRT), conmutando en caliente y de forma transparente a ejecución por CPU sin abortar la tarea ni desestabilizar la aplicación.
  - **Píldora de Telemetría Superior:** Indicador visual `⚠️ Fallback CPU (VRAM)` en la esquina superior de la ventana principal con tooltip diagnóstico y descarte interactivo por clic.
  - **Caché Persistente de Grafos ONNX y Padding Dinámico:** Reutilización de sesiones ONNX pre-compiladas en memoria y ajuste dinámico de dimensiones sin artefactos perimetrales.

* **Caché LRU Unificada de Pipeline con Presupuesto de RAM (`core/buffer_cache.py`, `gui/tab_developer.py`):**
  - Gestor inteligente de memoria para hitos del pipeline multicapa del Revelador con cuota estricta configurable en MB/GB, purgando ordenadamente los estados menos recientemente utilizados (*Least Recently Used*) para erradicar fugas de memoria al procesar composiciones densas en 4K/8K.

* **Registro de Actividad y Telemetría Centralizada (`core/log_hub.py`, `gui/dialog_activity_log.py`, `gui/main_window.py`):**
  - Nueva ventana flotante e interactiva de telemetría y diagnósticos, accesible mediante botón dedicado en la cabecera, para inspección en tiempo real de operaciones de fondo, tiempos de cómputo y consumo de hardware.

* **Pantalla de Carga y Bienvenida Inmediata (*Splash Screen*, `gui/splash.py`, `run_app.py`):**
  - **Aparición Instantánea en Frío (< 80 ms):** Despliegue inmediato de una ventana frameless moderna con diseño Slate espacial, bordes redondeados y renderizado vectorial de iconografía astrofotográfica mientras Python carga las librerías pesadas en RAM.
  - **Monitoreo de Arranque y Estado en Tiempo Real:** Barra de progreso reactiva con mensajes informativos paso a paso durante la inicialización de cada pestaña del flujo de trabajo (Apilador, Revelador, Eclipses, Trazas de Estrellas, Meteoros, etc.), garantizando una experiencia fluida y profesional desde el primer milisegundo de ejecución.

### Rendimiento y Optimización
* **Purga Definitiva de Numba (LLVM JIT) y Unificación Nativa en Rust Rayon (`astroloom_rs`, `core/`):**
  - **Eliminación Total de Dependencias LLVM:** Desacople y eliminación completa de `numba>=0.58.0` y `llvmlite` del entorno de ejecución y `requirements.txt`, aligerando la huella en disco en ~114 MB.
  - **Aceleración Drástica del Arranque en Frío (*Cold Start*):** Reducción neta de **2.36 segundos** en el tiempo de inicialización de la aplicación (de ~3.8 s a 1.43 s al levantar la ventana principal), al suprimir los ciclos de importación y *warmup* JIT de Numba en `core/mask_layers.py`, `core/histogram.py`, `core/meteors.py` y `core/stacking.py`.
  - **Motor Nativo de Mapeo LUT de 16 a 8 Bits en Rust (`apply_display_lut16_rs`, `apply_display_lut16_dual_rs`):** Implementación multihilo con Rayon para arrastre en tiempo real de deslizadores de estirado MTF, GHS y curvas tonales a más de 4.000 FPS (0.24 ms por fotograma de 2 MP), duplicando la velocidad de Numba y superando en $65\times$ la indexación `np.take`.
  - **Cálculo de Histograma de 4 Canales en OpenCV C++ Multihilo (`_compute_histogram_cv`):** Sustitución de los kernels JIT por `cv2.calcHist` acelerado con instrucciones SIMD AVX2/SSE (~1.0 ms para 130.000 muestras) sin consumo extra de memoria.
  - **Conexión Multihilo Configurable en Detección de Meteoros:** Vinculación directa con el parámetro `"cpu_workers"` de Ajustes, alcanzando entre 8.7 y 10 fotogramas RAW Nikon NEF decodificados y analizados por segundo con 14–16 hilos.

### Modificado
* **Integración de Versión y Monitor de RAM en Cabecera de Pestañas (`gui/main_window.py`, `gui/theme.py`):**
  - **Eliminación de la Barra de Estado Inferior:** Supresión de la barra inferior permanente (`QStatusBar`) para maximizar la altura útil de pantalla dedicada al lienzo interactivo y las herramientas de procesado.
  - **Cabecera Multifunción en Esquina Superior:** Reubicación de la píldora de versión del motor (`● AstroLoom Engine v0.16.0`), alerta reactiva de degradación de hardware, monitor continuo de memoria RAM (% y GB utilizados) con refresco por temporizador, y acceso directo al Registro de Actividad en la barra de pestañas (`QTabWidget.setCornerWidget`).
* **Rediseño del Gestor de Presets con Galería Visual de Tarjetas (`gui/developer/panels/panel_presets.py`, `gui/dialog_presets.py`, `core/developer_presets.py`):**
  - Simplificación del panel lateral de presets sustituyendo listas técnicas densas por una galería visual exclusiva basada en tarjetas interactivas (*cards*) con previsualizaciones gráficas.
  - **Guardado Seguro sin Colisión de Máscaras:** El serializador de presets omite automáticamente máscaras vectoriales o de pincel locales de usuario para evitar sobreescritura indeseada en proyectos receptores.
* **Armonización y Alineación Ergonómica en Pestañas (`gui/tab_developer.py`, `gui/tab_eclipse.py`, `gui/tab_stacker.py`, `gui/tab_meteors.py`, `gui/tab_startrails.py`):**
  - Estandarización visual de cabeceras, botones de acción rápida, márgenes y separación en todas las pestañas de la suite.
  - Limpieza exhaustiva de máscaras superpuestas en el lienzo (`gui/canvas.py`), evitando artefactos residuales o desincronización de trazado al alternar herramientas.

### Corregido
* **Robustez en el Fallback Puro NumPy de Apilado (`core/stacking.py`):**
  - Subsanada la excepción latente `TypeError: 'NoneType' object does not support item assignment` en el procesamiento de franjas por CPU cuando no se dispone de aceleradores binarios.
  - Conexión nativa multihilo `astroloom_rs.median_kernel` en la generación de tomas maestras de calibración (`generate_master_calibration`), eliminando la degradación de rendimiento previa en Darks, Flats y Bias.
* **Monitor de Rendimiento en Ajustes (`gui/tab_settings.py`):**
  - Actualizado el indicador de hardware para reportar formalmente el estado de `Aceleración Nativa (Rust Rayon)`.
* **Sincronización Global de Versión:**
  - Actualizada la versión a `v0.16.0` en ventana principal, pantalla splash, diálogos, archivos de configuración de Rust (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`) y localizaciones multilingües (`es.json`, `en.json`).

## [0.15.1] - 2026-11-15

### Añadido
* **Aceleración Nativa en Rust para Curvas Selectivas Tono y Luminancia (`astroloom_rs/src/developer.rs`, `core/stretch.py`):**
  - **Kernel Fused Rayon (`apply_hue_luma_curves_fused_rs`):** Evaluación conjunta y en paralelo sobre registros de CPU de las curvas *Hue vs Saturation* y *Luma vs Saturation*, suprimiendo las lentas conversiones de ida y vuelta RGB $\leftrightarrow$ HSV de OpenCV.
  - **Fusión Directa con Máscara de Cielo:** Aplicación de la máscara de cielo/suelo en el mismo bucle sin asignaciones intermedias de memoria, logrando una aceleración $>10\times$ en el pipeline de revelado.
  - **Función Envoltorio y Fallback Automático (`core/stretch.py`):** Integración transparente con fallback vectorizado a OpenCV multidimensional (`mask_3d`) ante ausencia de binarios nativos.

* **Pintado de Pincel Continuo Acelerado en Rust (`astroloom_rs/src/developer.rs`, `gui/canvas.py`):**
  - **Kernel Nativo de Estampado de Trazo (`stamp_brush_stroke_rs`):** Trazado continuo entre pares de puntos $(p_0, p_1)$ evaluando la cápsula delimitadora con interpolación suave polinómica Hermite ($1 - (3t^2 - 2t^3)$).
  - **Acumulación de Flujo Realista y Borrado Rápido:** Gestión de memoria C-contigua *in-place* con búfer de trazo que modela el flujo (*flow*) de pintura sin saturaciones artificiales ni retraso de hilo de interfaz.
  - **Cálculo Analítico de Región de Interés (ROI):** Retorno de rectángulos sucios (*dirty rect*) para refresco quirúrgico de pantalla.

### Rendimiento y Optimización
* **Lienzo con Actualización In-Place por Rectángulos Sucios (*Dirty-Rects*) (`gui/canvas.py`):**
  - Actualización directa sobre un búfer RGBA compartido y persistente (`_mask_overlay_buf`), restringiendo la modificación de píxeles exclusivamente al área delimitada por el dirty rect del trazo.
  - Eliminación de la reasignación continua de `QImage` y `QPixmap` en cada evento de ratón, garantizando un pintado fluido a 60–144 FPS estables en lienzos 4K y 8K.
* **Caché Multinivel de Mipmaps para Máscaras de Pincel (`core/mask_layers.py`):**
  - Pirámide perezosa de dos niveles: `brush_mask_preview` (≤1600 px) y `brush_mask_draft` (≤800 px) con contador de versiones (`brush_mask_version`) para invalidación instantánea.
  - Agilidad total al arrastrar controles deslizantes o modificar transformaciones espaciales sin recalcular la máscara de pincel completa.
* **Instantáneas Ligeras de Estado para Historial Deshacer/Rehacer (`core/mask_layers.py`, `gui/developer/developer_state.py`, `gui/widgets/mask_layers_widget.py`):**
  - Nuevo método `shallow_snapshot()` y lista `_MASK_LAYER_EXCLUDED_FIELDS` para evitar copias profundas (*deepcopy*) de arrays pesados (`brush_mask`, `custom_mask`, `image_data`, proxies y LUTs) al registrar estados en el historial.
  - Supresión de picos de consumo de memoria RAM y eliminación de micro-pausas al pulsar `Ctrl+Z` / `Ctrl+Y`.
* **Consolidación de Historial y Notificaciones de Acción (`gui/widgets/mask_layers_widget.py`, `gui/tab_developer.py`):**
  - Emisión diferida de consolidación (`_notify_action_committed`) al soltar deslizadores y conmutar parámetros de capa, evitando saturar la pila de deshacer con pasos intermedios.
* **Pipeline Asíncrono no Bloqueante con Cancelación Reactiva (`gui/developer/async_worker.py`, `gui/developer/pipeline.py`):**
  - Detección de solicitudes de cancelación en el hilo de renderizado para descartar frames intermedios cuando el usuario ajusta rápidamente controles sucesivos.

### Modificado
* **Restauración de la Sección de Curvas Tonales en el Panel Lateral (`gui/tab_developer.py`):**
  - Reactivada la visibilidad del acordeón de Curvas Tonales en la columna izquierda del Revelador para permitir ajustes globales inmediatos de curva S y contraste sin obligar a abrir el gestor de capas.
* **Métricas y Píldora de Versión del Motor:**
  - Actualizada la versión del motor nativo a `v0.15.1` en la barra de título, barra de estado, panel de ajustes y archivos de localización (`locales/es.json`, `locales/en.json`).

## [0.15.0] - 2026-11-15

### Añadido
* **Máscaras Vectoriales Analíticas y Manipuladores Interactivos en el Lienzo (`core/mask_layers.py`, `gui/canvas.py`, `gui/widgets/mask_layers_widget.py`, `astroloom_rs/src/developer.rs`):**
  - **Filtro Graduado Lineal Vectorial (`MASK_TYPE_GRADIENT_LINEAR`):** Generación de degradados analíticos continuos mediante kernels nativos compilados en Rust con Rayon (`compute_linear_gradient_rs`), ideales para neutralizar cúpulas de polución lumínica, viñeteo asimétrico y gradientes crepusculares sin aliasing. Admite perfiles de transición *Smoothstep (Hermite)*, *Lineal*, *Exponencial* y *Reflejado*.
  - **Filtro Graduado Radial / Elíptico Vectorial (`MASK_TYPE_GRADIENT_RADIAL`):** Degradados elípticos con centros, radio X, radio Y, ángulo de rotación libre y factor de suavizado (*feather*) independientes, calculados analíticamente en Rust Rayon (`compute_radial_gradient_rs`) para realce selectivo del centro galáctico, nebulosas o galaxias.
  - **Gizmos y Manipuladores Directos sobre el Lienzo (`gui/canvas.py`):** Controles visuales arrastrables directamente sobre la imagen a 60 FPS con cursores contextuales, permitiendo modificar posición, orientación, amplitud y transición de degradados en tiempo real.
  - **Restricción Espacial Automática (Edge-Snapping al Suelo/Cielo):** Posibilidad de recortar de forma analítica cualquier máscara lineal o radial a la región exclusiva de **Cielo** (`LIMIT_MASK_SKY`) o de **Suelo** (`LIMIT_MASK_GROUND`) mediante la máscara semántica de horizonte de IA.

* **Transformación Espacial 2D y Gestión Avanzada de Capas Ráster (`core/mask_layers.py`, `gui/canvas.py`, `gui/widgets/mask_layers_widget.py`, `core/psd_export.py`):**
  - **Herramienta de Mover e Interacción 2D en Pantalla:** Desplazamiento interactivo (`offset_x`, `offset_y`), escalado proporcional mediante rueda del ratón o numérico (`scale_x`, `scale_y`) y rotación angular libre (`angle`) para capas ráster importadas.
  - **Importación de Capas Ráster Externas:** Botón dedicado para cargar archivos externos (TIFF, FITS, PNG, JPG) directamente a la pila de capas del Revelador.
  - **Miniatura Dual Interactiva:** Doble miniatura independiente en cada capa (miniatura de imagen a la izquierda y miniatura de máscara a la derecha) para alternar el foco de edición entre píxeles ráster y máscaras espaciales/vectoriales.
  - **Exportación PSD Multicapa Completa:** Exportación nativa a PSD de 16 bits preservando transformaciones afines espaciales (traslación, escala, rotación), modos de fusión estándar (`norm`, `scrn`, `lum `, `sLit`, `over`, `mul `), opacidades y máscaras recortadas.

* **Gestor Avanzado de Presets de Revelado (`core/developer_presets.py`, `gui/dialog_presets.py`, `gui/developer/panels/panel_presets.py`):**
  - **Control de Intensidad Porcentual (0% a 150%):** Deslizador de modulación continua mediante interpolación lineal (*lerp*) que escala los parámetros del preset respetando estrictamente los límites físicos de los controles.
  - **Inferencia Automática de Dependencias:** Detección de requerimientos de *Máscara Cielo/Suelo* y de *Separación de Estrellas con StarNet++* con distintivos visuales en la galería de presets.
  - **Ámbitos de Aplicación Selectivos:** Posibilidad de aplicar presets sobre parámetros globales, solo color/WB, solo contraste/tonos o solo detalle/reducción de ruido.
  - **Interfaz Visual con Previsualización:** Nueva ventana modal ergonómica con tarjetas descriptivas y previsualización en vivo.

* **AI Denoise NAFNet Multiescala y Preservación Lineal (`core/ai_denoise.py`, `core/denoise.py`):**
  - **Reducción de Ruido Cromático Multiescala:** Procesamiento desacoplado en dos pasadas (resolución nativa 1.0x para luminancia/microestructura y 0.5x en espacio YCrCb para croma), eliminando manchas de color de baja frecuencia sin emborronar estrellas ni filamentos débiles.
  - **Estirado Analítico MTF Dinámico Invertible:** Pre-estirado automático de imágenes lineales para situar las sombras en el rango óptimo de NAFNet, revertido analíticamente tras la inferencia (`_apply_inv_mtf`) con fidelidad fotométrica estricta.
  - **Modulación por Máscara de Cielo y Microdetalles:** Fuerza modulada diferenciada entre cielo y suelo, con preservación de microestructuras de alta frecuencia ($>2.5\sigma$).
  - **Caché Global de Sesiones ONNX y Modelos `width64`:** Reutilización de sesiones en memoria y soporte para variantes NAFNet de 64 canales.

* **Nuevas Funciones Fotométricas y de Estirado (`core/stretch.py`):**
  - `calculate_sky_neutral_wb`: Balance de blancos automático enfocado en el fondo celeste, descartando estrellas brillantes y núcleo galáctico.
  - `calculate_sky_mtf_params`: Parámetros seguros de punto negro y medios tonos MTF con protección para sombras terrestres.
  - `calculate_smart_ground_lift`: Compensación tonal adaptativa en tierra basada en SNR y luminancia para evitar ruido excesivo.

* **Aceleración Nativa en Rust (`astroloom_rs` v0.15.0):**
  - Kernels Rayon compilados: `compute_linear_gradient_rs`, `compute_radial_gradient_rs`, `generate_luminance_range_mask_rs`, `generate_color_range_mask_rs` y `apply_layer_adjustments_fused`.

### Rendimiento y Optimización
* **Caché Incremental de Subcomposición O(1) (`core/mask_layers.py`):** Acceso en <0.05 ms a las capas compuestas inferiores durante la manipulación de deslizadores o gizmos, eliminando recalculos redundantes de capas subyacentes.
* **Pirámides de Mipmaps para Interacción a 60–144 FPS:** Generación de proxys interactivos (`proxy_preview` ≤1600 px y `proxy_draft` ≤1000 px) para un arrastre fluido sin bloqueo de CPU ni tirones en el lienzo.
* **Carga de Proyectos `.devloom` Optimizada (`gui/tab_developer.py`):** Supresión de renders intermedios redundantes y eliminación de capas fantasma al deserializar archivos de proyecto.
* **Supresión de Actualizaciones Pesadas durante Arrastre:** Inhibición del cálculo de histograma completo y renders pesados mientras se desplazan manipuladores vectoriales en pantalla.

## [0.14.3] - 2026-11-11

### Añadido
* **Compositor de Pila Multicapa Coronal en el Revelador (`gui/tab_eclipse.py`, `gui/dialog_coronal_stack.py`, `gui/tab_developer.py`):**
  - **Transferencia Directa de Filtros Eclipses $\to$ Revelador:** Nuevo flujo y botón `«Transferir Pila Coronal al Revelador»` en la pestaña de Eclipses, permitiendo enviar la composición completa de filtros astronómicos (NRGF, SWAP, Larson-Sekanina, Steerable G2, NAFE, WOW Bilateral y MGN Multiescala) como capas ráster independientes al Revelador de AstroLoom sin requerir exportaciones intermedias ni software externo.
  - **Diálogo Interactivo de Selección de Pila (`CoronalStackDialog`):** Ventana de configuración previa que permite seleccionar qué filtros computar, asignando automáticamente modos de fusión y opacidades iniciales óptimas en orden físico de apilado (NRGF en Trama al 15%, SWAP en Normal al 25%, Larson-Sekanina en Luz Suave al 20%, Steerable G2 en Luz Suave al 20%, NAFE en Luz Suave al 20%, WOW en Luminosidad al 25% y MGN en Luminosidad al 40%).
  - **Cálculo Asíncrono no Bloqueante (`EclipseCoronalStackWorker`):** Generación secuencial de todos los filtros seleccionados en un hilo `QThread` en segundo plano con barra de progreso y cancelación segura sin congelar la interfaz.

* **Motor de Capas Ráster Genéricas y Modos de Fusión (`core/mask_layers.py`, `gui/widgets/mask_layers_widget.py`, `gui/developer/pipeline.py`):**
  - **Nuevo Tipo de Capa Ráster (`MASK_TYPE_IMAGE_RASTER`):** Extensión del motor de capas del Revelador para alojar arrays de imagen ráster arbitrarios (`image_data` en Float32), permitiendo componer múltiples imágenes y filtros sobre el lienzo base.
  - **Arsenal Profesional de Modos de Fusión (Blend Modes):** Soporte no destructivo para `Normal`, `Trama (Screen)`, `Luminosidad (Luminosity)`, `Luz Suave (Soft Light)`, `Superponer (Overlay)` y `Multiplicar (Multiply)`.
  - **Integración de Máscaras y Ajustes por Capa:** Las capas ráster incorporan soporte completo de máscara espacial de pincel (`brush_mask`, pintar y borrar para dosificar el filtro coronal localmente o excluir el limbo lunar), control de opacidad (0–100%), deslizadores de ajuste tonal (exposición, contraste, sombras, luces, balance de blancos) y curva tonal interactiva spline LUT dedicada.
  - **Interfaz Ergonómica en el Gestor de Capas:** Identidad visual diferenciada con distintivo y bordes en tono ámbar/dorado (`#ff9800`) para capas ráster, selector desplegable de modo de fusión reactivo y generación automática de miniaturas fotorrealistas.

* **Aceleración en Rust Rayon SIMD de Modos de Fusión (`astroloom_rs/src/blend.rs`, `astroloom_rs/src/lib.rs`):**
  - Kernels nativos multihilo con Rayon (`apply_blend_mode_rs`) que computan en paralelo las ecuaciones de fusión de píxeles (Normal, Screen, Luminosity con ponderación CIE Rec.709 y corrección de saturación, Soft Light de Pegtop, Overlay y Multiply) con modulación por opacidad y máscara espacial.
  - Rendimiento superior a 60 FPS en composiciones multicapa 4K y 60 MP, con respaldo (*fallback*) transparente y robusto en NumPy/OpenCV en entornos sin módulo compilado.

* **Persistencia Completa de Capas Ráster en Proyectos `.devloom` (`core/project_io.py`):**
  - Empaquetado multihilo de datos de imagen ráster en formato PNG de 16 bits sin pérdida (`rasters/raster_{idx}.png`) dentro del archivo ZIP del proyecto, garantizando la preservación íntegra de la composición coronal al guardar (`Ctrl+S`) y reabrir proyectos.

### Corregido
* **Estabilidad y Resiliencia en Filtro SWAP Polar (`core/eclipse.py`):**
  - Pre-inicialización de búferes continuos de destino (`dst_polar` y `dst_cart`) con saneamiento de memoria `np.nan_to_num(..., copy=False)` en `cv2.warpPolar`, erradicando lecturas de basura de memoria, valores `NaN` y posibles cuelgues en versiones recientes de OpenCV (5.0+).

## [0.14.2] - 2026-11-11

### Añadido
* **Arsenal Completo de Filtros Coronales Científicos para Eclipses (`core/eclipse.py`, `gui/tab_eclipse.py`):**
  - **Filtro Steerable G2 de Segunda Derivada Orientable (`apply_steerable_g2`, `accumulate_steerable_g2_rs`):** Basado en Freeman & Adelson (1991) y validado sobre el eclipse de 2026. Calcula el tensor de estructura local suavizado para alinear analíticamente la respuesta direccional a lo largo del ángulo local de los arcos magnéticos y bucles cerrados cerca del limbo, logrando el mismo nivel de microcontraste que los filtros tangenciales pero con **más del 50% de reducción de grano aleatorio**.
  - **Gradiente Rotacional de Larson–Sekanina con Protección Cromática (`apply_larson_sekanina`, `compute_larson_sekanina_rs`):** Implementación de la formulación astrofísica (Larson & Sekanina 1984) con rotación continua por interpolación cúbica de Keys ($a = -0.5$) libre de artefactos periódicos. Incorpora detección y enmascaramiento automático de excesos de emisión cromosférica $H\alpha$ (`compute_red_excess_mask_rs`, ratio $R/G > 1.12 \times \text{mediana}$), erradicando las réplicas oscuras "fantasma" a $\pm\Delta\theta$ generadas por protuberancias solares intensas.
  - **Filtro SWAP / Misión PROBA2 de la ESA (`apply_swap_filter`, `polar_circular_median_filter_rs`):** Adaptación del algoritmo desarrollado para el telescopio espacial SWAP (Seaton et al. 2023). Realiza un filtrado de mediana circular polar en ventana angular de $\pm 15^\circ$, compresión radial suave $I / (F + t_0)^{c_0}$ ($c_0 = 0.75$) y normalización por raíz cuarta en $[0.5, 2.0]$. Genera una imagen autónoma de rango dinámico homogéneo que exhibe simultáneamente bucles magnéticos interiores y streamers gigantes exteriores sin necesidad de capas adicionales.
  - **Filtro WOW Bilateral Guiado Edge-Aware (`apply_wow_edge_aware`, `paired_b3_step_rs`, `b3_normalized_rs`):** Descomposición multiescala à-trous con spline B3 normalizado, ponderación de rango con pares simétricos y cálculo guiado de pesos, erradicando la inversión de signo en filamentos tenues y halos en el limbo lunar, acelerado **819×** en Rust.
  - **Filtro NAFE (Noise Adaptive Fuzzy Equalization) (`apply_nafe`, `nafe_neighbourhood`):** Ecualización difusa según la formulación de Miloslav Druckmüller (2013) con vecindario de 129 px compuesto por 12 gaussianas diádicas ($\sigma_m = 2^{m/2}$), aceleración mediante convoluciones FFT bidimensionales y compuerta adaptativa de ruido en el eje de intensidad ($12\times$ el ruido medido en corona externa).
  - **Normalización de Detalle por Anillos Concéntricos (`display_detail_rings`, `display_detail_rings_rs`):** Mapeo de microcontraste anillo por anillo en pasos de 2 px radiales en torno al centro solar (mediana y $1.4826 \cdot \text{MAD}$) con suavizado continuo 1D e interpolación sigmoidal $\tanh$. Previene la saturación en blanco o empaste en negro en el limbo solar brillante preservando texturas en toda la corona.
  - **Encadenamiento Angular de Anillos Parciales en NRGF (`partial_annuli='chain'`):** Evaluación de perfiles radiales restringida a sectores angulares mutuamente compartidos por anillos contiguos, eliminando saltos de densidad en tomas con Luna descentrada o recortada por el borde del sensor.
  - **Fusión HDR con Traspaso Gradual de Exposición (`gradual_handover=True`):** Modulación de los pesos de saturación proporcionalmente a la relación de tiempos $t_i / t_{i-1}$, mitigando la duplicación abrupta de varianza de ruido local y eliminando al 100% los falsos contornos o anillos anulares a lo largo de las isófotas de bracketing.
  - **Exportación Nativa a PSD Multicapa de 16 Bits (`export_coronal_layers_psd`):** Generación automática de proyectos PSD de 16 bits por canal listos para retoque fino en editores externos compatibles, estructurados en capas estandarizadas (`Fondo HDR Base`, `01 NRGF`, `02 WOW Edge-Aware`, `09 NAFE`, `11 Steerable G2`, `15 Larson-Sekanina`, `16 SWAP`) con sus correspondientes modos de fusión (`Normal`, `Overlay`).

* **Aceleración en Rust Rayon de Filtros Coronales (`astroloom_rs/src/eclipse.rs`, `astroloom_rs/src/lib.rs`):**
  - Kernels nativos de alta velocidad añadidos al módulo de extensión:
    - `display_detail_rings_rs`: Bins anulares y cálculo multihilo de estadísticas radiales.
    - `accumulate_steerable_g2_rs`: Acumulación analítica del tensor de estructura y segundas derivadas.
    - `compute_larson_sekanina_rs`: Convolución e interpolación cúbica de Keys ($a = -0.5$) en paralelo.
    - `polar_circular_median_filter_rs`: Muestreo polar y mediana circular móvil optimizada.
    - `compute_red_excess_mask_rs`: Detección en paralelo de excesos cromáticos de protuberancias solares.
    - `paired_b3_step_rs` y `b3_normalized_rs`: Pasos convolucionales à-trous multiescala en memoria continua.

* **Evolución Ergonómica de la Pestaña de Eclipses (`gui/tab_eclipse.py`):**
  - Desplegable de algoritmos reactivo que conmuta dinámicamente los controles pertinentes: deslizador de intensidad para Steerable G2, ángulo $\Delta\theta$ y protección de protuberancias para Larson-Sekanina, ventana angular y $c_0$ para SWAP, $\sigma$ y modo Overlay para NAFE, número de escalas para WOW, y opciones avanzadas para NRGF.
  - Casillas de verificación para activar/desactivar el Traspaso Gradual HDR y la Normalización de Detalle por Anillos.
  - Botón y flujo de exportación directa a PSD Multicapa con diálogo interactivo y ejecución asíncrona mediante `EclipseWorker`.

### Optimizado
* **Invarianza de Escala en MGN (`combine_mgn_scales_rs`):**
  - Piso de ruido y corte de varianza adaptados proporcionalmente al rango dinámico del dato flotante (`data_scale`), solventando variaciones espurias de microcontraste ante diferentes normalizaciones de entrada.
* **Consumo de Memoria en Filtrado de Corona:**
  - Acumulación in-place y reutilización de búferes contiguos en Rust, manteniendo el procesamiento de fotogramas de 24–60 MP por debajo del umbral de memoria física.

### Pruebas
* **Suite de Validación Científica Automatizada (`tests/test_eclipse_coronal_phase1.py`, `tests/test_eclipse_coronal_phase2.py`, `tests/test_eclipse_coronal_phase3.py`):**
  - 15 nuevas pruebas automatizadas que verifican la paridad matemática de los filtros, la ausencia de artefactos y la integridad de los archivos PSD generados. Cobertura global de la suite ampliada a **122 pruebas pasando al 100%**.

## [0.14.1] - 2026-11-10

### Añadido
* **Puente de Renderizado Directo a Qt sin Copias Intermedias (`gui/canvas.py`, `src/renderer.rs`):**
  - Motor de renderizado nativo en Rust (`render_canvas_frame_rs`) que transforma datos `f32`, `u8` y `u16` directamente a un búfer contiguo plano de memoria BGRA8888, compatible de forma nativa con `QImage(..., QImage.Format_RGB32)`.
  - Detección y pintado vectorial multihilo con Rayon de alertas de recorte (*Clipping Alerts*: sombras empastadas en azul `#0070ff` y altas luces quemadas en rojo `#ff1744`), eliminando la creación de capas `QPixmap` separadas.
  - Soporte nativo para Split-View con cortina comparadora Antes/Después (`Y`) vertical u horizontal en el visor del revelador y zoom directo sub-ventana 1:1 (`zoom_rect`).
  - Reutilización de búferes continuos preasignados (`bytearray`) sin recolección de basura (*GC*), alcanzando **más de 160 FPS** y una latencia de renderizado de **~6 ms en 4K** (3840×2160).
  - Integración fluida en `MaskCanvas` (`gui/canvas.py`) y sincronización inmediata en `gui/tab_developer.py`.

* **Poda Integral de Dependencias Externas y Módulos Nativos en Rust:**
  - **Motor Nativo de Exportación PSD en Rust (`src/psd_writer.rs`, `core/psd_export.py`):** Escritor nativo multicapa PSD/PSB de 16 y 8 bits en Rust con compresión RLE PackBits paralela por canal y máscaras de capa nativas vinculadas. Exportación PSD entre **$8\times$ y $15\times$ más rápida** y sin dependencias externas.
  - **Eliminación Total de `astropy` (`src/fits_io.rs`, `core/fits_io.py`):** Lector y decodificador FITS nativo en Rust con lectura SIMD/Rayon de bloques estándar de 2880 bytes e inversión de endianness Little-Endian ultra-rápida (**<15 ms en 60 MP**). Módulo puente en Python `core/fits_io.py` con fallback autónomo en Python puro + NumPy.
  - **Eliminación Total de `psutil` (`src/system_info.rs`, `core/system_info.py`):** Monitorización directa de memoria RAM física del sistema operativo vía `GlobalMemoryStatusEx` en Windows y `/proc/meminfo` en Linux.

* **Tiling ONNX de Redes Neuronales y Filtro Guiado O(1) (`src/ai_preprocessing.rs`):**
  - **Tiling Multihilo para StarNet++ v2 (`prepare_starnet_tiles_rs` y `assemble_starnet_tiles_rs`):** Partición multihilo sin GIL en baldosas con margen reflectivo perimetral `BORDER_REFLECT`, estirado analítico MTF simétrico por canal con cálculo rápido de mediana/MAD por Quickselect, y recomposición paralela por solapamiento con ventana de Hann o recorte central (*Center-Crop*).
  - **Preprocesado de NAFNet Denoise (`core/ai_denoise.py`):** Ventana 2D de Hann analítica (`compute_hann_2d_window_rs`), cálculo de cuadrícula de coordenadas (`get_tile_coords_rs`) y acumulación/normalización in-place sin copias intermedias en Python.
  - **Filtro Guiado Rápido O(1) (`fast_guided_filter_rs`):** Filtrado guiado en tiempo constante por píxel mediante imágenes integrales de área sumada (SAT) con `BORDER_REFLECT_101` para refinamiento milimétrico de máscaras de horizonte y follaje fino en ~21 ms para 1.44 MP.

* **Serialización y Deserialización Paralela de Proyectos `.devloom` (`src/project_codec.rs`, `core/project_io.py`):**
  - Empaquetado y desempaquetado de sesiones de revelador completas en formato comprimido ZIP mediante compresión multihilo Rayon y códec PNG de 16 bits nativo en Rust, acelerando drásticamente el guardado y la carga de proyectos pesados con capas y máscaras.

* **Ingesta Concurrente de Lotes Masivos RAW/TIFF (`src/streaming_io.rs`, `core/stacking.py`, `gui/tab_stacker.py`, `gui/tab_startrails.py`):**
  - Inspección concurrente y asíncrona de cabeceras binarias (TIFF, Nikon NEF, Canon CR2, Sony ARW, Adobe DNG, Olympus ORF, Pentax PEF, FITS, PNG, JPEG) liberando el GIL (`scan_raw_batch_metadata_rs`).
  - Extracción en microsegundos de dimensiones del sensor, orientación, nivel de negro, balance de blancos, estimación de temperatura de color (K), fabricante, modelo, ISO y tiempo de exposición.
  - Validación automática de tomas corruptas o ilegibles con reporte granular de errores en log sin abortar la sesión.

* **Ampliación de Suite de Pruebas y Benchmarks:**
  - Ampliación integral de `benchmark_rs_vs_py.py` abarcando los 18 subsistemas de cómputo, renderizado y E/S.
  - Nuevas suites de pruebas unitarias y de integración (`test_fase11_cleanup.py`, `test_fase12_renderer.py`, `test_fase13_ai_preprocessing.py`, `test_fase14_project_io.py`, `test_fase16_ai_tiling.py`, `test_fase17_streaming_io.py`), alcanzando 107/107 pruebas pasando satisfactoriamente.

### Optimizado
* **Tamaño del Instalador y Binario PyInstaller (`Astroloom.spec`):**
  - Exclusión explícita de `numba`, `llvmlite`, `astropy`, `matplotlib`, `tkinter`, `pytest` y módulos no utilizados de PySide6 (QtNetwork, QtQml, QtQuick, Qt3D, QtMultimedia, QtWebEngine, etc.), reduciendo drásticamente el peso de empaquetado.
* **Consumo de Memoria en Inferencia de Redes Neuronales:**
  - Reducción del 50% en los picos de memoria RAM auxiliar durante el particionado y recomposición de imágenes de 24–60 MP para StarNet++ y NAFNet.

## [0.14.0] - 2026-11-09

### Añadido
* **Motor Nativo de Cómputo Astrofotográfico en Rust (`astroloom_rs`):**
  - Implementación de la arquitectura híbrida de alto rendimiento: Interfaz Gráfica en Python (`PySide6`) acoplada a un núcleo de cálculo de bajo nivel en Rust compilado como módulo de extensión nativo (`cdylib` vía `PyO3 0.23`, `rust-numpy 0.23`, `rayon 1.10` y `nalgebra 0.33`).
  - **Vectorización SIMD y Paralelismo Multihilo:** Todos los kernels numéricos intensivos liberan de forma estricta el GIL (`py.allow_threads`) y ejecutan en paralelo con Rayon sobre todos los núcleos lógicos de la CPU con optimizaciones `AVX2`/`FMA` y `lto = "fat"`.
  - **Arquitectura Zero-Copy y Asignación en Pila L1:** Sustitución de millones de asignaciones dinámicas en el heap (`malloc`/`free`) por buffers estáticos en la pila (`[f32; N]`) y selección lineal $O(N)$ con Quickselect (`slice.select_nth_unstable_by`) para medianas y dispersión $MAD$, erradicando cuellos de botella de recolección de basura (*GC*).
  - **Mecanismo Drop-in Fallback Universal:** Todos los subsistemas de `core/` incorporan autodetección dinámica de `astroloom_rs` con respaldo transparente y continuo hacia Python/NumPy/Numba en caso de ejecutarse en entornos sin el binario compilado.
  - **Paridad Matemática y Validación Numérica:** Verificación cruzada exhaustiva contra las implementaciones de referencia de Python en 18 módulos y suites de tests (diferencia máxima $< 10^{-5}$, idéntica a precisión de coma flotante de 32 bits).

* **Migración Integral de Módulos Críticos a `astroloom_rs`:**
  - **Motor de Apilado Estadístico y Registro Elástico TPS (`core/stacking.py`, `src/stacking.rs`):**
    - Kernels paralelos `kappa_sigma_kernel`, `percentile_kernel` y `median_kernel` en caché L1: $2.77\times$ más rápidos que Numba LLVM JIT.
    - Solver matricial analítico de placa delgada (*Thin-Plate Splines* - TPS) y evaluación paralela de mallas de remapado elástico (`compute_tps_grid_rs` y `compute_tps_remap_grid_rs`), eliminando dependencias de `scipy.interpolate`.
  - **Calibración Pura CFA Pre-Debayer In-Place (`core/stacking.py`, `src/streaming_io.rs`):**
    - Calibración de Darks, Flats, Bias y pedestal térmico directamente sobre la matriz `uint16` de fotodiodos de LibRaw (`calibrate_raw_cfa_inplace_rs`) sin crear copias intermedias en float32: **0 bytes** de asignación adicional en RAM y una aceleración de **$4\times$**.
  - **Extracción de Gradientes y Neutralización de Fondo RBF (`core/background_extraction.py`, `src/background.rs`):**
    - Interpolador multiescala 2D multicuádrico inverso (`fit_and_eval_rbf_proxy`) en Rust sustituyendo a `scipy.interpolate.RBFInterpolator`.
    - Neutralizador fotométrico fusionado (`apply_bg_model_fused`): Sustracción/división, modulación de suelo y clamping en una sola pasada de memoria por filas (`par_chunks_mut`). **$15.27\times$ más rápido** y reducción de **$-1.375\text{ MB}$ de RAM** (de 1.650 MB a 274 MB en 24 MP).
  - **Compositor de Capas y Pipeline del Revelador (`core/mask_layers.py`, `core/stretch.py`, `src/developer.rs`):**
    - Kernel fusionado en paralelo (`apply_layer_adjustments_fused`): Evalúa transformaciones tonales HSV, balance RGB, EV, sombras, altas luces, curvas LUT y mezcla de capas en una sola pasada por píxel ($1.76\times$ a $3.2\times$ más rápido, $<3\text{ ms}$ en viewport 1080p).
    - Fusión Trama (*Screen Blend*) de capa de estrellas: **$9.84\times$ más rápida** que NumPy.
    - Estirado adaptativo automático de cielo Starless (`auto_stretch_adaptive_starless_rs`) con estimación Quickselect de mediana/MAD y MTF por canal: **$5.39\times$ más rápido**.
  - **Estirado Hiperbólico Generalizado (GHS) y Filtros Ópticos (`core/ghs.py`, `core/orton.py`, `core/star_diffusion.py`, `src/developer.rs`):**
    - Precomputación analítica vectorizada de LUT 1D de 16 bits (65.536 puntos) en microsegundos (`compute_ghs_lut_rs`) con continuidad $C^1$ en puntos de inflexión LP y HP.
    - Aplicación multihilo de GHS en 2D y 3D (`apply_ghs_stretch_rs`) con preservación fotométrica de luminancia Rec. 709 sin reservas en heap.
    - Resplandor difuso Orton y Star Mist (`compute_orton_glow_source_rs` y `blend_orton_and_diffusion_rs`): Compuerta suave Hermite (*smoothstep*), supresión de picos estelares y mezcla tonal con protección de máscara de horizonte en una pasada.
  - **Deconvolución Óptica Regularizada Richardson-Lucy (`core/deconvolution.py`, `src/deconv.rs`):**
    - Modelado analítico de PSF 2D Moffat astrofísica con parámetro $\beta$ y elipticidad (`generate_moffat_psf_rs`) y PSF Gaussiana elíptica rotada (`generate_gaussian_psf_rs`).
    - Bucle iterativo de Richardson-Lucy en Rust (`richardson_lucy_deconv_rs`) con convolución espacial reflectiva de alto rendimiento (`convolve2d_reflect`), ping-pong buffers estáticos, amortiguación Bayesiana de ruido basada en MAD y supresión de halos perimetrales (*deringing*).
    - Fusión cromática reconstruida en una sola pasada con alcance selectivo ('all', 'stars_only', 'background_only').
  - **Detección y Fusión Fotométrica de Meteoros (`core/meteors.py`, `src/meteors.rs`):**
    - Diferencia positiva $\max(0, \text{curr} - \text{bg})$ y estimación estadística simultánea (media, desviación estándar, mediana y MAD con Quickselect) en un único barrido de memoria.
    - Generación continua subpíxel de máscara de cápsula vectorial ajustada a la trayectoria con desvanecimiento suave Hermite.
    - Fusión en modo *Aclarar (Lighten)* directamente sobre la caja delimitadora (*bounding box*) o con inserción homográfica sin alojar matrices intermedias de 288 MB por meteoro.
  - **Filtros Coronales de Eclipses HDR (`core/eclipse.py`, `src/eclipse.rs`):**
    - Filtro NRGF continuo (`compute_nrgf_profiles_and_detail_rs`, `apply_nrgf_continuous_rs`): Tablas radiales continuas $\mu(r), \sigma(r)$, estimación de ruido de fondo, compuerta radial suave Hermite y recomposición radiométrica RGB sin matrices 2D de radio ni ordenaciones globales (**$9.41\times$ más rápido**, pasando de 2.0 s a 0.21 s en 24 MP).
    - Normalización multiescala de Morgan & Druckmüller (MGN) en 6 escalas espaciales (`combine_mgn_scales_rs`, `finalize_mgn_lum_rs`) con bucles SIMD acumulando *in-place* (**$2.53\times$ más rápido**, eliminando 1.5 GB de matrices intermedias).
    - Detección paralela de protuberancias H-alfa ($R/G > 1.15$), supresión adaptativa de croma según SNR y máscara lunar sin mallas densas.
  - **Alineación por Asterismos y Cosido Panorámico (`core/panorama.py`, `src/panorama.rs`, `src/astrometry.rs`):**
    - Extracción de asterismos de 4 estrellas (quads) normalizados proyectivamente en microsegundos sin GIL (**$49.6\times$ más rápido**, de 85.3 ms a 1.72 ms por panel).
    - Árbol k-d 4D nativo en Rust con consulta de bolas euclídeas, acumulador de votos y correspondencias mutuas en $<2\text{ ms}$, sustituyendo a `scipy.spatial.cKDTree`.
    - Algoritmo $O(H \times W)$ de programación dinámica para recorte de rectángulo máximo inscrito sin bordes negros en $<2\text{ ms}$ para panorámicas gigapíxel de más de 100 MP.
    - Emparejamiento RANSAC de triángulos estelares en Rust devolviendo la homografía directa $H$ en microsegundos.
  - **Calibración Fotométrica Gaia (PCC) y Filtros Dual-Band (`core/pcc.py`, `core/dualband.py`, `src/photometry.rs`):**
    - Regresor robusto Theil-Sen $O(N^2)$ anclado al estándar solar espectral G2V en microsegundos y aplicación paralela de factores de ganancia cromática.
    - Pipeline Dual-Band fusionado (HOO, SHO Hubble Sintético, Foraxx dinámico y Cannistra) con compensación de diafonía de sensor OSC, boost de [OIII] y atenuación de halos magenta (`unpurple`).
    - Detección y difusión cromática perimetral para reparación de centros estelares saturados o quemados a blanco (`unclip_stars`).
  - **Filtros Espaciales, Supresión de Banding CMOS y Anti-Halo (`core/banding.py`, `core/masking.py`, `src/spatial_filters.rs`):**
    - Supresión de banding CMOS horizontal y vertical en tiempo lineal $O(W)$ in-place con modelado estadístico de fondo y filtrado gaussiano 1D.
    - Fusión cielo/suelo con campo de distancias con signo (SDF), rampa cosenoidal y protección anti-ghosting de árboles en horizonte.
    - Clamping adaptativo de halos de horizonte circunscrito al bounding box perimétrico.
  - **Trazas de Estrellas (Startrails) y Adaptación Cromática ICC (`core/startrails.py`, `core/icc_manager.py`, `core/display_transfer.py`, `src/streaming_io.rs`):**
    - Acumulación en streaming SIMD de trazas (Lighten y efecto cometa con curvas lineal/coseno/exponencial).
    - Recuperación cromática estelar en el plano cartesiano $(u = S\cos H, v = S\sin H)$ en tiempo real (~0.4s).
    - Conversión matricial Bradford CIE D65/D50 y curvas TRC gamma en una sola pasada para sRGB, AdobeRGB 1998 y ProPhoto RGB en datos de 16 y 32 bits sin duplicar memoria.
  - **Diagnóstico Óptico 3x3 y Cribado de Sesión (`core/frame_culling.py`, `src/astrometry.rs`):**
    - Evaluación paralela multihilo de FWHM subpíxel, excentricidad (momentos centrales $\mu_{20}, \mu_{02}, \mu_{11}$) y censo estelar en cuadrícula 3x3 para clasificación de curvatura de campo vs sensor tilt.

### Corregido
* **Sincronización y Persistencia de Diagnóstico de Polvo de Sensor (`gui/tab_developer.py`):**
  - Corrección de sincronización bidireccional entre `DeveloperState` y `panel_dust` para parámetros de visualización paso alto (`dust_visualize`, `dust_visualize_threshold`), modo de curación y sensibilidad.
  - Invalidación estricta de cachés de pipeline al añadir, mover o eliminar manchas de polvo, previniendo artefactos visuales residuales.
  - Optimización de `has_state_changed` para ignorar flags efímeros de visualización diagnóstica en el historial de Deshacer/Rehacer.

### Mejorado
* **Desacoplo de Dependencias Pesadas (`scipy` / `numba`):**
  - Los subsistemas clave de apilado, RBF y panorámicas ya no dependen obligatoriamente de `scipy.interpolate` ni `scipy.spatial`.
* **Suite de Pruebas de Integración y Paridad:**
  - Creación de `tests/test_rust_integration.py` con 18 tests exhaustivos de disponibilidad, enlace y paridad matemática sobre los 10 subsistemas migrados.

## [0.13.1] - 2026-11-09

### Añadido
* **Detección, Curación y Diagnóstico de Manchas de Polvo de Sensor (`core/dust.py` y `gui/developer/panels/panel_dust.py`):**
  - Implementación del pipeline clásico no destructivo de detección morfológica de manchas y anillos oscuros de polvo en cielo y fondo plano (`detect_dust_spots`) mediante diferencia gaussiana normalizada por textura local y filtros de circularidad, relación de aspecto y factor de llenado.
  - Algoritmo de selección inteligente de parche donante (`pick_donor_source`) que explora 48 posiciones a lo largo de 3 anillos concéntricos (2.4r, 3.2r, 4.2r), evaluando similitud de textura, varianza interna homogénea y prevención estricta de colisiones con manchas vecinas o bordes de encuadre.
  - Motor de curación continua (`heal_single_spot` / `apply_dust_healing`) con tres modalidades:
    - *Curar (Tonal Seamless):* Fusión de textura y gradiente mediante aproximación de Poisson / convolución normalizada sobre retícula con bordes suaves (*smoothstep feathering*).
    - *Inpainting Puro:* Reconstrucción fluida de fondo sin requerir parche donante vía Telea.
    - *Clonar (Directo):* Transferencia directa de píxeles desde la zona de referencia con remapado bilineal subpíxel (`cv2.remap`).
  - Modo de inspección de alto contraste («Visualizar Manchas» / *Visualize Spots*, atajo de teclado **`A`**): filtro paso alto que resalta en blanco brillante sobre negro hasta las motas más tenues y difusas del sensor, con control de umbral dinámico en tiempo real.
  - Herramientas interactivas en el lienzo (`MaskCanvas` en `gui/canvas.py`): colocación manual de manchas con clic izquierdo, arrastre libre para reubicar, eliminación con clic derecho y retículas circulares con cruz central proporcionales al zoom.
  - Integración nativa en el pipeline lineal temprano (`gui/developer/pipeline.py`), en el estado del revelador (`DeveloperState`) y en el historial completo de Deshacer (`Ctrl+Z`) y Rehacer (`Ctrl+Y`).
* **Refinamiento de Bordes por Filtro Cruzado Guiado (`core/masking.py:refine_mask_guided_cross` / `guided_cross`):**
  - Nuevo algoritmo de filtrado guiado cruzado O(1) con `cv2.boxFilter` guiado por la luminancia logarítmica de la escena (`log1p(255 * L) / log(256)`).
  - Imanta con precisión fotométrica los contornos y transiciones de cualquier máscara a las ramas, crestas montañosas, estructuras o siluetas reales del paisaje.
  - Integración en el Gestor de Capas (`core/mask_layers.py` y `gui/widgets/mask_layers_widget.py`) con casilla *"Refinar Bordes (Guided Cross)"*, control de intensidad (0% a 100%) y radio adaptativo (`0.04 * long_edge`).
* **Protección de Driver Gráfico contra Cuelgues (Crash Sentinel en `core/gpu_backend.py`):**
  - Patrón centinela de inicialización mediante archivo marcador persistente (`gpu-init.marker` en AppData/directorio de configuración).
  - Si un fallo o cuelgue irrecuperable a nivel de driver gráfico de bajo nivel (CUDA / OpenCL) cierra abruptamente el proceso, el centinela permanece activo y el siguiente arranque de AstroLoom conmuta automáticamente a modo seguro CPU, evitando bucles de fallos irrecuperables.
  - Métodos de diagnóstico e inspección: `is_crash_sentinel_active()` y `clear_gpu_crash_sentinel()`.
* **Cálculo Fusionado de Histograma en Vivo de 1 Pasada (`core/histogram.py`):**
  - Nuevo motor de histograma de alta velocidad que evalúa simultáneamente los canales R, G, B y Luma Rec.709 (`(54*r + 183*g + 19*b) >> 8`) en una sola pasada de memoria sin asignaciones intermedias.
  - Aceleración Numba JIT `@njit(fastmath=True, nogil=True)` con soporte nativo para `float32`, `uint8`, `uint16` y monocromo, respaldado por un fallback vectorizado eficiente en OpenCV/NumPy.
  - Detección ultrarrápida y unificada de advertencias de recorte (*clipping*) en sombras puras (0) y altas luces quemadas (255).
  - Rediseño de `gui/widgets/live_histogram.py`: eliminación de las 4 pasadas independientes con `np.histogram`, logrando actualizaciones a más de 60 FPS durante la edición.

### Corregido
* **Garantía Estricta de Monotonicidad en Curvas Tonales:**
  - Incorporación de `np.maximum.accumulate` en `core/stretch.py:apply_curve_lut`, `core/mask_layers.py:compute_curve_lut_from_points` y `gui/widgets/curve_widget.py`.
  - Erradicación de inversiones de pendiente, artefactos de solarización o gradientes negativos accidentales en curvas RGB y capas de ajuste.
* **Estabilidad y Jerarquía de Widgets en Secciones Colapsables (`CollapsibleSection`):**
  - Corrección en `gui/widgets/collapsible_section.py:setContentLayout` para detectar layouts con contenedor existente y delegar a `set_content_widget`, evitando excepciones o reparenting erróneo en PySide6.

## [0.13.0] - 2026-11-02

### Añadido
* **Extracción y Neutralización de Gradientes de Fondo por Muestreo Interactivo (RBF 2D / DBE):**
  - Implementación en `core/background_extraction.py` del motor de interpolación multiescala 2D con `scipy.interpolate.RBFInterpolator` (base multicuádrica inversa `inverse_multiquadric` con regularización de curvatura `epsilon=1.0`).
  - Detección y generación automática de malla de puntos de ancla en el cielo (`generate_sky_sample_points`) con exclusión morfológica estricta del terreno terrestre (`sky_mask` con erosión perimétrica de seguridad de 5 px).
  - Inmunidad estelar completa en el muestreo de fondo mediante estimación de baja intensidad por percentil 15 (`np.percentile(patch, 15)`) dentro de cada ventana local (`box_size`).
  - Modelado analítico de superficies polinómicas bidimensionales de Grado 1 (lineal / plano inclinado) y Grado 2 (cuadrático / viñeteo parabólico suave) en `extract_background_polynomial`.
  - Soporte de dos modos matemáticos de corrección:
    - **Sustracción:** Para resplandores aditivos de luz (contaminación lumínica dispersa, lunas o crepúsculo).
    - **División:** Para gradientes ópticos multiplicativos (viñeteo o sombras de sensor).
  - Inmunidad absoluta de la silueta terrestre: preservación al 100% de los píxeles de suelo sin alteraciones, saltos tonales ni halos perimétricos en el horizonte.
  - Integración nativa profunda en el historial de **Deshacer (`Ctrl+Z`) y Rehacer (`Ctrl+Y`)** en `gui/tab_developer.py` (`type: "bg_extract"`).
* **Herramientas de Muestreo de Fondo en el Lienzo (`MaskCanvas` en `gui/canvas.py`):**
  - Modo interactivo de edición de puntos (`bg_sample_mode`):
    - *Clic izquierdo:* Añadir un nuevo punto o hacer clic y arrastrar para reposicionar un punto existente.
    - *Clic derecho:* Eliminar el punto seleccionado bajo el cursor.
  - Representación visual intuitiva de las cajas de muestra con bordes luminosos y centro con retícula, adaptándose al nivel de zoom (coordenadas normalizadas [0.0, 1.0] inmunes al encuadre o zoom 1:1).
  - Indicador dinámico en tiempo real del recuento de puntos de muestreo en el panel del revelador.
* **Recuadro de Color Interactivo (Swatch) y Pipeta de Tinte para Contaminación Lumínica:**
  - Incorporación en `gui/developer/panels/panel_light_pollution.py` de un recuadro visual de color (`btn_lp_swatch` / `lbl_tint_swatch`) de 22×22 px junto al selector de tinte, reflejando en tiempo real el color espectral activo (ámbar de sodio, LED cálido, LED frío, blanco neutro o personalizado).
  - Interacción directa con el selector de color del sistema: un clic sobre el recuadro abre `QColorDialog` para seleccionar o ajustar cualquier color RGB manualmente.
  - Insignia y cursor contextualizados en el lienzo (`_draw_eyedropper_badge` en `gui/canvas.py`): la pipeta muestra mensajes dinámicos según el objetivo de la muestra (*"Clic: balancear WB"*, *"Clic: punto simetría SP"*, *"Clic: centro cúpula LP"*, *"Clic: muestrear tinte LP"*, *"Clic: seleccionar color"*).
* **Modernización del Sistema de Temas y Chevrons Vectoriales SVG:**
  - Creación de iconos vectoriales SVG para flechas de colapso y despliegue (`chevron_up.svg`, `chevron_down.svg`, `chevron_up_hover.svg`, `chevron_down_hover.svg`, `chevron_up_disabled.svg`, `chevron_down_disabled.svg`) en `gui/assets/`.
  - Integración en `gui/theme.py` y `gui/main_window.py` para erradicar el renderizado inconsistente de caracteres Unicode en diferentes versiones de Windows.
  - Refinamiento de estilos de barras de desplazamiento (scrollbars), bordes sutiles y ergonomía de paneles laterales.

### Corregido
* **Mapeo de Presets Cromáticos de Contaminación Lumínica en el Pipeline:**
  - Corrección en `gui/developer/pipeline.py` de la lista de identificadores de presets (`["sodium", "warm_led", "cold_led", "neutral", "custom"]`), resolviendo un desajuste crítico que provocaba que todos los presets excepto sodio cayeran al fallback predeterminado de vapor de sodio.
* **Sincronización Bidireccional de la Pipeta de Tinte con el Panel Modular:**
  - Corrección en `gui/tab_developer.py:_on_eyedropper_color_sampled`: la captura de tinte ahora invoca `self.panel_lp.set_custom_tint()`, actualizando correctamente el estado paramétrico, el combo selector y el recuadro de color visual.
  - Muestreo espectral directo desde el búfer lineal previo a la cúpula (`_cache_ms_pre_lp_img`), asegurando que la muestra capture el balance de blancos real de la toma sin verse falseada por el estirado no lineal posterior.
  - Erradicación del efecto en el que la reducción de contaminación lumínica viraba permanentemente hacia el azul al muestrear colores no amarillos.

### Mejorado
* **Reorganización Estructural del Flujo de Trabajo en el Revelador:**
  - Reordenación pedagógica de las secciones del acordeón en `gui/tab_developer.py` y paneles modulares:
    1. *Paisaje y Máscara de Suelo (Horizonte IA)*
    2. *Balance de Blancos y Calibración*
    3. *Gradientes y Contaminación Lumínica*
    4. *Estirado Tonal y Contraste*
    5. *Desacoplo Estelar y Fondo*
    [Avanzado] *Deconvolución Óptica y Enfoque (R-L)*
    *Máscaras y Capas de Ajuste Local*
* **Localización Completa (ES / EN):**
  - Incorporación de todas las cadenas de interfaz y mensajes de registro para el nuevo motor RBF, cajas de muestreo, modelos polinómicos y herramientas interactivas de gradientes.

## [0.12.2] - 2026-11-01

### Corregido
* **Estabilidad Dimensional de Máscaras y Resolución de `IndexError` en el Revelador:**
  - Corrección en `core/masking.py:shift_mask_edge` para preservar la profundidad de canales (`mask.shape[2]`), impidiendo que el desplazamiento perimétrico de máscara reduzca matrices RGB tridimensionales a un único canal `(H, W, 1)`.
  - Normalización dimensional en `gui/developer/pipeline.py:apply_developer_pipeline` para expandir de forma robusta máscaras 2D o monocanal a 3 canales cuando la imagen de trabajo es RGB.
  - Blindaje con vista 2D de máscara (`stretched[mask_2d > 0.5]`) en el cálculo de mediana de cielo para el contraste selectivo de fondo starless (`contrast_starless`), neutralizando fallos de dimensionalidad durante scrubbing interactivo y refresco en zoom 1:1.
  - Normalización 2D segura en `gui/tab_developer.py:_compose_active_base` al generar `mask_3d` en exportación y previsualización con zoom 100%.
  - Protección dimensional de entrada análoga en `core/banding.py:suppress_cmos_banding`, `core/starnet_bridge.py:run_starnet` y `core/starnet_onnx.py:run_starnet_onnx`.

## [0.12.1] - 2026-11-01

### Añadido
* **Calibración Fotométrica del Color (PCC Real contra Catálogo Gaia DR3 / Locus Estelar G2V):**
  - Implementación en `core/pcc.py` de fotometría de apertura circular con sustracción de anillo de fondo sobre estrellas no saturadas (`detect_stars_photometry`).
  - Ajuste de regresión robusta Theil-Sen (`fit_theil_sen_pcc`) sobre las razones $\log(R/G)$ y $\log(B/G)$ referenciadas a los índices de color del catálogo Gaia $(BP - RP)$.
  - Anclaje fotométrico riguroso al estándar solar espectral G2V ($(BP - RP) = 0.82$) con estimación robusta de locus estelar en modo offline cuando no hay metadatos astrométricos de campo.
  - Aplicación no destructiva de ganancias fotométricas (`apply_pcc_gains`) que calibra el color físico exacto de las estrellas preservando la neutralidad del fondo cósmico.
  - Integración en el panel de balance de blancos (`gui/developer/panels/panel_color_wb.py`) con botón de acción `Calibración PCC (Gaia)`, estado dinámico en vivo y botón de restablecimiento.
* **Procesado Especializado de Filtros Dual-Band OSC y Paletas de Banda Estrecha:**
  - Implementación en `core/dualband.py:extract_ha_oiii` y `apply_dualband_palette` de extracción matemática de $H\alpha$ y $[OIII]$ desde sensores de color OSC con compensación de diafonía cromática (*crosstalk*).
  - Incorporación de 4 paletas astronómicas clásicas y modernas para astrofotografía de emisión:
    - **HOO Bicolor:** Mapeo natural ($R = H\alpha$, $G/B = [OIII]$).
    - **SHO Hubble Sintético:** Generación de canal $SII$ sintético ponderado desde $H\alpha$ y composición tricromática con gradiente de contraste.
    - **Foraxx Dinámico:** Modulación no lineal del canal verde basada en solapamiento de intensidades relativas de $H\alpha$ y $[OIII]$.
    - **Cannistra Bicolor:** Fusión adaptativa en el canal verde preservando la visibilidad de filamentos débiles de $[OIII]$.
  - Control de ganancia `Boost [OIII]` paramétrico (0.10x a 3.00x) y sección colapsable dedicada en el Revelador (`Paletas Dual-Band y Corrección Estelar`).
* **Herramientas de Corrección y Reparación Estelar Avanzada:**
  - **Recuperación de Núcleos Saturados (Unclip Stars):** Función `unclip_stars` en `core/dualband.py` que calcula las proporciones cromáticas reales en la periferia no saturada del disco estelar y las proyecta hacia el centro sobreexpuesto, erradicando núcleos estelares lavados o quemados a blanco plano.
  - **Supresión de Aberración Cromática y Halos Magenta (Unpurple):** Algoritmo selectivo en `core/dualband.py:unpurple` que reduce halos púrpuras y violetas en bordes de estrellas brillantes sin comprometer la nebulosidad legítima de hidrógeno alfa ($H\alpha$).
* **Supresión de Ruido Banding CMOS de Sensor (Banding Reduction):**
  - Nuevo módulo algorítmico en `core/banding.py:suppress_cmos_banding` para erradicar patrones de líneas y bandas estructuradas originadas por conversores ADC y raíles de potencia en sensores CMOS a sensibilidades ISO elevadas.
  - Protección de estrellas y nebulosas mediante máscara adaptativa basada en la mediana y desviación absoluta respecto a la mediana (MAD) del fondo.
  - Separación de frecuencias por filtrado paso bajo 1D gaussiano para suprimir exclusivamente el banding de alta frecuencia sin alterar gradientes astronómicos suaves.
  - Controles en el Revelador (`panel_starnet.py`): deslizador de intensidad (0% a 100%) y selector de orientación (Horizontal, Vertical o Ambos ejes).
* **Alineación Elástica No Rígida por Thin Plate Splines (TPS con Remap Lanczos4):**
  - Implementación en `core/stacking.py:compute_tps_remap_grid` de deformación elástica subpíxel por mallas *Thin Plate Splines* combinada con interpolación `cv2.INTER_LANCZOS4`.
  - Resuelve la distorsión periférica diferencial en las esquinas generada por rotación de campo en objetivos gran angular y reflectores en modo seguimiento (*tracker* / cielo profundo).
* **Diagnóstico Óptico 3x3 de Campo y Sesión (Curvatura vs Sensor Tilt):**
  - Implementación en `core/frame_culling.py:compute_3x3_optical_diagnosis` de rejilla 3x3 para mapear FWHM y excentricidad en centro, laterales y esquinas del encuadre.
  - Clasificación analítica de anomalías: Curvatura de campo simétrica vs Inclinación de sensor (*Sensor Tilt*) / flexión mecánica.
  - Diagnóstico individual integrado en el tooltip del badge de calidad de la lista de tomas (`FileListRow`).
  - Diagnóstico sintético global de sesión (`diagnose_session_optics`) emitido en el registro del Apilador con recomendaciones de ajuste de backfocus, colimación o espaciado del aplanador.
* **Calibración Matemática en Espacio Puro CFA (Pre-Debayer):**
  - Soporte en `core/stacking.py:load_image_as_float32` para restar el exceso térmico del Master Dark y normalizar por Master Flat directamente sobre los fotositos de la matriz Bayer (CFA) antes de la interpolación de color.

### Mejorado
* **Ergonomía de Ingesta en el Apilador (Sección 2: Calibración y Tomas):**
  - Reubicación de los botones «Añadir Tomas...» y «Limpiar Pestaña» al inicio de la Sección 2 en `gui/tab_stacker.py`, situándolos en la cabecera directamente encima de las pestañas (`Lights`, `Darks`, `Flats`, `Bias`, `Suelo`).
  - Evita que los botones de carga queden desplazados hacia abajo o por debajo de la barra de control de calidad y cribado estelar (`culling_bar`).
* **Robustez de Integración Kappa-Sigma:**
  - Ajuste de umbral de máscara a `channel_data > -0.5` en los bucles de acumulación en `core/stacking.py` para prevenir exclusiones indebidas de valores oscuros válidos.
  - Aseguramiento de rango físico `[0.0, 1.0]` mediante recorte in-place en la salida final apilada (`stream_stack_auto`).

## [0.12.0] - 2026-10-31

### Añadido
* **Nuevo Módulo Dedicado: Lluvias de Meteoros (`gui/tab_meteors.py` y `core/meteors.py`):**
  - **Detección Algorítmica Acelerada con Numba:** Sustracción temporal diferencial continua `_numba_positive_diff_and_stats` (nogil) y estimación robusta de ruido del cielo (MAD) para procesar cientos de tomas nocturnas a máxima velocidad.
  - **Arquitectura Híbrida Rendimiento/Resolución:** Escaneo ultra-rápido en binning 2:1 (`load_fast_meteor_frame`, ~20s para 160+ tomas RAW Nikon NEF, Sony ARW, Canon CR2/CR3, DNG) y composición final con fidelidad nativa al 100% (resolución 1:1) exclusivamente para las tomas seleccionadas.
  - **Fusión Fotométrica en Modo Aclarar (Lighten) con Calibración RGB:**
    - Estimación robusta del pedestal de cielo por canal RGB (percentil 30) en el entorno local del bólido y en la imagen base, eliminando cualquier dominante de color o alteración cromática.
    - Máscara vectorial en cápsula ajustada al FWHM de la traza con desvanecimiento gaussiano suave y puerta de ruido adaptativa (*Noise Gate* a 2.0σ).
    - Fusión en modo Aclarar: `out_img += mask * max(0.0, patch_calibrado - out_img)`, erradicando al 100% la acumulación de ruido estocástico, la duplicación/engorde de estrellas y las auras luminosas artificiales.
  - **Discriminación Inteligente de Satélites y Falsos Positivos:**
    - *Persistencia orbital multicuadro:* Descarte automático de trazas colineales que continúan a lo largo de 2 o 3 fotogramas consecutivos con el mismo rumbo.
    - *Cruces intra-fotograma:* Descarte de trazas que se intersectan en la misma exposición (geometría orbital incompatible con meteoroides).
    - *Filtro de continuidad de haz:* Comprobación de perfil longitudinal (iluminación continua con análisis de huecos oscuros internos) para evitar falsos positivos por alineaciones casuales de estrellas.
  - **Discriminación Cromática Adaptativa de Aviones:**
    - Evaluación de exceso cromático relativo diferencial $(\Delta R, \Delta G, \Delta B)$ sobre el fondo del cielo local, inmune a fotos subexpuestas o de bajo flujo.
    - Detección de balizas bicolores simultáneas (luces rojas a babor y verdes a estribor) y análisis de estrobos periódicos pulsantes con prominencia de caída entre destellos.
  - **Reproyección Homográfica al Radiante Celeste:**
    - Cálculo de matrices homográficas $H$ mediante asterismos estelares invariantes y RANSAC (`compute_frame_homography_to_ref`), compensando la rotación diurna de la Tierra para proyectar cada meteoro a su constelación de origen.
    - Estimación por mínimos cuadrados del punto radiante óptimo e identificación automática de meteoros de la lluvia vs. esporádicos.
  - **Galería de Culling y Lienzo Gráfico Interactivo:**
    - Tabla interactiva con censo detallado (longitud, ángulo, flujo pico, divergencia respecto al radiante y continuidad de haz).
    - Selección de usuario como verdad absoluta (`is_meteor`) respetada estrictamente en la composición.
    - Botón de alternancia de visualización `[Ver Compuesto]` / `[Ver Toma]` para comparar el compuesto final contra tomas individuales sin perder el resultado.
    - Retículas de resalte vectorial individuales y modo colectivo `[👁️ Resaltar Todas]`, con centrado y zoom 1:1 en el lienzo.
  - **Exportación Multicapa PSD (16-bit):**
    - Generación nativa de archivos PSD de 16 bits con cada meteoro en su propia capa independiente en modo `Lighten` sobre fondo transparente.
    - Optimización por caja delimitadora (*Bounding Box*): recorte espacial de cada capa al área activa del bólido, reduciendo el tamaño del archivo PSD de más de 2 GB a ~150 MB.
    - Inclusión de vista previa compuesta previa (`ImageData`) para miniaturas en exploradores.
  - **Persistencia de Sesión Completa (`.astrometeor`):**
    - Guardado y restauración de tomas cargadas, toma de referencia, máscara de suelo, candidatos detectados, clasificación y parámetros de fusión.

## [0.11.6] - 2026-10-30

### Añadido
* **Módulo de Panorámicas: Modo Ráfaga y Apilado Previo por Tesela (Burst Stacking):**
  - Implementación en `core/panorama.py:stack_and_stitch_nightscape_panorama` y `gui/tab_panorama.py` de una canalización integral de 2 fases: pre-apilado multihilo de reducción de ruido en cada panel antes del cosido geométrico final.
  - Modos de agrupación por tesela: selección fija de tomas (2 a 10 tomas por panel) o detección automática temporal por marca de tiempo EXIF (`group_panel_paths`).
  - Soporte para monturas astronómicas: modo *Trípode Fijo* (alineación traslacional para suprimir ruido sin deformar el horizonte) y modo *Star Tracker* (compensación de rotación sidérea y seguimiento estelar).
  - Desacoplamiento inteligente de cielo y suelo mediante auto-máscara IA (`compose_sky_ground_with_anti_ghosting`): apilado dual por tesela con transición continua en el horizonte y eliminación de estelas fantasma (*ghosting*).
* **Módulo de Panorámicas: Motor de Alineación Guiada por Estrellas (Star Triangle Matching):**
  - Nuevo pipeline de registro astronómico en `core/panorama.py`:
    - Extracción morfológica de estrellas brillantes con filtrado Top-Hat y refinamiento de centroides subpíxel (`extract_bright_stars`).
    - Construcción de descriptores invariantes de triángulos estelares / asterismos (`build_star_triangle_descriptors`) basados en ratios métricas de lados y ángulos.
    - Correspondencia espacial acelerada con k-d tree (`match_star_triangles`) y estimación homográfica robusta RANSAC para coser teselas nocturnas profundas donde algoritmos tradicionales de visión artificial (ORB/SIFT) fallan por falta de textura diurna.
* **Módulo de Panorámicas: Compensación Automática de Viñeteo:**
  - Estimación estadística en `core/panorama.py:estimate_series_vignetting` de la caída perimétrica de luz en bordes y esquinas a partir del fondo de cielo de la serie panorámica.
  - Modelado radial de ganancia (`apply_vignette_compensation`) para ecualizar la iluminación entre fotogramas adyacentes y erradicar bandas oscuras o costuras verticales.
* **Módulo de Panorámicas: Control de Curvatura de Arco (Arch Curvature):**
  - Control de deformación geométrica vertical en la proyección cilíndrica/esférica para nivelar o acentuar el arco de la Vía Láctea según la composición deseada.
* **Módulo de Panorámicas: Persistencia Completa de Sesión (`.astropano`):**
  - Serialización y restauración integral en `save_panorama_session` y `load_panorama_session` de paneles activos, modo ráfaga, parámetros de montura, estado de inclusión individual, geometría y ajustes fotométricos.

### Corregido
* **Eclipses: Prevención de Cierre Abrupto (Crash) por Concurrencia de Workers:**
  - Deshabilitación de botones de acción (`btn_apply_filters` y `btn_detect_all`) durante la ejecución de la fusión HDR bracketing en `gui/tab_eclipse.py`.
  - Protección con guardas contra sobreescritura del hilo `QThread` (`EclipseWorker`) en ejecución nativa, evitando el fallo de terminación forzada del proceso Qt (`QThread: Destroyed while thread is still running`).
  - Reactivación coordinada y estilización de estado deshabilitado (`QPushButton:disabled`) en el botón de filtros coronales.
* **Revelador: Ajuste Dimensional y Recorte de Capas StarNet en Zoom 1:1:**
  - Corrección en `gui/tab_developer.py`: recorte espacial coordinado de las capas sin estrellas (`image_starless`) y sólo estrellas (`image_stars`) al activar la inspección a resolución nativa del 100%.
  - Escalado y alineación del subrecorte para el caché de reducción de ruido neuronal Starless AI Denoise (`_process_starless_base`), eliminando desajustes de escala y artefactos de estiramiento en el lienzo.
* **Lienzo (Canvas): Desacoplamiento de Interacciones de Paneo y Máscara:**
  - Corrección en `gui/canvas.py`: navegación fluida con barra espaciadora o botón izquierdo del ratón en niveles de zoom elevados, evitando activaciones accidentales del cursor de mano abierta cuando las herramientas de trazado o pincel de máscara están operativas.

## [0.11.5] - 2026-10-29

### Añadido
* **Motor de Apilado: Auto-Selección Inteligente de Toma de Referencia:**
  - Selección algorítmica de la toma maestra en `core/frame_culling.py:pick_best_reference_frame` guiada por análisis multifactorial de calidad óptica (mínima FWHM, mayor censo estelar, contraste y nitidez).
  - Priorización automática de tomas marcadas como recomendadas por el culling, asegurando la máxima fidelidad geométrica y fotométrica del registro estelar sin intervención manual.
* **Motor de Apilado: Normalización Fotométrica Previa (Linear Fit):**
  - Implementación en `core/stacking.py:apply_linear_fit_normalization` y `compute_sky_background_stats` de un ajuste lineal fotométrico ($I'_k = a_k \cdot I_k + b_k$) antes del rechazo estadístico Kappa-Sigma.
  - Igualación precisa del pedestal de fondo y la dispersión (MAD) del cielo respecto a la toma de referencia mediante submuestreo acelerado (paso 8) y filtrado por máscara de cielo.
  - Neutralización transparente de variaciones de transparencia atmosférica, nubes pasajeras y gradientes dinámicos a lo largo de la sesión de captura.
* **Motor de Apilado: Integración Kappa-Sigma Adaptativa Ponderada:**
  - Ponderación matemática en el kernel Numba LLVM (`_kappa_sigma_kernel_numba`) y fallback NumPy donde cada sub-toma contribuye al promedio según su métrica de calidad inversa a la FWHM ($w_i \propto 1 / \text{FWHM}_i^2$).
  - Maximización de la relación señal/ruido (SNR) final y reducción efectiva del halo difuso en estrellas de tomas afectadas por seeing degradado o rachas de viento.
* **Motor de Apilado: Modos Flexibles de Integración de Suelo Terrestre:**
  - Incorporación en `core/stacking.py` y `gui/tab_stacker.py` de tres estrategias diferenciadas para el canal terrestre:
    - *Toma de Referencia Única:* Máxima fidelidad instantánea de un único fotograma nítido.
    - *Min-Stack (Anti-ghosting / Vegetación):* Fusión por percentil mínimo ($P_{10}$) que elimina radicalmente fantasmas, estelas traslúcidas y movimiento de hojas o ramas causados por viento o personas en movimiento.
    - *Mediana:* Supresión robusta de ruido térmico y artefactos transitorios en paisajes estáticos.
* **Revelador: Supresión de Halos en Horizonte y Desplazamiento Perimétrico (Edge Shift):**
  - Nuevo módulo algorítmico en `core/masking.py:suppress_horizon_halos` con clamping de luminancia local optimizado por caja delimitadora (*bounding box*, >8x más rápido) para eliminar bordes claros o halos residuales en la silueta del terreno sin tocar las texturas interiores.
  - Desplazamiento perimétrico subpíxel (`shift_mask_edge`) para contraer o dilatar la máscara de cielo según la complejidad del contorno arbóreo o montañoso.
  - Integración de los controles deslizantes correspondientes en el panel de cielo/suelo (`gui/developer/panels/panel_ground_sky.py`) y persistencia completa en presets y recetas (`core/developer_presets.py`).

### Corregido
* **Revelador: Sincronización Bidireccional de Zoom 1:1 (Canvas y Escala):**
  - Corrección de desincronización de estado en `gui/tab_developer.py:on_canvas_zoom_toggled`: al pulsar el botón "Zoom 100% (C)" o pulsar 'C', `DeveloperTab.is_zoomed_100` cambiaba a `True` pero el lienzo (`canvas.is_zoomed`) quedaba en `False`, provocando que `canvas.get_render_geometry()` forzase el modo *Fit* (estirando el recorte a pantalla completa) y deshabilitase el paneo/arrastre con ratón.
  - Sincronización unificada de `canvas.is_zoomed`, `zoom_center_img` y `_zoom_background_pixmap`, garantizando escala nativa de píxel 1.0 y desplazamiento suave idéntico tanto por botón, atajo de teclado como clic derecho.
* **Revelador: Aislamiento y Sincronización de la Capa de Suelo en `MaskLayersWidget`:**
  - Corrección del cálculo de miniatura en vivo para la Capa de Suelo: aislamiento estricto multiplicando los datos por la máscara de tierra invertida `(1 - sky_mask)`, evitando que el cielo sobreexponga la vista previa o falsee el cálculo de curvas y estirado MTF.
  - Diferenciación y sincronización de controles en `DeveloperTab`: desacoplamiento riguroso entre ajustes lineales pre-estirado (EV lineal de suelo, sombras, reducción de ruido, anti-halo) y ajustes tonales post-estirado de la capa de suelo.
* **Apilador: Resolución de Fuga de Ámbito `UnboundLocalError` en Worker:**
  - Corrección en `gui/worker.py` donde la estructura de datos `aligned_results` se eliminaba de memoria de forma prematura antes de extraer y persistir las rutas de los fotogramas integrados resultantes.

### Optimizado
* **Revelador / Eclipses: Preservación Completa de Rango Dinámico Float32:**
  - Auditoría y blindaje del paso de datos lineales de 32 bits flotantes desde el módulo de Eclipses HDR hacia la mesa de trabajo del Revelador, garantizando cero pérdida de rango dinámico ni redondeos a 16 o 8 bits antes de la compresión tonal.

## [0.11.4] - 2026-10-28

### Añadido
* **Motor Avanzado de Procesado de Eclipses HDR (MGN & Filtros Coronales):**
  - Implementación del algoritmo **Multi-Scale Gaussian Normalization (MGN)** (Morgan & Druckmüller, 2014) en `core/eclipse.py`, descomponiendo la corona en 6 bandas de frecuencias espaciales normalizadas por desviación local ($\sigma \in [1.5, 48]$ px) con ponderación no lineal de gradientes finos.
  - **Balance de Blancos Coronal Automático:** Calibración fotométrica espectral inspirada en *Agentic-Eclipse-Library* (Pere Guerra), muestreando el anillo coronal medio ($1.2 - 1.8 R_\odot$) para neutralizar dominantes de dispersión atmosférica sin desaturar protuberancias solares.
  - **Reducción de Ruido Cromático Local:** Filtrado selectivo en el espacio LAB guiado por la señal coronal con máscara de protección para la cromosfera y prominencias $H\alpha$ en el limbo ($1.0 - 1.15 R_\odot$).
  - **Suelo de Ruido Adaptativo y Margen de Crominancia:** Umbral dinámico de supresión de grano en cielo oscuro exterior y contención de gradientes cromáticos espurios.
* **Lanzador Ligero para Windows (`astroloom.bat`):**
  - Script de arranque rápido por doble clic sin ventana persistente de consola (`pythonw`).
  - Detección automática y priorización transparente de entornos virtuales locales (`.venv` o `venv`) con fallback al Python del sistema y aviso informativo si no está configurado en el `PATH`.
* **Diálogo Modal de Progreso Interactivo en StarNet:**
  - Barra modal de progreso (QProgressDialog) que bloquea la interfaz durante la inferencia para evitar manipulaciones erróneas y muestra en tiempo real el bloque y porcentaje procesado, con botón de cancelación inmediata.
* **Upsampling 2x en StarNet para Gran Angular:**
  - Checkbox opcional en el panel de StarNet que interpola al 200% (bicúbica) antes de la inferencia, permitiendo detectar y eliminar limpiamente estrellas diminutas de 1-2 píxeles en focales gran angular (14-35 mm).
  - Reescalado final suave con INTER_AREA y sustracción directa sobre la base nativa original.
* **Confirmación Defensiva y Estado Dinámico en StarNet:**
  - Diálogo modal de advertencia al pulsar el botón de StarNet si ya existen capas separadas en la sesión activa, evitando re-ejecuciones accidentales costosas en GPU/CPU.
  - Actualización reactiva del texto del botón a 'Volver a separar estrellas (Sobrescribir)' y del estado de las insignias.
* **Soporte de Deshacer / Rehacer Completo para StarNet (Ctrl+Z / Ctrl+Y):**
  - Registro de eventos `starnet_separation` en la pila de historial que permite revertir y restaurar las capas desacopladas, desbloqueando y bloqueando dinámicamente los paneles base dependientes (Balance de blancos, Color y Estirado).
* **Actualización de Showcase y Créditos Formales en Ajustes y Eclipses:**
  - Nueva fotografía de escaparate de la Vía Láctea (838x1254) desarrollada íntegramente con el flujo suite de AstroLoom.
  - Reconocimiento explícito y agradecimientos en `README.md`, `gui/tab_eclipse.py` y `gui/tab_settings.py` a Pere Guerra (*Agentic-Eclipse-Library*), Nikita Misiura (*StarNet++*) y Dr. Miloslav Druckmüller (*Brno University of Technology*).

### Corregido
* **Eliminación de Costuras Pentagonales en Fusión HDR de Eclipses:**
  - Transición progresiva ampliada en la rampa de ponderación de saturación (`sat_lo`), mitigando artefactos poligonales a lo largo de las isofotas de los cinco *streamers* coronales principales amplificados por filtros de gradiente.
* **Fallo de Broadcasting al Cargar Proyectos .devloom Recortados:**
  - Corrección de la excepción `operands could not be broadcast together with shapes` producida al reabrir proyectos guardados tras aplicar un recorte donde la imagen fuente en disco conservaba las dimensiones originales.
  - Reconstrucción fiel de la base lineal 32-bit en memoria (`raw_linear_starless + stars`) y serialización nativa de `base/cropped_base.png` (16-bit) en el contenedor `.devloom` para proyectos recortados.
  - Alineación dimensional estricta defensiva en `ResolutionPyramid` (proxies preview y draft), `_compose_active_base` y `apply_developer_pipeline`.

### Optimizado
* **Recorte Dinámico de Región de Interés (ROI) en Eclipses:**
  - Detección de radio y centro del limbo solar/lunar para delimitar el área de cómputo de filtros gaussianos pesados, acelerando el procesado ~3x y reduciendo el consumo de RAM en un 65%.
* **Paso (Stride) por Defecto a 384 px en StarNet:**
  - Adaptado a la morfología de paisaje nocturno, reduciendo el número de bloques a la mitad y acelerando la inferencia ~2.2x sin comprometer la separación en estrellas puntuales.

## [0.11.3] - 2026-10-27

### Añadido
* **Inferencia Nativa de StarNet v2 mediante ONNX Runtime con Aceleración GPU DirectML:**
  - Implementación del nuevo módulo core/starnet_onnx.py para ejecutar la red neuronal StarNet v2 directamente en GPU con DirectML (y fallback transparente a CPU) sin depender de binarios externos (starnet2.exe), dependencias C++ o I/O en disco.
  - Tiling de inferencia en baldosas (512x512) con ventana 2D de Hann y solapamiento continuo (stride 256) que elimina discontinuidades en imágenes astronómicas de ultra-alta resolución.
  - Ciclo MTF simétrico per-canal para inferencia no destructiva sobre datos en espacio lineal con restauración espectral exacta.
* **Descargador Asistido de Pesos del Modelo (starnet2.onnx):**
  - Diálogo interactivo en el Revelador que detecta la ausencia del modelo y ofrece la descarga directa y descompresión desatendida del archivo oficial (~131 MB) alojado en models/starnet2.onnx.
  - Hilo de trabajo en segundo plano (gui/worker.py:ModelDownloadWorker) con diálogo modal de progreso porcentual, megabytes transferidos y soporte de cancelación segura.
  - Detección automática inteligente de instalaciones locales existentes de StarNet 2 en el sistema para copia instantánea sin consumo de ancho de banda.
* **Compatibilidad Híbrida y Fallback Transparente:**
  - core/starnet_bridge.py prioriza el motor nativo ONNX y conmuta transparentemente al ejecutable CLI tradicional si el usuario define una ruta personalizada en la pestaña de Ajustes.
  - Indicador de estado dinámico en la pestaña de Ajustes (gui/tab_settings.py) que informa de la disponibilidad del modelo ONNX y del proveedor de hardware activo.

## [0.11.2] - 2026-10-27

### Optimizado
* **Arquitectura de Caché Lineal Pre-Polución Lumínica en el Pipeline:**
  - Desacoplamiento del Balance de Blancos y la Saturación/Vibranza global mediante un búfer de hito lineal intermedio (`precomputed_pre_lp_base` / `_cache_ms_pre_lp_img`).
  - Al separar con StarNet++, la base previa a la polución queda congelada en memoria: ajustar el deslizador de Contaminación Lumínica omite el 100% de los cálculos de WB y conversiones de espacio de color RGB↔HSV, evaluando la cúpula analítica 2D directamente sobre el recorte 1:1 o vista previa en menos de 20 ms.
  - Si la polución lumínica no se modifica, la etapa lineal completa cuesta 0 ms mediante punteros en caché (`_cache_ms_linear_img`).
* **Bloqueo Selectivo y Coherencia de Controles al Desacoplar con StarNet++:**
  - Al generar las capas independientes (*Fondo Nebular* y *Estrellas*), los paneles globales redundantes de la izquierda se bloquean automáticamente con insignias visuales de estado:
    - Balance de Blancos -> `🔒 Integrado`
    - Color y Saturación global -> `🔒 En capas`
    - Estirado Tonal global (MTF / GHS) -> `🔒 Base fijada`
  - Previene incoherencias cromáticas (donde el WB global afectaba solo al fondo y desfasaba las estrellas) y elimina recálculos redundantes en cada redibujado de Zoom 1:1.
  - El panel de **Reducción de Contaminación Lumínica** permanece 100% libre e interactivo para calibrar el velo de fondo sin afectar al tren estelar.
  - Al reiniciar o limpiar StarNet, todos los paneles se rehabilitan instantáneamente de forma no destructiva.
* **Preservación de Física Espectral Estelar e Ignorado de Balance de Blancos en Capa de Estrellas:**
  - Ocultación contextual de los controles de Temperatura y Tinte en el Gestor de Capas cuando la capa activa es *"⭐ Capa de Estrellas"*.
  - Fijación forzada a neutro (`layer.temp = 0.0`, `layer.tint = 0.0`) que protege el índice de color B-V intrínseco de los astros (estrellas azules calientes, amarillas y enanas rojas) frente a dominantes arbitrarias.
  - Al estar neutralizados, el motor multicapa evalúa `has_adj = False` y se salta por completo la función `apply_local_adjustments_to_image` sobre la capa de estrellas (omitiendo copias de memoria, conversiones HSV y el bucle JIT de Numba), con una ganancia directa de 20-35 ms por fotograma en Zoom 1:1 y vistas completas.

## [0.11.1] - 2026-10-24

### Añadido
* **Sistema de Proyectos y Sesiones (.devloom) en el Revelador:**
  - Arquitectura completa en `core/project_io.py` para guardar y restaurar el estado íntegro de trabajo mediante contenedores ZIP comprimidos con extensión `.devloom`.
  - Serialización estructurada de metadatos, parámetros de revelado (deslizadores, recortado, MTF, GHS, balances), historial de capas y curvas tonales interactivas.
  - Almacenamiento de máscaras espaciales de ajuste local en formato PNG de 16 bits sin pérdida (`uint16`) para preservar gradientes suaves y prevenir posterización o banding.
  - Empaquetado de capas desacopladas de StarNet (*Starless* y *Stars-only*) dentro del archivo `.devloom` en formato TIFF de 16 bits comprimido con zlib, permitiendo continuar proyectos con separación estelar sin necesidad de recalcular.
  - Diálogo de progreso modal interactivo (`QProgressDialog`) con informe pormenorizado paso a paso en el Registro de Actividad para operaciones de guardado y carga.
  - Detección de cambios no guardados con indicador de asterisco (`*`) en el título de la ventana y confirmación preventiva contra pérdida de trabajo al abrir nuevos proyectos o imágenes.
  - Asistente de re-vinculación interactiva de imágenes base cuando los archivos originales han cambiado de ruta o nombre, mostrando explícitamente el nombre del fichero a localizar.
  - Soporte completo para arrastrar y soltar (Drag & Drop) de archivos `.devloom` directamente sobre el lienzo del Revelador.
* **Reducción de Ruido con IA Ligera (NAFNet / ONNX Runtime):**
  - Integración de arquitectura de red neuronal convolucional sin activaciones no lineales (*Nonlinear Activation Free Network*) en `core/ai_denoise.py` para inferencia local multihilo de alto rendimiento.
  - Reducción de ruido avanzada para cielo profundo y terreno nocturno con preservación geométrica de estrellas, detalles de alta frecuencia y micro-contraste.

### Optimizado
* **Rediseño Ergonómico del Selector de Modo de Eclipse:**
  - Sustitución de botones conmutadores por un selector integrado de sub-pestañas (`EclipseModeToggle`) en `gui/tab_eclipse.py` con iconografía visual temática diferenciada (Sol dorado para modo solar y Luna cyan para modo lunar).
* **Reinicio Limpio del Historial Deshacer / Rehacer:**
  - Al cargar un proyecto `.devloom`, la pila de historial (`UndoStack`) se inicializa limpiamente tomando el estado del proyecto como punto de partida base (`clean`), evitando deshacer hacia estados de sesiones anteriores.

### Corregido
* **Caché y Previsualización de Miniaturas en Gestor de Capas:**
  - Corrección del bug donde las miniaturas en tamaño mediano (**M**) de capas generadas por StarNet se mostraban lineales y oscuras debido a un cálculo prematuro previo al estirado de previsualización.
  - Inclusión de invalidación forzada de caché y estirado dinámico de fallback, garantizando miniaturas fotorrealistas y estiradas idénticamente en tamaños S, M y L.

## [0.11.0] - 2026-10-24

### Añadido
* **Estirado Adaptativo RGB para Fondo Nebular (Starless):**
  - Motor matemático analítico en `core/stretch.py` (`auto_stretch_adaptive_starless`) basado en transformación no lineal MTF con corte estadístico robusto (sigmas MAD) y realce de saturación en HSV.
  - Aislamiento estricto del cómputo estadístico mediante la máscara de cielo (`sky_mask`): evita que las sombras oscuras del terreno o el horizonte falseen la mediana del fondo celeste o degraden el contraste de la Vía Láctea.
  - Soporte de canales de color independientes (*unlinked* por defecto) para neutralizar dominantes cromáticas de fondo y realzar las tonalidades cálidas del polvo interestelar.
  - Botón directo *"Estirado Adaptativo RGB"* en el panel de StarNet (`panel_starnet.py`) y controles deslizantes dedicados (*Fondo Objetivo*, *Recorte Sombras*, *Realce Saturación*, *Difuminado Horizonte* y *Desvincular Canales*) en la tarjeta de capa Starless (`mask_layers_widget.py`).
  - Integración completa con el historial de Deshacer / Rehacer (`Ctrl+Z` / `Ctrl+Y`) en el Revelador, preservando la copia lineal intacta (`raw_linear_starless`) y reteniendo la capa seleccionada tras el procesado.
* **Herramientas de Edición Rápida y Silueta en Máscaras del Apilador:**
  - **Pintar en Máscara:** Nuevo botón y función `apply_direct_brush_to_mask` en `core/masking.py` para aplicar trazos verdes (cielo) o rojos (suelo) directamente con centro sólido y borde suavizado local al instante, sin esperar el cómputo de GrabCut.
  - **Expandir Suelo (+2px) y Contraer (-2px):** Botones de ajuste morfológico perimétrico en un clic para afinar la cobertura del horizonte sobre ramas finas o vegetación.
  - **Refinado GrabCut Mono-Trazo sobre Máscara Base:** GrabCut ahora permite ejecutar refinados introduciendo trazos de un solo color (solo cielo o solo suelo) cuando ya existe una máscara base previa calculada (p. ej. por IA en 1 clic).

### Optimizado
* **Fusión Anti-Ghosting Continua por Signed Distance Function (SDF):**
  - Reescritura del algoritmo en `core/stacking.py` (`compose_sky_ground_with_anti_ghosting`) sustituyendo la dilatación morfológica discreta por SDF (`dist_to_gnd - dist_to_sky`) con transición óptica suave de 2.5 px de radio (5 px de ancho total), eliminando halos translúcidos difusos.
  - **Protección Automática de Follaje Fino:** Blindaje fotométrico en la franja de seguridad del horizonte que detecta ramas y estructuras oscuras del suelo y les otorga prioridad absoluta y opaca sobre el cielo en movimiento, erradicando ramas fantasma y sangrado estelar.
* **Exclusión de Píxeles Inválidos de Suelo en Kernels Numba:**
  - Adaptación de los kernels LLVM multihilo (`_kappa_sigma_kernel_numba`, `_percentile_kernel_numba`, `_median_kernel_numba`) para omitir dinámicamente valores negativos (`< 0.0`), permitiendo descartar el terreno desplazado durante el apilado del cielo sin sesgos hacia el negro.
* **Resguardo del Suelo de Referencia Puro:**
  - En el flujo de apilado dual, el fotograma de suelo de referencia se preserva íntegro antes de cualquier sustracción o procesado de contaminación lumínica del cielo, garantizando el 100% de su rango dinámico y textura.
* **Recuperación Adaptativa de Ramas Finas en Segmentación IA:**
  - Incorporación de `_recover_fine_foliage` en `core/ai_horizon.py` a resolución nativa tras el Filtro Guiado, rescatando ramas delgadas que la red U²-Net omitía por el submuestreo inicial a 320×320.

### Corregido
* **Alineación Espacial y Escala en Zoom 100% (1:1):**
  - Sincronización de geometría (`crop_rect` y `full_shape`) en el motor 2D de contaminación lumínica (`core/light_pollution.py`) y en el canvas (`gui/canvas.py`), garantizando que la cúpula de luz y los overlays de máscara mantengan su posición y escala global sin distorsión al hacer zoom al 100%.

## [0.10.1] - 2026-10-19

### Añadido
* **Motor Multietapa Astro Denoise con Desacoplamiento Cromático y Máscaras Espaciales:**
  - Separación de canales de luminancia y crominancia en espacio de color YCrCb (`core/denoise.py`).
  - Suavizado selectivo de crominancia (`denoise_color`) para erradicar ruido de color de sensor y manchas térmicas sin degradar la definición estructural ni los colores de estrellas.
  - Filtrado bilateral de luminancia guiado por doble máscara adaptativa (`denoise_mask`):
    - *Máscara de Luminancia Invertida:* Concentra el filtrado en zonas de cielo oscuro de baja relación señal/ruido sin empastar nebulosas ni altas luces.
    - *Máscara de Gradiente Sobel:* Detecta y blinda estrellas, filamentos y límites de contraste para preservar la nitidez.
  - Controles avanzados desplegables mediante botón de engranaje (⚙) tanto en el panel acordeón (`panel_starnet.py`) como en la tarjeta de capa *Fondo Nebular (Starless)* en la pila de capas (`mask_layers_widget.py`).
  - Sincronización bidireccional continua de deslizadores de ruido, compatibilidad con Deshacer / Rehacer y persistencia en presets de revelado.
* **Previsualización de Estirado en Tiempo Real a >1.000 FPS (Display Transfer Function / 1D LUT):**
  - Mapeo 1D instantáneo por Look-Up Table (LUT) de 65.536 valores de cuantización (16 bits) para deslizadores de estirado (exposición, contraste, sombras, altas luces y GHS), manteniendo intactos los datos originales en coma flotante de 32 bits en memoria.

### Optimizado
* **Desacoplamiento y Estabilidad de Previsualización (Anti-Jumping):**
  - Desacoplamiento de gradientes espaciales y composición de estrellas de la ruta rápida de LUT, eliminando saltos bruscos entre estados y garantizando previsualizaciones estables y continuas.

### Corregido
* **Alineación Vertical y Estandarización en Pila de Capas:**
  - Alineación vertical centrada (`Qt.AlignVCenter`) en `PrecisionSlider` para etiquetas, controles deslizantes, indicadores de modificación y cajas de entrada numéricas.
  - Estandarización del ancho de etiqueta a 130 px en todos los deslizadores de la pila de capas para un alineamiento horizontal limpio y coherente.
* **Estilos CSS y Colisión de Títulos en Cajas de Grupo:**
  - Corrección de colisión de títulos en `QGroupBox` (`#sl_star_diff_box` y `#sl_orton_box`) mediante márgenes superiores (`margin-top: 14px`) y rellenos (`padding-top: 14px`), evitando solapamientos y cortes con los bordes de la interfaz.

## [0.10.0] - 2026-10-19

### Añadido
* **Extracción Analítica de Gradientes de Fondo (Modelo Polinómico 2D):**
  - Motor matemático nativo en `core/stretch.py` (`extract_background_polynomial`) con selector de grado:
    - **Cuadrático (Grado 2):** Superficie parabólica 2D para corrección de cúpulas amplias de polución y viñeteo asimétrico.
    - **Lineal (Grado 1):** Plano inclinado 2D para gradientes direccionales sencillos.
  - Aislamiento estricto de siluetas terrestres mediante la máscara de cielo (`sky_mask`): evita contaminación por montañas, árboles o edificios oscuros y elimina halos en el horizonte.
  - Ejecución síncrona inmediata en NumPy (~15–25 ms), sin archivos temporales TIFF en disco ni procesos secundarios.

### Optimizado
* **Aceleración Masiva del Pipeline del Revelador (CPU / Numba Kernel Fusion):**
  - **Fusión de Kernels Numba JIT:** Fusión de etapas de ajuste local y composición de capas en coma flotante de 32 bits (`core/mask_layers.py`), eliminando pasadas intermedias y asignaciones innecesarias de memoria RAM.
  - **Pivote de Contraste Submuestreado:** Estimación de mediana por submuestreo rápido para calcular el centro de contraste sin bloquear la CPU calculando medianas completas sobre millones de píxeles en cada movimiento de ratón.
  - **Fast Draft Scrubbing & Supresión de Histograma:** Supresión reactiva del cálculo intensivo de histogramas durante el arrastre continuo de deslizadores y recomputación progresiva perezosa (*lazy evaluation*) al soltar.
  - **Aceleración en Deconvolución Óptica y Wavelets:** Optimización de iteraciones en Richardson-Lucy y descomposición multiescala À Trous.

### Corregido
* **Aislamiento Cromático en Máscaras de Capa (Color Bleed Fix):**
  - Corrección en el kernel de composición Numba para evitar que el ajuste de saturación de una capa con máscara de pincel afecte a píxeles no seleccionados fuera de la máscara.
* **Fidelidad y Gestión de Perfiles de Color ICC:**
  - Respeto integral del perfil de color de pantalla y perfiles ICC configurados o embebidos en el Revelador, evitando conversiones forzadas a sRGB estándar.
* **Normalización de Contraste y Fidelidad de Escala:**
  - Preservación exacta de la fidelidad tonal y rango dinámico durante operaciones de zoom y previsualización.

### Eliminado
* **Retiro Completo del Puente Externo de Extracción de Fondo:**
  - Eliminado el puente externo heredado y su worker en `gui/worker.py`.
  - Retirada la configuración obsoleta de suavizado de `config.json`, `config.default.json` y `core/config_manager.py`.
  - Eliminadas dependencias de ejecutables externos para extracción de fondo.

### Corregido
* **Histograma Reactivo en Curvas Tonales por Capa:**
  - Sincronización en tiempo real del histograma de fondo en el editor de curvas al mover los deslizadores de exposición, contraste, saturación y temperatura de cada capa (`apply_pre_curve_adjustments`).
  - Reactividad inmediata tanto en arrastre continuo (`sliderMoved`) como al soltar el ratón (`sliderReleased`), permitiendo previsualizar el cambio de distribución tonal sin retraso.
  - Filtrado espacial adaptativo para la capa *Fondo Nebular (Starless)*: cuando la máscara de suelo está deshabilitada se computa sobre el lienzo estirado completo, y cuando está activa se aísla exclusivamente sobre el cielo nocturno.
* **Rendimiento de Dibujado en Canvas:**
  - Optimización de re-renderizado y reducción de redundancias en operaciones de composición y visualización con zoom en el lienzo interactivo.

## [0.9.0] - 2026-10-17

### Añadido
* **Rediseño Integral AstroLoom Studio Pro (Tema Pro Creative Suite - Fases 1 a 3):**
  - **Nueva Identidad Visual Profesional:** Estética sobria y cinematográfica orientada a flujo de estudio profesional.
  - **Paleta de Color "Cosmic Pro Dark":** Fondos pizarra oscuros (`#0b0d13`), tarjetas de herramientas `#12151e`, bordes sutiles de precisión `#1e2538`, acentos en cian celestial (`#38bdf8`) y ámbar estelar (`#f59e0b`).
  - **Iconografía Vectorial Monocromática:** Eliminación de emojis informales en encabezados y botones, reemplazados por una colección nativa de iconos vectoriales SVG de alta definición (`gui/icons.py`).
  - **Homogeneización Global:** Consistencia visual y jerarquía tipográfica uniforme en los 7 módulos (Apilador, Revelador, Eclipses HDR, Eclipses Collage, Startrails, Panorámicas y Ajustes).
* **Arquitectura de 3 Columnas Pro en el Módulo Revelador:**
  - **Columna Izquierda (Navegación e Historial):** Panel colapsable de Navegador/Miniatura general, Gestor de Presets con catálogo oficial e historial de pasos Deshacer/Rehacer.
  - **Columna Central (Lienzo de Trabajo Centrado):** Lienzo interactivo ultra-amplio con barra de herramientas contextual, cortina divisoria Antes/Después (Split-View horizontal/vertical), avisos de clipping (`J`), pipeta de balance de blancos (`W`) y lupa flotante (`Z`).
  - **Columna Derecha (Ajustes de Revelado y Pila de Capas):** Acordeón colapsable con histograma RGB dinámico en cabecera, curvas tonales, paneles de procesado astronómico y Gestor de Capas y Máscaras.
  - **Divisores de Recorrido Amplio (*Center-Reach Splitters*):** Separadores rediseñados que permiten expandir las columnas laterales hacia el centro de la pantalla sin límites artificiales ni desbordamientos horizontales.
* **Curvas Tonales Interactivas Independientes por Capa:**
  - Integración de curvas tonales no destructivas dedicadas en cada capa individual (*Estrellas*, *Fondo Nebular / Starless*, *Suelo / Terreno*, *Capa Base* y máscaras de ajuste).
  - Permite modelar el contraste, sombras, medios tonos y altas luces de forma aislada para cada componente cósmico y terrestre.
  - Armonización matemática del histograma de fondo de la curva: proyecta fielmente el rango tonal post-estirado de los píxeles de la capa y filtrado por su máscara espacial correspondiente.
* **Miniaturas Visuales Dinámicas en la Pila de Capas con Tamaños S, M y L (XL):**
  - Renderizado en vivo de previsualizaciones fotorrealistas para cada capa (estrellas sobre fondo oscuro, nebulosa starless a todo color, silueta de terreno y máscaras monocromáticas para pinceles, luminancia y rango de color HSV).
  - **Selector de Tamaños S / M / L:**
    - **S (Compacto):** Fila de 42 px (miniatura de 23×34 px en vertical / 42×28 px en horizontal).
    - **M (Equilibrado):** Fila de 56 px (miniatura de 32×48 px en vertical / 56×37 px en horizontal).
    - **L (Amplitud XL):** Fila de 74 px (miniatura generosa de 44×66 px en vertical / 75×50 px en horizontal) para inspección nítida de detalles y máscaras.
  - **Adaptación Dinámica a la Orientación (Horizontal / Retrato):** Cálculo automático de la relación de aspecto real de la imagen cargada, evitando distorsiones o recortes forzados en fotografías verticales.
* **Controlador de Altura Adaptativo y Tirador de Arrastre Libre (`LayerListResizeHandle`):**
  - Reemplazo del divisor rígido por un control interactivo de altura con tirador ergonómico central.
  - Cálculo automático de altura óptima para mostrar todas las capas sin barras de desplazamiento internas molestas.
  - Independencia total del panel de propiedades: al desplegar los controles extendidos de la capa *Fondo Nebular (Starless)* (Ajustes de nebulosa, Efecto Orton, Glow de polvo), la lista mantiene su altura completa sin colapsar a una sola línea.
  - Arrastre interactivo con el ratón hacia abajo para expandir la lista libremente hasta 850 px, y doble clic en el tirador para restaurar el auto-ajuste instantáneo.

### Modificado
* **Modernización del Gestor de Presets:**
  - Diálogo modal de administración y guardado de presets adaptado al sistema de diseño oscuro Pro Suite.
  - Control de ancho mínimo y elisión de texto para prevenir desbordamientos horizontales en el panel izquierdo.
* **Ergonomía en Pestañas del Apilador:**
  - Eliminación de los botones de scroll forzados en la barra superior de archivos (*Lights*, *Darks*, *Flats*, *Bias*, *Suelo*) mediante una distribución compacta y elástica.
  - Incorporación de la etiqueta explicativa *"Perfil óptico:"* en el selector de cribado y gran angular.
* **Salto de Versión:**
  - Actualización a **v0.9.0** en `gui/main_window.py`, `gui/tab_settings.py`, `locales/es.json` y `locales/en.json`.
  - Actualización de documentación en `README.md`, `MANUAL_DE_USUARIO.md` y `ROADMAP.md`.

### Corregido
* **Visibilidad de Encabezados en Secciones Colapsables:** Corrección de la política de tamaño `QSizePolicy.Preferred` en títulos de `CollapsibleSection` para asegurar la legibilidad del texto en todos los módulos.
* **Resiliencia en Carga de Imagen Única:** Corrección del error `ValueError: The truth value of an array with more than one element is ambiguous` al cargar archivos en el revelador antes de la división en capas.
* **Sincronización de Previsualización:** Optimización del ciclo de renderizado en vivo para cambios fluidos al alternar visibilidad de capas o modificar curvas tonales.

## [0.8.5] - 2026-10-16

### Añadido
* **Deconvolución Óptica Regularizada (Richardson-Lucy / Estimador PSF) [P10]:**
  - **Motor Numérico Especializado (`core/deconvolution.py`):**
    - Modelado analítico de PSF con perfiles astrofísicos **Moffat 2D** ($\beta \approx 4.5$) y Gaussiano 2D, con soporte para FWHM subpíxel, relación de aspecto/elipticidad ($1.00\times$ a $2.50\times$) y ángulo de orientación de coma ($-90^\circ$ a $+90^\circ$).
    - **Estimador Empírico Automático de PSF (`estimate_psf_from_stars`):** Detección estadística y aislamiento morfológico Top-Hat de estrellas no saturadas con medición subpíxel por interpolación fraccional de cortes ortogonales.
    - **Deconvolución Iterativa Richardson-Lucy (R-L):** Desacoplo en el espacio de Luminancia Perceptual (ITU-R BT.709) con propagación cromática multiplicativa, garantizando estricta preservación de los tonos estelares sin aberraciones de color.
    - **Soporte Local Antianillos (*Local Deringing Support*):** Máscara perimetral dilatada de núcleos estelares brillantes que erradica halos oscuros ("donuts").
    - **Amortiguación Bayesiana de Ruido (*Bayesian Noise Damping*):** Estimación MAD de alta frecuencia del sensor para atenuar actualizaciones en cielo oscuro y evitar grano.
    - **Ámbitos de Aplicación:** *Toda la Imagen*, *Solo Estrellas* o *Solo Fondo / Nebulosa*.
  - **Sección Dedicada en el Revelador (`gui/tab_developer.py`):**
    - Acordeón colapsable con botón de estimación automática de PSF, barra de iteraciones (0 a 40), barra de FWHM (1.0 a 8.0 px) y desplegable `⚙️` para deringing, damping, elipticidad, ángulo y modelo.
    - Integración completa en el pipeline no destructivo (previsualización en vivo, Zoom 1:1, comparador Antes/Después, Deshacer/Rehacer y exportación de alta resolución a TIFF, FITS y PSD).
* **Apilado de Ventana Deslizante para Vídeo Time-Lapse (Sub-stacking / Rolling Stacker) [P7]:**
  - **Pipeline Temporal por Lotes Deslizantes (`core/substacking.py`):**
    - Aceleración masiva de SNR ($\sqrt{W}$ de ganancia por fotograma) en time-lapses nocturnos de intervalómetro.
    - Pre-cálculo de homografías adyacentes encadenadas en $O(N)$ y buffer FIFO en memoria RAM $O(W)$.
    - Modos de ventana deslizante continua (paso = 1) o bloques fijos no solapados, con ponderación temporal gaussiana, triangular o uniforme.
    - **Tratamiento Dual de Suelo Libre de Fantasmas:** Promedio temporal estático de bajo ruido para trípode fijo o ancla central para cámaras con deriva, con pre-neutralización de suelo en tomas individuales y corrección de máscara invertida deformada para erradicar árboles fantasma (*ghost trees*).
    - **Aceleración Multihilo:** Paralelización completa en CPU de extracción de descriptores ORB y deformación geométrica Lanczos, con escalado a resolución de vídeo de destino durante el almacenamiento en caché para una fluidez total.
    - Exportación directa a vídeo `.mp4` (1080p, 4K) y secuencias TIFF/PNG con previsualización interactiva fotograma a fotograma en el Apilador.

### Modificado
* **Salto de Versión:**
  - Actualización a **v0.8.5** en `gui/main_window.py`, `gui/tab_settings.py`, `locales/es.json` y `locales/en.json`.
  - Actualización del estado de tareas en `ROADMAP.md` marcando P7 y P10 como completados.
  - Actualización del manual en `MANUAL_DE_USUARIO.md` con la guía de uso de la Deconvolución Óptica.

## [0.8.4] - 2026-10-16

### Añadido
* **Control Rápido y Ergonomía de Superposición de Máscara de Suelo:**
  - **Botón `👁️ Ver Máscara` en la Barra Superior:** Ubicado directamente en la barra de herramientas del lienzo del Revelador junto a `🧠 Máscara IA` y `🖌️ Máscara Suelo (M)`, permitiendo encender o apagar la superposición coloreada de cielo/suelo en cualquier momento sin tener que abrir la herramienta secundaria de trazado.
  - **Respuesta Visual Dinámica de Alta Visibilidad:** Indicador de estado con cambio dinámico de color: Verde activo (`#2e7d32` / `#81c784`) cuando la máscara se está proyectando en pantalla (`👁️ Máscara Visible`), y tono oscuro/gris cuando está oculta (`👁️ Ver Máscara`), sincronizado en tiempo real con el botón `👁️ Ver` de la barra horizontal.
  - **Ocultación Automática de Trazos al Generar:** Al calcular la máscara guiada por semillas (`✨ Generar`), los trazos de pincel rojo/verde se ocultan automáticamente para mostrar de forma nítida la máscara continua refinada, y el badge de la Sección 8 pasa a indicar el origen exacto (`● Suelo (Trazos)`, `● Suelo (IA)`, etc.).
* **Pipeta Muestreadora Interactiva para Máscaras de Rango de Color (HSV):**
  - **Botón `🎯 Muestrear Color en Imagen` en Gestor de Capas:** Disponible en cualquier capa de ajuste de tipo Color (`MASK_TYPE_COLOR`).
  - **Muestreo Cromático Directo en Lienzo:** Permite hacer clic sobre cualquier zona visible de la toma (nebulosa H-Alfa, OIII, contaminación de vapor de sodio, airglow, etc.) para calcular de forma instantánea el Matiz (Hue 0°–360°) y la saturación mínima a partir de los píxeles reales mostrados.
  - **Activación Inmediata de Previsualización:** Al muestrear el color, se activa de inmediato el modo de previsualización en rubí translúcido para evaluar visualmente las áreas capturadas por la máscara.
* **Filtro Difusor Digital y Realce de Constelaciones (Star Mist Filter) [P1]:**
  - **Aislamiento Selectivo y Morfológico de Estrellas (`core/star_diffusion.py`):** Detección selectiva de picos estelares prominentes (magnitudes 1ª a 4ª) mediante análisis Top-Hat en imágenes compuestas o acoplamiento directo sobre la capa de estrellas desacoplada de StarNet++.
  - **Protección de Estrellas Débiles de Fondo:** Las millones de estrellas tenues del fondo cósmico quedan protegidas mediante una curva de umbralización suave Hermite (*smoothstep*), preservando su puntualidad y nitidez sin inflarse ni generar niebla difusa en el cielo oscuro.
  - **Recuperación Cromática Espectral (Spectral Color Recovery):** Extracción del matiz (*hue*) y saturación cromática real desde la periferia no saturada del disco de Airy estelar (clases espectrales O, B, A, F, G, K, M), infundiendo halos ricos y coloridos (el naranja cálido de Betelgeuse/Antares, el azul de Rigel/Vega).
  - **Dispersión Óptica Multi-Escala:** Modelo analítico de doble dispersión gaussiana continua con caída natural de luz difusa y semilla elíptica de micro-difracción.
  - **Modos de Fusión No Destructivos:** Soporte para *Trama (Screen - Velo Etéreo)*, *Luz Suave (Soft Light - Aterciopelado)* y *Aditivo (Additive - Luminoso)*.
  - **Protección de Paisaje Terrestre:** Integración con la máscara de cielo para anular la propagación de halos hacia el relieve, árboles o arquitectura.
  - **Integración UI Contextual y Exportación:**
    - Panel dedicado en la capa **⭐ Estrellas** del Gestor de Capas y en el revelador con controles de *Intensidad*, *Radio*, *Umbral*, *Color Espectral* y *Modo de Fusión*.
    - Integración en el pipeline principal, previsualización en vivo, histórico Deshacer/Rehacer (Ctrl+Z / Ctrl+Y) y exportación de capas nativas en PSD.
* **Manual de Usuario Completo (`MANUAL_DE_USUARIO.md`):**
  - Documento exhaustivo en español explicando de manera accesible y visual cada módulo de AstroLoom (Apilador, Revelador, Startrails, Eclipses, Gestor de Capas).
  - Guía detallada slider por slider de todos los controles del módulo Revelador (estirado MTF/GHS, curvas, StarNet, texturas de polvo, Orton, polución lumínica, balance de blancos, máscaras IA, exportación PSD).
* **Efecto Orton Astronómico y Glow de Polvo Galáctico [P6]:**
  - Resplandor etéreo y suave enfocado selectivamente en nubes moleculares y bandas galácticas sin oscurecer estrellas.
* **Reducción Paramétrica 2D de Contaminación Lumínica Terrestre (Domo Asimétrico) [P5]:**
  - Sustracción de cúpulas lumínicas urbanas en el horizonte mediante modelo elíptico 2D con ajuste de centro, anchura, altura y tinte de vapor de sodio.
* **Estirado Hiperbólico Generalizado (GHS) [P2]:**
  - Transformación hiperbólica con punto de simetría (SP), factor de estirado (D) y protección de núcleos estelares (HP) con modos de Luminancia y RGB enlazado.

### Modificado
* **Salto de Versión:**
  - Actualización a **v0.8.4** en `gui/main_window.py`, `gui/tab_settings.py`, `locales/es.json` y `locales/en.json`.

## [0.8.3] - 2026-10-16

### Añadido
* **Detección Automática de Suelo y Horizonte con IA Ligera (1-Click Sky/Ground) [P8]:**
  - **Inferencia Local con Red Neuronal Profunda (`core/ai_horizon.py`):** Integración del modelo U²-Net en ONNX Runtime (`skyseg.onnx`) para segmentación semántica automática de cielo y suelo en menos de 1 segundo en CPU.
  - **Refinado Subpíxel mediante Filtro Guiado (Guided Filter):** Algoritmo de acoplamiento de bordes de alta fidelidad que proyecta la máscara probabilística sobre la luminancia nativa de la toma, preservando ramas finas, hojas, postes, antenas y contornos de rocas sin halos ni transiciones duras.
  - **Descarga Asistida e Interactiva con Diálogo Modal:** Si el modelo `.onnx` no está presente en la carpeta `models/`, la aplicación ofrece descargarlo automáticamente desde Hugging Face con barra de progreso porcentual y lectura en MB (`X.X / 167.8 MB`), asegurando descargas atómicas libres de archivos corruptos (`.tmp`).
  - **Motor de Resiliencia / Fallback Algorítmico Matemático:** Fallback instantáneo (0.01 s) basado en supresión morfológica estelar y gradiente vertical Otsu adaptativo, garantizando funcionalidad completa incluso sin conexión a internet en el campo.
  - **Integración UI en Apilador y Revelador:**
    - Botón destacado en Sección 5 del Apilador: `[ 🧠 Auto-Detectar Suelo (IA 1-Click) ]`.
    - Opción integrada en la barra horizontal del Revelador: `Cargar Máscara... -> 🧠 Auto-Detectar Suelo con IA (1-Click)`.
    - Totalmente compatible con retoque manual por pinceles (`[ ✏️ Refinar con Trazos ]`).
* **Tratamiento Anti-Ghosting de Árboles en Horizonte (Min-Horizon Boundary) [P3]:**
  - **Erradicación de Árboles Fantasma (`core/stacking.py`):** Algoritmo de proyección percentil inferior circunscrito exclusivamente a una banda de seguridad perimetral dilatada alrededor del contorno de la máscara de suelo.
  - Evita la fuga de estrellas en rotación a través de las ramas y el follaje estático durante el apilado dual (cielo móvil + suelo fijo).
  - **Controles Paramétricos en el Apilador:** Casilla activable con radio de frontera configurable (`spin_ag_radius`, 5 a 50 px) y selector de sensibilidad de follaje (*Conservadora*, *Equilibrada*, *Agresiva*).
* **Cribado Previo Inteligente de Tomas y Calidad Estelar (Frame Culling) [P4]:**
  - **Inspección Óptica Automatizada en Paralelo (`core/frame_culling.py`):** Análisis previo multihilo que mide FWHM (nitidez de foco), excentricidad estelar (alargamiento por viento o deriva) y censo de estrellas (paso de nubes o niebla).
  - **Calibración Estratificada para Grandes Angulares:** Discriminación matemática entre el centro óptico (eje principal de la lente) y la periferia/esquinas (afectadas naturalmente por aberración de coma y astigmatismo), evitando descartes falsos en focales de 14mm-24mm.
  - **Perfiles de Tolerancia Adaptativos:** Selector en la barra de herramientas con modos *Gran Angular (Tolerante)*, *Equilibrado (Recomendado)* y *Exigente (Foco Crítico)*.
  - **Badges de Puntuación Visual en Vivo:** Puntuación porcentual alineada en columna para cada archivo (`🟢 96%`, `🟡 82%`, `🔴 32% Movida` / `🔴 15% Nubes`) con ficha técnica en tooltip y botón de auto-descarte instantáneo (`⚡ Auto-Descartar`).

### Corregido
* **Alineación 1:1 de Capas y Corrección de Residuo Estelar en Zoom del Revelador:**
  - Corrección de distorsión y desplazamiento relativo en la capa de estrellas y suelo al activar el zoom al 100% en `gui/tab_developer.py` mediante recorte síncrono de coordenadas normalizadas (`crop_rect`) en `core/mask_layers.py`.
* **Ergonomía de la Barra de Herramientas de Cribado en el Apilador:**
  - Reorganización en dos filas compactas y balanceadas que erradica el scrollbar horizontal forzado en el panel izquierdo.
* **Restauración de Visibilidad y Alineación de Puntuaciones de Tomas:**
  - Corrección de visibilidad de `lbl_quality` en `FileListRow.set_quality_result()` y alineación directa tras el checkbox para un listado limpio y legible.

### Modificado
* **Salto de Versión:**
  - Actualización a **v0.8.3** en `gui/main_window.py`, `gui/tab_settings.py`, `locales/es.json` y `locales/en.json`.
  - Inclusión de dependencia `onnxruntime>=1.16.0` en `requirements.txt`.

## [0.8.2] - 2026-10-15

### Añadido
* **Gestor Avanzado de Capas y Máscaras de Ajuste Local:**
  - **Capas Especiales de Imagen:** Integración de capas dedicadas para *Fondo Base*, *Fondo Starless (Nebular)*, *Estrellas* y *Suelo Terrestre*.
  - **Orden Natural de la Pila (Bottom-Up):** Las capas y máscaras de ajuste afectan al contenido subyacente según su posición física en la lista, eliminando la ambigüedad del antiguo selector de ámbito.
  - **Desacoplamiento Estricto de Parámetros:** La intensidad y densidad de estrellas (StarNet) opera como un control estelar independiente sin alterar la opacidad de la capa ni viceversa.
  - **Paneles de Ajuste Contextuales Dedicados:**
    - Al seleccionar la capa **Suelo**, se despliegan exclusivamente sus controles tonales (sombras, exposición, contraste, punto negro).
    - Al seleccionar la capa **Estrellas**, se muestran los controles dedicados de reducción, presencia estelar y realce de color.
    - Al seleccionar la capa **Fondo Starless**, se muestran los controles de claridad, dehaze y realce nebular.
    - Para capas estándar (Pincel, Rango Luma/Color), se activan los controles locales de exposición, contraste, altas luces, sombras, saturación y balance de blancos local.
  - **Identidad Cromática Temática:** Títulos de cabecera y bordes perimetrales con colores distintivos según el tipo de capa (Verde Esmeralda para Suelo, Púrpura Cósmico para Starless, Oro Estelar para Estrellas, Rojo Carmesí para Pincel, Amarillo para Luma, Cian para Color HSV y Ámbar para Fondo Base).
  - **Visibilidad Interactiva y Memoria de Herramienta:**
    - Icono de ojo interactivo (`👁️`) en cada fila de capa para alternar la visibilidad de forma inmediata.
    - Memoria persistente de radio y opacidad/flujo del pincel durante la sesión.
    - Supresión de auto-activación del overlay rojo de máscara al seleccionar o alternar capas de pincel.
  - **Carga Directa de Máscaras en Barra Horizontal:**
    - Incorporado el botón **`📂 Cargar Máscara...`** con detección inteligente en memoria de la segmentación cielo/suelo generada en el Apilador o Circumpolares, y selector de archivos en disco (PNG 16-bit, TIFF, FITS) con remuestreo automático a la resolución del lienzo.
  - **Integración Fluida con StarNet++ AI:**
    - Auto-despliegue de la Sección 9 y scroll automático garantizando visibilidad inmediata de las capas separadas al iniciar y al completar la inferencia con IA.
    - Reorganización limpia de las Secciones 5 y 8 mediante tarjetas explicativas y botones de salto directo a la Sección 9.
* **Motor de Internacionalización (i18n) Multilingüe en Tiempo Real:**
  - Motor modular basado en diccionarios JSON en `locales/` (`es.json`, `en.json`) gestionado por `core/i18n.py`.
  - Selector de idioma en tiempo real en la barra de estado inferior (`🌐 ES / EN`) con persistencia en `config.json` y traducción reactiva de toda la interfaz.
* **Rediseño del Revelador con Acordeón Plegable Inteligente:**
  - 9 secciones colapsables e interactivas (`CollapsibleSection`) que optimizan el espacio vertical y la ergonomía de trabajo.
* **Sistema de Diseño Global "Cosmic Dark Pro" y Unificación Visual Integral:**
  - Creación del subsistema centralizado de diseño en [`gui/theme.py`](file:///D:/software/AstroLoom/gui/theme.py) con paleta de colores coherente y contrastada para astrofotografía:
    - Fondos escalonados: Fondo ventana (`#0b0d14`), Paneles laterales (`#12141e`), Tarjetas y Grupos (`#171a26`), Controles de entrada (`#0d0f17`), Consola de logs (`#08090f`).
    - Bordes refinados con estados interactivos: Base (`#232738`), Hover (`#3a415a`), Foco (`#00bcd4`), Activo (`#00e5ff`).
    - Jerarquía tipográfica consistente y legible (`#eceff4` primario, `#90a4ae` secundario, `#546e7a` atenuado).
    - Botones de acción unificados con retroalimentación visual táctil (`STYLE_RUN_IDLE`, `STYLE_RUN_ACTIVE`, `STYLE_RUN_CANCELLING`, `STYLE_TRANSFER_BTN`).
  - Unificación visual y eliminación de estilos fragmentados en los 7 módulos del sistema (Apilador, Revelador, Eclipses HDR, Eclipses Collage, Startrails, Panorámicas y Ajustes).
  - Navegación superior moderna (`QTabBar`) con resaltado de pestaña activa mediante barra inferior cian brillante (`#00e5ff`).
* **Barra de Estado Interactiva y Monitor de Hardware en Tiempo Real:**
  - Indicador permanente del motor y versión activa (`⚡ AstroLoom Engine v0.8.2`).
  - Monitor dinámico de memoria RAM del sistema con lectura porcentual y en gigabytes (`🧠 RAM: XX% (XX.X / XX.X GB)`) actualizado cada 2.5 segundos mediante `psutil`.
* **Gestor de Presets y Estilos de Revelado Astronómico (Developer Presets Manager):**
  - **Subsistema Paramétrico Centralizado ([`core/developer_presets.py`](file:///D:/software/AstroLoom/core/developer_presets.py)):**
    - Modelo de datos serializable en JSON con soporte de metadatos y 8 presets de fábrica calibrados para astrofotografía.
  - **Protección del Estirado Tonal Nativo (Histograma Protegido):**
    - El estirado MTF y el Punto Negro (`bp_val` y `mtf_val`) quedan estrictamente protegidos para preservar la calibración lumínica única del sensor.
  - **Aplicación Granular / Selectiva por Ámbitos:** Modos Todo, Solo Color/WB, Solo Estrellas/Filtros y Solo Contraste/Suelo.
  - **Diálogos de Gestión e Interfaz ([`gui/dialog_presets.py`](file:///D:/software/AstroLoom/gui/dialog_presets.py)):** Panel en cabecera del Revelador, diálogo para guardar presets y administrador completo con búsqueda y categorías.

### Modificado
* **Actualización de Versión:**
  - Salto de versión a **v0.8.2** en `gui/main_window.py`, `gui/tab_settings.py` y diccionarios de internacionalización (`locales/es.json` y `locales/en.json`).

## [0.8.1] - 2026-10-15

### Añadido
* **Herramienta Interactiva de Recorte y Nivelación de Horizonte (Crop & Leveling Tool):**
  - Incorporada en el **Revelador / Editor** una herramienta de recorte profesional accesible con el botón de la barra superior `[ ✂️ Recortar (C) ]` o el atajo global de teclado `C`.
  - **Lienzo Interactivo con 8 Tiradores y Guías de Composición:**
    - Tiradores en las 4 esquinas (soportes en ángulo tipo "L") y 4 barras centrales en los bordes con cursores contextuales dinámicos.
    - Desplazamiento del marco completo arrastrando su interior o creación de nuevos encuadres haciendo clic y arrastrando fuera.
    - Superposición de zona descartada oscurecida con máscara semitransparente de alto contraste y borde perimetral dual.
    - Guías de composición integradas: *Regla de Tercios* y *Cuadrícula 6×6* con líneas semitransparentes.
    - Píldora flotante en el lienzo con lectura en tiempo real de la resolución resultante en píxeles nativos del sensor (`px_w × px_h`) y ángulo de inclinación.
  - **Relaciones de Aspecto Fijas y Asistente de Proporciones:**
    - Presets integrados: *Libre*, *Original*, *1:1 (Cuadrado)*, *16:9 (Panorámico)*, *3:2 (Fotografía)*, *4:3 (Estándar)*, *5:4 (Gran Formato)*, *2:1 (Panorámico)*, *9:16 (Vertical)*, *2:3 (Vertical 35mm)* y *4:5 (Vertical IG)*.
    - Botón `[ ⇄ Invertir (X) ]` (y atajo de teclado `X`) para alternar instantáneamente la orientación horizontal/vertical de la proporción elegida o del marco libre.
  - **Nivelación de Horizonte en Tiempo Real:**
    - Control deslizante de rotación de $-45.0^\circ$ a $+45.0^\circ$ (en pasos de $0.1^\circ$) con botón de restablecimiento rápido a `0°`.
    - Rotación en vivo en el lienzo en tiempo real a 60 FPS mediante transformaciones GPU/QPainter con la retícula de recorte horizontal fija para alinear cordilleras, horizontes marinos o el arco galáctico.
  - **Corte y Transformación a 32-bit de Alta Precisión:**
    - Rotación y recorte en espacio nativo de 32-bit float (`cv2.INTER_LANCZOS4` y `BORDER_REFLECT`) para evitar degradación de señal, pérdidas de detalle o marcos negros en bordes.
    - Si existen capas separadas de StarNet (`image_starless`, `image_stars`) o máscaras activas (`current_mask`), el recorte y rotación se aplican con congruencia milimétrica idéntica sobre todas ellas para preservar la alineación subpíxel.
  - **Integración No Destructiva con Deshacer / Rehacer (Undo / Redo):**
    - Aplicación de recorte mediante botón `[ ✅ Aplicar Recorte ]`, tecla `Intro / Return` o doble clic directo dentro del marco de recorte.
    - Cancelación sin cambios con `[ ❌ Cancelar ]` o tecla `Escape`.
    - Integrado con la pila de 50 pasos de historial (`Ctrl+Z` / `Ctrl+Y`), permitiendo restaurar la toma sin recortar en cualquier momento sin pérdida de datos.
* **Ampliación del Rango de Balance de Blancos (Temperatura y Tinte):**
  - Rango cuadruplicado de $\pm 0.250$ a $\pm 1.000$ (en 2000 pasos de $0.001$) en `slider_temp` y `slider_tint`.
  - Cuadros de entrada numérica directa (`QDoubleSpinBox`) con 3 decimales (`spin_temp` y `spin_tint`) para introducir valores exactos con el teclado o variar con las flechas paso a paso, sincronizados bidireccionalmente con los deslizadores y el historial de Deshacer/Rehacer (`editingFinished`).
  - Capacidad analítica para neutralizar dominantes cromáticas severas de polución lumínica (lámparas de vapor de sodio a baja/alta presión) o intensas emisiones de *airglow* verde/rojo en cielos oscuros.
  - Soporte de doble clic en las etiquetas de título para restablecimiento instantáneo a neutro (`0.000`).
  - Sincronización completa con la Pipeta de Balance de Blancos (`W`) adaptada al nuevo rango ensanchado.

### Modificado
* **Actualización de Versión:**
  - Salto de versión a **v0.8.1** en `gui/main_window.py` y en la tarjeta de versión de `gui/tab_settings.py`.
* **Hoja de Ruta (`README.md`):**
  - Incorporadas nuevas metas prioritarias: Rediseño y Unificación Visual (`gui/theme.py`), Histograma RGB en vivo, Sistema de Preajustes (.astropreset), Máscaras de Luminancia y Rango de Color, Anti-parpadeo (Deflicker) y Monitor de RAM/GPU en barra de estado.

## [0.8.0] - 2026-10-14

### Añadido
* **Evolución y Renombrado Oficial a AstroLoom:**
  - El proyecto evoluciona formalmente de *Apilator* a **AstroLoom** para reflejar su condición de suite completa y estación de trabajo integral de astrofotografía y paisaje nocturno (apilado con calibración rigurosa, revelador lineal no destructivo a 32-bit con IA, mosaicos panorámicos, circumpolares y secuencias de eclipses).
* **Nuevo Módulo Dedicado de Composición Panorámica y Mosaicos Nocturnos (Nightscape Stitcher):**
  - Incorporada la nueva pestaña de primer nivel **"6. Panorámicas (Mosaicos)"** en la ventana principal (`gui/tab_panorama.py` y `core/panorama.py`).
  - Desplazamiento armónico de la pestaña de Configuración a posición 7 (*1. Apilador*, *2. Revelador*, *3. Eclipses HDR*, *4. Eclipses Collage*, *5. Trazas de Estrellas*, *6. Panorámicas*, *7. Configuración*).
* **Soporte Nativo Multifila (Multi-Row 2D):**
  - **Modo Automático 2D por Grafo de Conectividad:** Descubrimiento autónomo de solapamientos 2D tanto horizontales como verticales mediante emparejamiento bidireccional SIFT y estimación robusta de homografías RANSAC.
  - **Asistente de Cuadrícula Regular $M \times N$:** Soporte opcional para definir filas y columnas con asignación de teselas para secuencias guiadas con rótula graduada.
* **Algoritmos Avanzados Especializados para Paisaje Nocturno:**
  - **Pre-realce Astro:** Aplicación de CLAHE y ecualización adaptativa sobre una copia en escala de grises para detectar miles de puntos clave fiables en terrenos en sombra profunda y estrellas débiles.
  - **Proyecciones Cartográficas:** Cilíndrica (para grandes panoramas horizontales), Esférica (para coberturas de 360° y gran angular) y Plana / Rectilínea (para mosaicos con teleobjetivo).
  - **Alineación del Eje de Trípode Normalizada:** Estimación global del vector normal al plano de barrido óptico entre tomas adyacentes para alinearlo con el eje vertical $Y$ del warper esférico/cilíndrico, eliminando singularidades polares, deformaciones en arco y ondulaciones en barridos verticales (portrait) y centrando el panel medio en el meridiano cero.
  - **Fusión Híbrida Dual-Zone Tree-Aware Blending (Cielo Continuo + Suelo Óptimo DpSeamFinder):**
    - Erradicación del 100% de árboles fantasma (*ghost trees*) y sombras residuales en el terreno causados por paralaje entre elementos cercanos (árboles a 20-50m) y estrellas en el infinito ($d=\infty$) en rótulas no nodales.
    - Dominio del cielo integrado mediante mapa de distancias cuártico ($dist^4$) para transiciones suaves y continuas de gradientes, estrellas y airglow.
    - Dominio terrestre detectado morfológicamente mediante conectividad a la base y cosido mediante corte óptimo (`cv2.detail_DpSeamFinder` o máxima proximidad al centro como fallback), conservando la nitidez de ramas y copas sin dobles siluetas ni promedios traslúcidos.
    - Transición suave (*feathering*) entre ambas zonas con dilatación y desenfoque gaussiano.
  - **Compensación Óptica de Viñeteo y Ganancia:** Modelo radial fotométrico cuadrático que homogeneiza la caída de luz en los bordes de cada panel antes del alabeo, homogeneizando el fondo del cielo estrellado.
  - **Fusión Multibanda Laplaciana (Laplacian Multi-Band Blending):** Pirámide multiescala configurable (2 a 7 niveles) con mapas de distancia ponderada, asegurando transiciones continuas sin saltos en el cielo nocturno y preservando estrellas puntuales nítidas.
  - **Fusión en Streaming $O(1)$ con Warper 3D:** Procesamiento panel a panel de bajo consumo de memoria RAM ($O(1)$) con recolección de basura periódica (`gc.collect()`), posibilitando la composición de panorámicas de decenas de tomas en alta resolución sin agotar la memoria.
  - **Auto-Recorte de Bordes Irregulares con Margen de Erosión Morfológica:** Algoritmo $O(H \times W)$ de Rectángulo Máximo Inscrito con erosión morfológica perimetral de seguridad para eliminar al 100% los bordes negros irregulares y muescas de curvatura esférica.
* **Lienzo Interactivo de Alta Precisión y Exportación Completa:**
  - Lienzo acelerado con zoom dinámico suave centrado en cursor, paneo por arrastre, botón 100% y conmutador `[ ✂️ Ver Recorte ]`.
  - Exportación en TIFF de 16-bit y 32-bit float con perfiles ICC incrustados y botón directo `[ ➡️ Enviar Panorámica al Revelador / Editor ]`.
  - Guardado y carga de sesiones de proyecto panorámicas (`.panosess`).

### Modificado
* **Actualización de Versión:**
  - Salto de versión a **v0.8.0** en `gui/main_window.py` y en la tarjeta de versión de `gui/tab_settings.py`.
* **Hoja de Ruta (`README.md`):**
  - Marcado como completado: `[x] Módulo de composición panorámica para mosaicos nocturnos (Nightscape Panorama Stitcher)`.
  - Incorporadas nuevas tareas pendientes: Herramienta interactiva de Recorte (Crop) en Revelador/Editor y ampliación del rango de ajuste de Balance de Blancos (Temperatura y Tinte).

## [0.7.1] - 2026-10-14

### Añadido
* **Detección Automática de Fenómenos de Contacto (Anillo de Diamante y Perlas de Baily):**
  - Motor de análisis fotométrico angular de 360° en torno al limbo lunar (`classify_contact_phenomenon` en `core/eclipse_collage.py`).
  - Discrimina automáticamente y clasifica:
    - 💎 **Anillo de Diamante (Diamond Ring)** en C2 (ingreso) o C3 (egreso): destello fotosférico ultrabrillante concentrado en un arco angular estrecho ($\le 65^\circ$).
    - 📿 **Perlas de Baily (Baily's Beads)** en C2 o C3: múltiples cuentas luminosas discontinuas que emergen a través de los valles del relieve lunar.
    - **Totalidad plena** y **Fases parciales** con cálculo de porcentaje de ocultación.
  - Nueva columna interactiva **"Fase Detectada"** en la tabla de cribado con tipografía cromática y badges destacados (celeste, oro, púrpura).
* **Recomendación Inteligente de Contactos y Fases Clave:**
  - Enriquecimiento del recomendador (`recommend_key_frames`) con slots dedicados y búsqueda prioritaria de los mejores fenómenos de contacto en C2 y C3.
  - Ponderación fotométrica que prioriza exposiciones balanceadas donde la corona y el limbo son visibles conjuntamente (0.003s a 0.05s) frente a subexposiciones extremas, descartando tomas trepidadas.
* **Selector Nativo de Color de Fondo de Lienzo en la GUI:**
  - Nuevo control en la Sección 3 de maquetación (`gui/tab_eclipse_collage.py`) con selector de presets (*Negro Espacio*, *Rojo Realce*, *Gris Carbón*, *Blanco Editorial*) y botón para paleta personalizada (`QColorDialog`).
  - Marcas horarias EXIF con cálculo de luminancia y contraste adaptativo automático (blanco sobre fondos oscuros, carbón sobre fondos claros).
  - Integración completa del color en previsualización, exportación plana TIFF/JPG, capa de fondo en PSD de 16-bit y sesiones `.ecollage`.

### Modificado
* **Unificación Proporcional de Tiles y Medallones Circulares:**
  - Eliminado el multiplicador oculto `* 1.45` en `crop_margin_factor`, garantizando que con `Escala Totalidad / Centro = 1.00x (+0%)` todos los medallones circulares mantengan un diámetro idéntico a lo largo de toda la línea de tiempo sin saltos visuales.
  - Escalado armónico y predecible de las fases centrales cuando el usuario incrementa la escala de totalidad.
* **Actualización de Versión:**
  - Salto de versión a **v0.7.1** en la ventana principal (`gui/main_window.py`) y en la insignia de versión del panel de configuración (`gui/tab_settings.py`).
* **Actualización de Hoja de Ruta (`README.md`):**
  - Marcado como completado: `[x] Detección y recomendación automática de fenómenos singulares de contacto: Perlas de Baily y Anillo de Diamante (Diamond Ring)`.

### Corregido
* **Robustez de Centrado frente a Destellos Potentes:**
  - Inmunidad de centrado subpíxel (`optimize_center_circular_flux` en `core/eclipse.py`) frente a resplandores potentes del anillo de diamante que desplazaban el centro hacia la fotosfera sobreexpuesta.
  - Incorporación de anclaje a trayectoria temporal (`expected_center`) en la segunda pasada de refinamiento.
  - Eliminación definitiva de excepciones por dimensiones negativas en recortes (`negative dimensions are not allowed`) en archivos RAW.

## [0.7.0] - 2026-10-14


### Añadido
* **Pestaña Dedicada "4. Eclipses (Collage)" en la Ventana Principal:**
  - Promoción del Diseñador de Secuencia y Collage de Eclipses a pestaña de primer nivel (`EclipseCollageTab` en `gui/tab_eclipse_collage.py`), separando con total claridad el flujo de trabajo de composición temporal del flujo de procesado HDR de corona/limbo.
  - Reorganización armónica de la barra principal en 6 pestañas nativas: *1. Apilador*, *2. Revelador*, *3. Eclipses (HDR)*, *4. Eclipses (Collage)*, *5. Trazas de Estrellas* y *6. Configuración*.
  - Enlace bidireccional entre módulos: botón `[ 🎨 Ir a Pestaña 4: Collage de Eclipses ➡️ ]` en la pestaña de Eclipses HDR para transferir la serie de fotos en un clic, y botón `[ ➡️ Enviar Collage al Revelador / Editor ]` en la pestaña de Collage para continuar el ajuste tonal en el Revelador.
  - Compatibilidad total hacia atrás mantenida en `gui/dialog_eclipse_collage.py`.

### Modificado
* **Actualización de Versión:**
  - Salto de versión a **v0.7.0** en la ventana principal (`gui/main_window.py`) y en la insignia de versión del panel de configuración (`gui/tab_settings.py`), consolidando la nueva arquitectura de 6 pestañas.

## [0.6.9] - 2026-10-14

### Añadido
* **Historial No Destructivo Deshacer / Rehacer (Undo / Redo) en el Revelador:**
  - Sistema de captura paramétrica ultraligero con capacidad de hasta **50 pasos** (`MAX_UNDO_STEPS = 50`).
  - Almacena diccionarios con el estado numérico exacto de los 19 deslizadores, spinboxes de punto negro y MTF, capa activa y nodos de control de las curvas tonales (`CurveWidget`), consumiendo menos de 1 KB por paso (< 50 KB en total para los 50 pasos frente a decenas de GB si se duplicasen las matrices de imagen).
  - Nuevos botones dedicados en la barra superior de herramientas del lienzo: `[ ↺ Deshacer ]` y `[ ↻ Rehacer ]`, con gestión dinámica de activación/desactivación visual (`:disabled`) acorde al tema oscuro.
  - Atajos de teclado universales: **`Ctrl + Z`** para deshacer, y **`Ctrl + Y`** o **`Ctrl + Shift + Z`** para rehacer.
  - Temporizador de desparasitado inteligente (*debounce* de 500 ms) para desplazamientos continuos de la rueda del ratón o teclas de flecha, evitando saturar la pila de historial.
  - Señal dedicada `curveCommitted` emitida al soltar nodos de control o restablecer curvas tonales.
  - Restauración atómica con bloqueo temporal de señales (`blockSignals(True)`) para prevenir disparos en cascada y actualizar la previsualización en una sola pasada.
* **Plantilla de Configuración Base Universal (`config.default.json`):**
  - Incorporado fichero base con rutas relativas limpias y seguras para primeras instalaciones o despliegues portables.

### Modificado
* **Conversión Cromática Rigurosa en Exportación TIFF con Perfiles ICC:**
  - Implementado motor de transformación de coordenadas de color (`convert_colorspace`) con adaptación cromática lineal von Kries / Bradford (CIE D65 a CIE D50) para sRGB, Adobe RGB (1998) y ProPhoto RGB (ROMM RGB).
  - Linearización exacta y re-gamma para cada espacio de color estándar, acelerado mediante tablas de consulta (LUT) vectorizadas de 16 y 8 bits.
  - Integrado en `save_tiff_with_icc` tanto en el Revelador como en el Apilador, garantizando que los datos de píxeles coincidan exactamente con el perfil ICC embebido (Tag 34675), eliminando la desaturación o virajes tonales al abrir las imágenes en editores externos o visores calibrados.
* **Actualización de Versión:**
  - Incremento general a **v0.6.9** en la ventana principal (`gui/main_window.py`) y en la insignia de versión del panel de configuración (`gui/tab_settings.py`).

### Corregido
* **Arranque Robusto y Auto-reparación de Rutas de Espacio de Trabajo:**
  - Prevenido fallo crítico en el arranque (`FileNotFoundError: [WinError 3] El sistema no puede encontrar la ruta especificada`) al cargar configuraciones con rutas o unidades de disco no existentes en el equipo local.
  - Implementada función de validación y resolución automática (`_validate_and_resolve_dir`) con respaldo transparente hacia rutas locales válidas del usuario (`APP_ROOT` y `~/Apilator`).
* **Depuración Visual en el Módulo de Trazas de Estrellas (Startrails):**
  - Retirada la tarjeta de funciones en desarrollo de la interfaz de usuario en `gui/tab_startrails.py` para mantener un diseño limpio, profesional y consistente con el resto de módulos.

## [0.6.8] - 2026-10-13

### Añadido
* **Aceleración Multihilo y Modo Rápido en el Diseñador de Collages de Eclipses:**
  - Paralelización completa del cribado y análisis en lote (`batch_analyze_eclipse_series`) mediante `ThreadPoolExecutor`, liberando el GIL de Python y aprovechando todos los núcleos de CPU del equipo (hasta 16 hilos en CPUs de 16 núcleos).
  - Nuevo selector de rendimiento en la interfaz: `⚡ Modo Rápido (Half-size RAW 4x)` (binning 2×2 directo en hardware con LibRaw, acelerando el cribado hasta 8.7×) vs `🎯 Modo Precisión 1:1 (Full RAW)`.
  - Reescalado geométrico subpíxel automático (`×2.0`) en centros y radios, garantizando precisión absoluta al recortar tiles sobre las tomas en alta resolución.
  - Selector numérico de hilos concurrentes (`QSpinBox`) configurable por el usuario y botón interactivo de cancelación (`⏹️ Cancelar Análisis`).
* **Generación Acelerada de Composición y Sistema de Caché de Tiles:**
  - Paralelización multihilo de `compute_collage_layout` para la extracción afín (Lanczos4) y desvanecimiento suave de cada fase.
  - Modo `fast_preview` para renderizado interactivo de la composición en pantalla en menos de 0.70 s (11× más rápido que la versión secuencial de 7.33 s).
  - Sistema de caché en memoria (`_tile_cache`): remaquetado instantáneo a 60 fps (en **0.07 ms**) al cambiar parámetros espaciales (espaciado / gap, marcas horarias o modalidad de diseño) sin accesos redundantes a disco.
* **Persistencia Integral de Sesiones de Collage (`.ecollage`):**
  - Nuevas opciones `[ 📂 Abrir Sesión... ]` y `[ 💾 Guardar Sesión... ]` con serialización estructurada JSON (`.ecollage`).
  - Almacena y recupera instantáneamente (< 1 s) todos los metadatos de análisis (centros, radios, nitidez, trepidación, ocultación, fase), selecciones de fotogramas y ajustes finos de composición (layout, espaciado, escala de totalidad, margen, marcas EXIF, modo rápido y número de hilos).
* **Visor Interactivo con Zoom y Paneo (`CollageInteractiveCanvas`):**
  - Navegación fluida en el lienzo de previsualización con zoom dinámico centrado en la posición del ratón ($0.05\times$ a $8.0\times$) y paneo interactivo por arrastre.
  - Barra de herramientas con botones de zoom (`🔍 -`, `100%`, `🔍 +`, `1:1` nativo y `⛶ Ajustar` al lienzo / doble clic).
* **Nueva Modalidad de Maquetación "◇ Escala Romboide / Progresiva (`<>`)":**
  - Distribución espacial armónica basada en un taper cosenoidal suave: fase central ampliada (totalidad/pico, ej. 1.40×) y reducción gradual hacia los extremos ($0.60\times$ a $0.80\times$), todos perfectamente anclados al eje de simetría horizontal.
* **Capa Independiente de Marcas Horarias en PSD de 16 bits:**
  - Exportación PSD que añade una capa transparente no destructiva `"Marcas Horarias EXIF"` con tipografía suavizada.

### Modificado
* **Margen de Recorte Adaptativo y Feathering Suave:**
  - Sustituido el recorte ceñido por un margen adaptativo suave con desvanecimiento circular que preserva íntegramente los rayos de difracción, destellos del anillo de diamante y filamentos de la corona solar en fases profundas ($\ge 85\%$).
* **Controles Numéricos y Desacoplamiento de Deslizadores:**
  - Incorporadas etiquetas numéricas de lectura directa en tiempo real (`px` y `%`) y tooltips explicativos en los deslizadores.
  - Desacoplado el recálculo continuo durante el arrastre, incorporando el botón explícito `[ 🔄 Actualizar Composición / Collage ]` con cursor de espera interactivo (`WaitCursor`).
* **Desbloqueo de Núcleos en la Configuración Global:**
  - `core/config_manager.py` y `gui/tab_settings.py` ahora permiten asignar hasta `os.cpu_count()` núcleos (16 en equipos compatibles), eliminando el tope previo de 4 hilos.
* **Dependencias:**
  - Añadido soporte de exportación PSD multicapa a las dependencias e instrucciones en `README.md`.
* **Actualización de Versión:** Incremento general a **v0.6.8** en la ventana principal (`gui/main_window.py`) y panel de configuración (`gui/tab_settings.py`).

### Corregido
* **Fidelidad y Paridad Cromática Estricta en Previsualización RAW:**
  - Corregida la ausencia de `no_auto_bright=True` y curva `gamma=(2.222, 4.5)` en `_extract_single_tile_item`, erradicando la sobreexposición artificial y el halo ruidoso circular en el cielo oscuro, logrando coincidencia visual al 100% con las exportaciones finales.
* **Manejo de Cierre y Cancelación Limpia:**
  - Implementado `closeEvent` en `EclipseCollageDialog` para interrumpir hilos de trabajo activos de forma segura al cerrar la ventana.

## [0.6.7] - 2026-10-12

### Añadido
* **Soporte Universal de Arrastrar y Soltar (Drag & Drop) en Toda la Aplicación:**
  - Nuevos componentes especializados `DropListWidget` y `DropTableWidget` (`gui/widgets/drop_widgets.py`) con feedback visual interactivo (borde cian `#80d8ff`, resalte luminoso y cursores contextuales).
  - Integrado de forma nativa en todas las listas y módulos de Apilator:
    - **Apilador (Stacker):** listas de tomas Lights, Darks, Flats, Bias y Suelo dedicado.
    - **Trazas de Estrellas (Startrails):** tabla de serie temporal de tomas y lista de Darks térmicos.
    - **Eclipses (Solar / Lunar):** tabla de tomas de bracketing multiexposición.
    - **Lienzo del Revelador (MaskCanvas):** arrastrar y soltar cualquier imagen directamente sobre el lienzo para abrirla y procesarla al instante, con overlay visual de zona de suelta.
  - Soporte inteligente para carpetas completas: exploración recursiva automática de directorios soltados con deduplicación y filtrado por extensiones de astrofotografía compatibles (`.raw`, `.cr2`, `.cr3`, `.nef`, `.arw`, `.dng`, `.fits`, `.fit`, `.tif`, `.tiff`, `.png`, `.jpg`, etc.).
* **Pipeta de Balance de Blancos (Eyedropper) en el Revelador:**
  - Nueva herramienta de calibración cromática interactiva accesible desde la barra superior del lienzo y en la Sección 3 de Balance de Blancos mediante el botón `[ 🧪 Pipeta WB (W) ]` y el atajo de teclado **`W`**.
  - Cursor de mira telescópica de precisión en cruz (`CrossCursor`) con tarjeta flotante en tiempo real que muestra una muestra de color aumentada y los valores RGB normalizados bajo el cursor.
  - Muestreo promediado en ventana $5\times 5$ píxeles para filtrar ruido residual de lectura, píxeles calientes o grano astronómico.
  - Modelo matemático de neutralización analítica exacta: resuelve en forma cerrada los multiplicadores de ganancia inversa $w = 1 / [R, G, B]$ y la fórmula de balance de Apilator ($g_r = 1 + 0.5 T + 0.25 Tint$, $g_g = 1 - 0.5 Tint$, $g_b = 1 - 0.5 T + 0.25 Tint$), calculando con precisión milimétrica los incrementos $\Delta T = g_r - g_b$ y $\Delta Tint = 2(1 - g_g)$ para neutralizar cualquier área gris o fondo neutro seleccionado en un solo clic, sincronizando deslizadores e imagen en tiempo real.
* **Lupa de Inspección Flotante (Floating Magnifier) en el Visor Interactivo:**
  - Herramienta de magnificación local accesible con el botón `[ 🔎 Lupa (Z) ]` en la barra superior del lienzo y mediante el atajo de teclado **`Z`**.
  - Lente circular flotante de radio 95 px que sigue suavemente el cursor del ratón con bisel metálico oscuro y anillo de enfoque cian.
  - Zoom de aumento ajustable interactivamente con la rueda del ratón desde **$1.5\times$ hasta $8.0\times$** (con paso de $0.25\times$), mostrando un indicador dinámico de magnificación (`2.50×`) y retícula central de precisión en pelo de camello.
  - Mapeo geométrico estricto del sensor a pantalla sin distorsión de coordenadas, permitiendo inspeccionar núcleos estelares, bordes de máscaras, ruido de fondo y textura de nebulosas sin perder la visión panorámica general ni alternar el zoom global 1:1.
  - Conmutación con exclusión mutua inteligente frente a la Pipeta WB y compatibilidad con el modo comparador Antes / Después.
* **Curvas Selectivas de Color (Hue vs Sat / Luma vs Sat) en el Revelador:**
  - Nuevo selector de modo en la Sección 2 de Curvas con botones segmentados dedicados:
    - **`[ 📈 Tonos (RGB) ]`**: curva tonal tradicional y estirado no lineal con histograma logarítmico y alertas de recorte de sombras y luces.
    - **`[ 🌈 Tono vs Sat ]`**: curva selectiva de saturación en función del tono angular (Hue vs Saturation). Incorpora franja espectral arcoíris continua (0° a 360°), línea neutra central a $1.0\times$ ($Y = 0.5$) y sincronización circular de extremos de tono rojo ($x=0.0$ y $x=1.0$). Permite saturar selectivamente canales astronómicos clave (como emisión H-alfa de nebulosas o tonos cian de OIII) o neutralizar halos cromáticos residuales.
    - **`[ 💡 Luma vs Sat ]`**: curva selectiva de saturación en función de la luminancia (Luma vs Saturation). Con franja de gradiente de escala de grises y visualización del histograma de brillo de fondo. Permite desaturar de forma suave y controlada las sombras más oscuras ($X \to 0$) erradicando el ruido de crominancia en el fondo del cielo sin desaturar nebulosas brillantes o estrellas.
  - Botones independientes `[ Resetear Curva Activa ]` y `[ Resetear Todas ]`.
  - Integración en el pipeline matemático lineal de exportación de alta precisión de 16 y 32 bits.

### Modificado
* **Actualización de Versión:** Incremento general a **v0.6.7** en la ventana principal (`gui/main_window.py`).

## [0.6.6] - 2026-10-12

### Añadido
* **Modo Comparador "Antes / Después" con Cortina Divisoria (Split-View) en el Revelador:**
  - Cortina interactiva deslizable que divide el lienzo en dos zonas para comparar la imagen original neutra y el procesado activo en tiempo real.
  - Soporte completo para orientación **Vertical** (izquierda: Antes, derecha: Después) y **Horizontal** (arriba: Antes, abajo: Después).
  - Selector de orientación dinámico `[ ⇋ Vertical ]` / `[ ⥯ Horizontal ]` en la barra superior de herramientas del lienzo.
  - Atajos de teclado: **`Y`** para activar/desactivar el comparador y **`Shift + Y`** para conmutar entre orientación horizontal y vertical.
  - Arrastre interactivo con ratón, cursores contextuales según la orientación (`↔` para vertical, `↕` para horizontal), y doble clic para recentrado rápido al 50%.
  - Etiquetas flotantes identificativas `[ ANTES ]` y `[ DESPUÉS ]` adaptadas automáticamente al eje de corte.
* **Barra Superior de Herramientas del Canvas en el Revelador:**
  - Nueva barra superior sobre el lienzo para acceso directo a herramientas visuales críticas sin saturar el panel lateral.
  - Acceso inmediato al aviso de Clipping (`[ 👁️ Clipping (J) ]`), conmutador de división (`[ ◫ Dividir Vista (Y) ]`) y orientación de cortina (`[ ⇋ Vertical / ⥯ Horizontal ]`).
* **Motor de Exportación de Vídeo Time-Lapse (.mp4) en Startrails:**
  - Integración en streaming de memoria dentro del bucle de acumulación (tanto en modo supresión de satélites como directo).
  - Codificación nativa a través de OpenCV `VideoWriter` con códec estándar `mp4v` en formato `.mp4` (reproducible en reproductores estándar, editores de vídeo y navegadores sin requerir librerías DLL adicionales).
  - Cálculo adaptativo de dimensiones con preservación de la relación de aspecto (`compute_target_video_dims`) que garantiza dimensiones pares (múltiplos de 2) para compatibilidad con codificadores de vídeo.
  - Resoluciones configurables: **1080p Full HD**, **4K Ultra HD** y **Resolución Original del Sensor**.
  - Selector de cadencia de fotogramas: 24 FPS (cinemático), 30 FPS, 60 FPS y 12 FPS.
  - Exportación opcional de fotogramas secuenciales acumulativos en `.jpg` numerados para post-producción externa.
  - Estabilidad de suelo limpio: cuando la opción de suelo limpio está activa, fusiona cada fotograma del vídeo con el suelo de referencia para evitar parpadeos de exposición en el paisaje.
  - Botón directo `▶️ Reproducir Vídeo Time-Lapse` que abre el vídeo terminado en el reproductor del sistema.
* **Realce y Preservación de Color Estelar en Startrails (*Star Color Recovery & Boost*):**
  - Algoritmo de recuperación espectral en núcleos quemados (*Core Color Recovery*): detecta núcleos sobreexpuestos saturados a blanco ($V > 0.75, S < 0.35$) y difunde la crominancia rica de los bordes y halos no quemados mediante representación cartesiana continua $u = S \cos(H)$, $v = S \sin(H)$ (evitando discontinuidades angulares en $0^\circ/360^\circ$).
  - Las trazas de estrellas recuperan su tonalidad estelar original (azules de Rigel/Vega, naranjas de Betelgeuse/Aldebarán, amarillos de Capella) manteniendo su brillo natural.
  - Amplificación selectiva de saturación estelar (*Star Saturation Boost*) modulada por una máscara estelar suave con protección total del fondo del cielo oscuro y del suelo.
  - Botón interactivo `✨ Aplicar a la Imagen Actual (Retoque Rápido)`: permite reajustar los deslizadores de saturación y recuperación de núcleos y actualizar el visor en ~0.4 segundos sobre la imagen ya calculada sin volver a apilar las tomas.
  - Sincronización transparente con el generador de vídeo Time-Lapse.

### Modificado
* **Actualización de Versión:** Incremento general a **v0.6.6** en la ventana principal (`gui/main_window.py`).

## [0.6.5] - 2026-10-11

### Añadido
* **Arquitectura Completa de Perfiles de Color ICC (Fidelidad Cromática Profesional):**
  - Incorporación de perfiles ICC estándar en formato binario (`core/icc_profiles/`): **sRGB v2**, **Adobe RGB 1998** y **ProPhoto RGB** (ROMM RGB de amplio gamut para astrofotografía).
  - Módulo gestor `core/icc_manager.py` con utilidades de incrustación de metadatos ICC en el Tag 34675 (`InterColorProfile`) de la cabecera TIFF mediante `tifffile` y `PIL.ImageCms`.
  - Extracción y mapeo automático del espacio de color nativo de cámaras RAW (`rawpy.ColorSpace`) a perfiles ICC estandarizados.
  - Selector interactivo de perfil de color en la pestaña de Ajustes (`gui/tab_settings.py`) con persistencia en `config.json`.
  - Incrustación transversal de perfiles ICC en todas las rutinas de exportación TIFF de la aplicación: Apilador (`gui/worker.py`), Revelador (`gui/tab_developer.py`), Startrails (`gui/tab_startrails.py`) y Eclipses (`gui/tab_eclipse.py`).
  - Garantiza visualización y reproducción idéntica sin desaturación ni dominantes al abrir los resultados en editores con gestión de color o visores web.
* **Indicadores de Recorte (Clipping) de Sombras y Luces en el Canvas:**
  - Botones interactivos triangulares en las esquinas del widget de curvas e histograma (`gui/widgets/curve_widget.py`):
    - Esquina superior izquierda (Sombras): alerta en azul si hay píxeles en negro puro (`RGB = 0`).
    - Esquina superior derecha (Luces): alerta en rojo si hay píxeles quemados al límite de rango (`RGB = 255`).
    - Detección reactiva en el histograma logarítmico con iluminación suave de advertencia y clic individual para alternar cada canal.
  - Atajo global de teclado **`J`** en el Revelador para alternar simultáneamente ambos indicadores (sombras y luces), protegido contra interferencias con campos numéricos o de texto.
  - Capa de superposición vectorial acelerada en el lienzo (`gui/canvas.py`), calculada en NumPy en menos de 3 ms a 60 fps con azul puro (`#0070ff`) para negros empastados y rojo puro (`#ff1744`) para altas luces quemadas.
  - Compatibilidad nativa e instantánea con el modo de ampliación Zoom 1:1.

### Modificado
* **Ajuste del Umbral de Almacenamiento RAM Intermedio al 70%:**
  - Optimización de la gestión dinámica de memoria en `core/stacking.py`: elevación del límite automático de almacenamiento en RAM del 60% al **70%**, aprovechando al máximo la capacidad en estaciones de trabajo y equipos con 32 GB / 64 GB de memoria sin riesgo de contención.
* **Actualización de Versión:** Incremento general a **v0.6.5** en la ventana principal (`gui/main_window.py`).

### Rendimiento
* **Aceleración del Revelado RAW con LibRaw Multihilo:**
  - Configuración optimizada de parámetros de desempaquetado y revelado de la matriz Bayer en `rawpy.RawPy.postprocess` (`demosaic_algorithm=AHD`, `fbdd_noise_reduction=Off`, `median_filter_passes=0`, `adjust_maximum_thr=0.0`) y forzado de uso de todos los núcleos lógicos del procesador vía variable de entorno `OMP_NUM_THREADS`.
  - Paralelización de franjas en la mediana de tomas maestras de calibración (`_median_stack_chunked`) mediante `ThreadPoolExecutor`.
  - **Reducción verificada en proyecto real completo** (31 Lights + 7 Darks + 12 Flats + 7 Bias + 1 Suelo RAW): el tiempo total de apilado disminuye de **1m 26s a 1m 05s** (reducción directa de 21 segundos, ~25% más rápido).

### Añadido
* **Motor Kappa-Sigma y Rechazo Estadístico Compilado con Numba (JIT LLVM):**
  - Implementación de kernels de compilación JIT en código máquina de alta eficiencia con `numba.njit(parallel=True, fastmath=True, nogil=True)`.
  - Kernel `_kappa_sigma_kernel_numba`: cálculo del MAD (Median Absolute Deviation), límites $[\mu - \kappa\sigma, \mu + \kappa\sigma]$ y suma de valores válidos en una sola pasada a nivel de registros y memoria caché L1/L2/L3 de la CPU.
  - Kernel `_percentile_kernel_numba`: cálculo optimizado de percentiles con interpolación lineal y ordenación por inserción en la pila para el rechazo asimétrico de polución lumínica (`min_rejection`).
  - Kernel `_median_kernel_numba`: cálculo de mediana acelerado para la generación por franjas de tomas maestras de calibración (Darks, Flats, Bias).
  - Eliminación total de asignaciones masivas en el heap de Python y matrices booleanas intermedias gigantes de NumPy (`valid = (channel_data >= low) & ...`), lo que reduce drásticamente el consumo de memoria RAM durante la integración.
  - Calentamiento anticipado (*pre-warming*) de los kernels JIT durante el inicio de la aplicación para evitar latencias de compilación en el primer fotograma.
  - Badge de hardware dinámico en el panel de Configuración que refleja el estado de activación del compilador JIT Numba.

### Modificado
* **Supresión de Pausas de Garbage Collector en Multi-hilo (Alineación Instantánea):**
  - Eliminación de llamadas per-frame a `gc.collect()` en `align_single_light_task` y `preprocess_subframe_lp` (que provocaban hasta 60 detenciones completas de GC en lotes de 30 fotos).
  - Erradicación de las pausas *Stop-the-World* y contención del GIL (Global Interpreter Lock) que serializaban y congelaban los hilos de trabajo paralelos en `ThreadPoolExecutor`.
  - La liberación de memoria de las matrices temporales intermedias (`warped_processed`, `raw_frame`) se delega en el conteo de referencias determinista de CPython (`free()` inmediato a nivel de C sin sobrecoste).
  - Preservación de limpiezas macro de recolección de basura exclusivamente en las transiciones de fases (`gui/worker.py`), asegurando que la memoria se mantenga limpia sin penalizar los tiempos de cómputo.
* **Actualización de Versión:** Incremento general a **v0.6.4**.

### Rendimiento
* Reducción drástica del tiempo total de apilado y alineación: el tiempo global de procesamiento para lotes de prueba ha descendido de **1m 40s a 56 segundos** (reducción cercana al 45% en tiempo de cómputo total).

## [0.6.3] - 2026-10-09

### Añadido
* **Fusión HDR por Exposición Multiescala para Eclipses Lunares (Mertens-Kautz-Van Reeth):**
  - Implementación de fusión por exposición multiescala para series de bracketing de eclipses lunares (`mode="lunar"`).
  - Descomposición en pirámides laplacianas ponderadas simultáneamente por contraste local, saturación y exposición óptima.
  - Resuelve el rango dinámico extremo (> 12–14 EV) entre el limbo intensamente iluminado por el Sol y la umbra rojiza ("Luna de Sangre"), revelando tanto el relieve fino de cráteres en las altas luces como la textura de los mares lunares en la sombra sin quemar ni empastar.
  - Erradica por completo los artefactos de corte dentado quemado en cian/blanco y la compresión al negro absoluto que producía la división de flujo lineal.
  - Conmutación automática en la GUI: título dinámico *"4. Fusión HDR (Mertens Multiescala)"* y compresión Asinh inicializada en *Lineal (1x)* al pasar a Eclipse Lunar.
* **Detección Subpíxel Robusta del Limbo Lunar:**
  - Transformada circular de Hough multiescala (`cv2.HoughCircles`) con barrido adaptativo de umbral de acumulador (`param2 = [35, 28, 22, 16, 12]`) y guiado por la región de pico de brillo lunar.
  - Sustitución del percentil global fijo (p80) que seleccionaba erróneamente nubes y halos difusos circundantes (evitando radios sobredimensionados de 450–600 px y fijando con exactitud el radio real de la Luna de ~72 px).
  - Algoritmo de reserva adaptativo local (Otsu) centrado en el foco de brillo para fases con bajo contraste.
  - Detección unificada en lote sin arrastrar radios obsoletos o desajustados en la toma de referencia.
* **Alineación de Eclipses con Réplica de Bordes:**
  - `register_frame_to_center` y `align_eclipse_bracketing` emplean ahora `cv2.BORDER_REPLICATE` para los desplazamientos entre tomas, eliminando las bandas y costuras negras en los márgenes exteriores de la composición final.
* **Relleno Continuo de Saltos entre Tomas (*Gap Filling*) en Trazas de Estrellas:**
  - Algoritmo de puenteo morfológico de luminancia entre fotogramas contiguos que elimina la apariencia de trazos punteados o discontinuos provocados por la pausa del intervalómetro y el ciclo de obturación.
  - Rango calibrado de precisión (1 a 4 px, por defecto 2 px) para evitar deformaciones laterales y preservar el grosor fino y natural de las estrellas.
  - Preservación matemática total del fondo de cielo oscuro e inmunidad a ruidos.
  - Fidelidad cromática RGB completa para mantener los colores naturales de las estrellas.
  - Exclusión automática del suelo mediante máscara de horizonte y compatibilidad nativa con el Modo Cometa.
* **Cancelación Instantánea de Procesamiento de Startrails:**
  - El botón de ejecución alterna dinámicamente a `🛑 CANCELAR PROCESAMIENTO` en color rojo durante el apilado, deteniendo el proceso de forma inmediata (< 1s) sin bloquear la GUI.

### Modificado
* **Homogeneización Visual y Rediseño de Paneles en Todos los Módulos:**
  - Paneles de control laterales unificados con ancho mínimo de 420 px, máximo de 520 px y predeterminado de 520 px en todos los módulos (`tab_stacker`, `tab_developer`, `tab_eclipse`, `tab_startrails`, `tab_settings`).
  - Armonización estilística con el esquema visual de StarTrails y Ajustes: tonos oscuros azulados (`#161622`), bordes redondeados pulidos (`#2d2d3a`), cabeceras temáticas coloreadas para cada grupo de parámetros.
  - Compactación vertical en Apilador: selectores desplegables alineados a la derecha de los títulos (algoritmo, rechazo, interpolación) y control horizontal en línea para el tamaño de pincel del cursor.
  - Compactación vertical en Revelador: fila compacta horizontal para el control de "Atenuar cúpula de luz".
* **Actualización de Versión:** Incremento general a **v0.6.3**.

### Corregido
* **Reseteo Integral del Revelador / Editor al Enviar Trazas:**
  - `load_image_direct` realiza ahora una limpieza completa del estado previo (capas StarNet++, curvas, proxies de previsualización y ajustes) para garantizar que una nueva imagen enviada desde Startrails se cargue 100% limpia sin mezclar capas residuales.
* **Eliminación de Pendiente en UI:** Se suprimió la mención a *Gap filling* de la lista de tareas pendientes en el panel de Ajustes tras su implementación completa.

## [0.6.2] - 2026-10-09

### Añadido
* **Nuevo Módulo Dedicado de Trazas de Estrellas (Startrails / Circumpolares):** Integración completa como **Pestaña 4** en la ventana principal, permitiendo la generación de trazas estelares de alta fidelidad fotométrica con streaming eficiente en memoria $O(1)$ sin importar el número ni tamaño de las tomas RAW/TIFF.
* **Algoritmo de Máximo Estándar (Lighten Clásico):** Composición progresiva de luminancia máxima para trazas estelares continuas.
* **Algoritmo de Efecto Cometa / Estela Progresiva (Comet / Meteor Fade):**
  - Factor de longitud de estela ajustable porcentualmente (5% a 100%).
  - Modulación de curva de decaimiento matemático: lineal uniforme, cosenoidal suave y exponencial rápido.
  - 3 modos de dirección temporal: hacia atrás (*backward*, cola en tomas pasadas), hacia adelante (*forward*, cola en tomas futuras) y simétrico / ambos sentidos (*bidirectional*, cabeza brillante central con colas afiladas hacia pasado y futuro).
  - Cota mínima de luminancia de fondo (*min_floor*) para evitar cielos artificialmente oscuros.
* **Fusión de Suelo Limpio (Anti-Ruido) con Máscara de Horizonte:**
  - Separación completa entre cielo de trazas y terreno estático.
  - Modos de suelo seleccionables: promedio temporal de toda la serie (reducción drástica del ruido térmico y sombras en el terreno) o toma de referencia fija.
  - Conexión e importación directa en un solo clic de la máscara de horizonte calculada en el Apilador (`🖌️ Usar Máscara del Apilador`) o carga desde archivos externos (PNG, TIFF, FITS).
  - Suavizado gaussiano de borde de máscara ajustable (*feathering*).
* **Supresión Automática de Trazas de Satélites y Aviones (Anti-Trazas Transitorias):**
  - Detección adaptativa temporal con búfer deslizante inteligente y doble referencia estadística ($\min(I_A, I_B)$) en toda la serie, incluyendo fotogramas iniciales y finales.
  - Cierre morfológico lineal que reconecta las pulsaciones discontinuas de luces estroboscópicas de aeronaves en trazas continuas.
  - Discriminación geométrica por elongación lineal (`cv2.minAreaRect`), diferenciando matemáticamente trazas rectas ($\text{elongación} \ge 2.8 - 4.0$) de estrellas en rotación o cúmulos estelares circulares ($1.0 - 1.8$).
  - Exclusión automática del suelo y vegetación en movimiento mediante la máscara de horizonte, evitando falsos positivos provocados por ramas o hierba mecidas por el viento.
  - Inpainting y sustitución acelerada por caja envolvente (*bounding box slicing* local) con tiempo de cómputo inferior a $0.15\text{ s}$ por toma de 24.5 MP.
  - Selector de sensibilidad ajustable: Baja, Media (por defecto) y Alta.
* **Exportación y Flujo de Trabajo Directo:**
  - Botones dedicados para exportación en **TIFF 16-bit** (compatible con editores estándar sin mapeos de tono) y **TIFF 32-bit Float** (rango dinámico HDR maestro).
  - Botón de transferencia directa al **Revelador / Editor** (`➡️ Enviar al Revelador / Editor`) con carga instantánea de imagen y máscara.

### Modificado
* **Mejoras en el Visor y Canvas Interactivo (`gui/canvas.py`):**
  - Desacoplamiento de la visualización de máscara de la herramienta de dibujo interactivo: ahora la superposición de máscara coloreada (verde cielo / rojo suelo) es visible en cualquier módulo con solo activar la casilla correspondiente.
  - Auto-reescalado dinámico de la máscara a la resolución exacta de la imagen base cargada en el visor.
* **Organización y Nomenclatura de Pestañas Principales:**
  1. `1. Apilador (Stacker)`
  2. `2. Revelador / Editor`
  3. `3. Eclipses (Solar / Lunar)`
  4. `4. Trazas de Estrellas (Startrails)`
  5. `5. Configuración / Ajustes`
* **Actualización de Versión:** Incremento general a **v0.6.2**.

---

## [0.6.1] - 2026-10-08

### Añadido
* **Vitrina de Resultados y Galería en Configuración:**
  - Nueva columna derecha en la pestaña de Configuración con visor responsivo antialias (`ShowcaseViewer`) que presenta una fotografía real de la Vía Láctea procesada íntegramente con Apilator (`showcase_milkyway.jpg`), adaptándose fluidamente al tamaño de ventana manteniendo su relación de aspecto.
  - Acreditación de autoría fotográfica integrada (**📷 Fotografía y Procesado: Shilmar**) con insignias técnicas de motor (`32-bit HDR`, `StarNet++ AI`, `MTF Asinh`, `Alineación Subpíxel`).
  - Botón de acceso directo (`🔍 Ver imagen completa`) para abrir la toma en alta resolución en el visor predeterminado del sistema operativo.
* **Monitor Dinámico de Estado para StarNet++ CLI:** En el panel de configuración, StarNet++ ahora valida en tiempo real la existencia del archivo ejecutable mostrando un distintivo dinámico en verde (`✓ StarNet++ detectado y listo`) o advertencia en ámbar.

### Modificado
* **Unificación Estética Global e Interfaz Moderna:**
  - Rediseño del panel izquierdo del **Apilador (Stacker)** con contenedor `QScrollArea`, consola de actividad inferior y barra de progreso fijas (siempre visibles sin scroll), e iconografía enriquecida (`⭐ Lights`, `🌑 Darks`, `⚪ Flats`, `⚙️ Bias`, insignia `📌 REF`).
  - Rediseño del panel izquierdo del **Revelador / Editor** con consola de actividad fija abajo, reordenación lógica de controles en 7 secciones secuenciales de revelado y emparejamiento en 2 columnas de deslizadores complementarios (Temperatura/Tinte, Saturación Cielo/Suelo, Claridad/Neblina, Ondículas/Atenuación, Contraste/Ruido, Sombras/Punto Negro).
  - Ajuste de espaciado y desahogo visual en el Revelador para una interacción cómoda y ergonómica.
  - Fijación de la barra de progreso y consola de log en la base del módulo de **Eclipses**.
  - Rediseño en división de 2 columnas de la pestaña de **Configuración** con paneles oscuros estilizados, campos de texto oscuros e interactivos y botón de guardado destacado.
* **Actualización de Versión:** Incremento general a **v0.6.1**.

---

## [0.6.0] - 2026-10-08

### Añadido
* **Nuevo Módulo Especializado de Eclipses (Solar / Lunar):** Integración completa como **Pestaña 3** en la ventana principal, permitiendo el procesado integral de series de bracketing de eclipses solares (corona, cromosfera y protuberancias) y eclipses lunares.
* **Selector de Modalidad Compacto (Boolean Toggle):** Interruptor interactivo tipo píldora booleana estilizado para alternar al instante entre Eclipse Solar (modo cromosfera/corona) y Eclipse Lunar (modo disco reflectivo), optimizando más de 50 px de espacio vertical en el panel.
* **Ingesta Inteligente de Bracketing y Parser EXIF:** Extracción automática de metadatos reales de tiempo de obturación, ISO y apertura desde formatos RAW propietarios (`.nef`, `.cr2`, `.cr3`, `.arw`, `.dng`) y formatos estándar (`.tif`, `.tiff`, `.fits`), ordenando el lote automáticamente por tiempo de exposición.
* **Detección Subpíxel de Limbo Inmune a Protuberancias (`optimize_center_circular_flux`):**
  - Detección topológica inicial del hueco lunar y escáner radial subpíxel en dos pasadas.
  - Algoritmo de optimización de flujo de gradiente radial perpendicular basado en estadística de mediana sobre 360 rayos angulares. Proporciona inmunidad matemática total frente a grandes protuberancias de hidrógeno-alfa, fulguraciones o cuentas de Baily, ubicando el centro `(cx, cy)` con precisión inferior a 0.1 px en la base real de la silueta lunar.
* **Alineación de Lote con Radio Físico Anclado:** Durante la detección en lote (*Detectar Limbo en Todo el Lote*), el radio lunar se ancla de forma exacta al diámetro físico de la toma de referencia para toda la ráfaga, eliminando cualquier encogimiento o fluctuación del radio y registrando la deriva con interpolación afín de alta fidelidad Lanczos4.
* **Fusión Fotométrica HDR Lineal de 32 bits:** Combinación de flujo lineal ponderada por tiempos de exposición reales con umbralización suave de saturación al 99.9995% y estirado no lineal Asinh para levantar la corona media y externa sin quemar protuberancias.
* **Filtro NRGF (Normalized Radial Gradient Filter) de Rango Dinámico Ampliado:**
  - Interpolación continua subpíxel (`np.interp`) sobre los perfiles radiales $\mu(r)$ y $\sigma(r)$, erradicando al 100% cualquier efecto de bandas concéntricas o escalonamientos discretos.
  - Modulación de filamentos liberada de amortiguación excesiva por luminancia, permitiendo el estiramiento y contraste completo de los filamentos coronales magnéticos ("los hilos") hasta más de 3.5 a 4.0 radios solares.
  - Compuerta radial suave (*Radial Gate*) mediante función *smoothstep* que desvanece suavemente la modulación antes del límite de la corona activa, garantizando un cielo de fondo negro aterciopelado sin elevar el grano del sensor.
* **Filtro Bilateral Tangencial de Alta Frecuencia:** Realce selectivo de filamentos finos a lo largo de las líneas de campo coronal.
* **Exportación Dual en TIFF de 16 bits y 32 bits:**
  - Botón dedicado **Guardar TIFF 16-bit**: convierte linealmente de `float32` a entero `uint16` sin pérdida con compresión `zlib` y metadatos `photometric='rgb'`, permitiendo abrir la imagen directamente en cualquier editor estándar de 16 bits sin disparar cuadros de diálogo de mapeo tonal ni conversiones extrañas.
  - Botón dedicado **Guardar TIFF 32-bit**: exporta en coma flotante `float32` con rango dinámico lineal HDR completo para procesado científico.
* **Puente Directo con el Revelador / Editor:** Botón *Enviar al Revelador / Editor* que transfiere la imagen 32-bit procesada directamente a la Pestaña 2 y conmuta la vista de forma inmediata.

### Modificado
* **Organización y Nomenclatura de Pestañas Principales:**
  1. `1. Apilador (Stacker)`
  2. `2. Revelador / Editor`
  3. `3. Eclipses (Solar / Lunar)`
  4. `4. Configuración / Ajustes`
* **Persistencia de Selección en Tabla de Bracketing:** Selección bidireccional estable que preserva la fila activa y actualiza inmediatamente el canvas interactivo y los controles de coordenadas sin desfases.
* **Valores Predeterminados del Filtro NRGF:** Alcance radial por defecto actualizado a **3.5x** y mezcla de filamentos al **50%**.

---

