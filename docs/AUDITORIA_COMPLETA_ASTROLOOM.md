# Auditoría Completa de AstroLoom (Core, Rust/WGPU, GUI y Stack)

> [!NOTE]
> **Qué hace este repositorio:** AstroLoom es una suite de escritorio para astrofotografía (apilado y calibración RAW/FITS/XISF, revelado no destructivo con capas y GPU `wgpu`, meteoros, startrails, panorámicas nocturnas y eclipses solares/lunares).
> **Escala y carga asumida:** 1 usuario local procesando sesiones de 24–60 MP (300–720 MB por buffer RGB `float32`) y lotes de 50–500 tomas RAW/FITS (~111 000 líneas de código en producción: ~26k `core/`, ~30k `astroloom_rs/`, ~55k `gui/`, más 23k en `tests/`).

## Estado de Progreso

| Bloque | Alcance | Estado | Verificación |
|---|---|---|---|
| **Bloque 1 (P0)** | Bugs críticos, precisión matemática, PSD, guardias Rust y OOB WGSL | ✅ **Completado** *(2026-12-17)* | `cargo test --lib` 18/18, `maturin develop --release`, `pytest` 10/10 nuevos ([test_audit_block1_p0.py](../tests/test_audit_block1_p0.py)) + 128/128 relacionados |
| **Bloque 2 (P1)** | RAM, liberación por pestaña, cachés, `shutdown()` Qt, velocidad I/O | ⏳ Pendiente | — |
| **Bloque 3 (P2)** | Limpieza de basura, código muerto e unificación de utilidades | ✅ **Completado** *(2026-12-18)* | `cargo test --lib` 21/21 (0 warnings), `maturin develop --release`, 159/159 módulos importados, `pytest` 755/755 pasados (1 skipped; [test_lote5_unified_utils.py](../tests/test_lote5_unified_utils.py)) |
| **Bloque 4 (P3)** | Refactorizaciones estructurales (Core/Rust y GUI por separado) | 🔄 **En progreso** *(4.1 ✅, 4.2 ✅, 4.3 ✅, 5.2 ✅, 5.3 ✅, 5.4 mínima ✅, 5.5 ✅ 2026-12-19)* | `cargo test --lib` 23/23 (0 warnings, `naga 25.0.1`), `cargo clippy -D correctness`, `maturin develop --release`, `pytest` 848/848 + 5.2a/b/c ([5.2a](../tests/test_audit_part5_2a.py), [5.2b](../tests/test_audit_part5_2b.py), [5.2c](../tests/test_audit_part5_2c.py)), [5.3](../tests/test_audit_part5_3.py), [5.4](../tests/test_audit_part5_4.py), [5.5a](../tests/test_audit_part5_5a.py), [5.5b](../tests/test_audit_part5_5b.py) |

---

## Resumen Ejecutivo y Diagnóstico Global

AstroLoom tiene una base algorítmica muy potente (el salto a Rust + PyO3 + `wgpu` + `tifffile` fue una gran decisión técnica), pero el crecimiento orgánico acelerado ha dejado **cinco problemas estructurales** muy claros:

1. **Bugs silenciosos de corrección y precisión matemática** ya activos en producción: exportación ICC corrupta en el `.exe` (faltan `core/icc_profiles` en `Astroloom.spec`), crash `NameError` en máscaras de estrellas, `deconv_deringing` 10× mayor que el valor mostrado, modelos PSF invertidos, Denoise IA de suelo calculado sobre proxy 1600 px y reescalado borroso a 45 MP, borrado de satélites en `(0, 0)` en Startrails, y el fast-path GPU de tiles + viewport OpenGL 1:1 desactivados silenciosamente.
2. **Estabilidad nativa (`panic = "abort"` en Rust) y de hilos Qt**: 105 `unwrap`/`expect`, lecturas `unsafe uget` sin validar dimensiones y `par_chunks_mut(0)` pueden tumbar todo el proceso Python sin traceback; en Qt, `MainWindow.closeEvent` y varios diálogos/pestañas destruyen `QThread` en ejecución.
3. **Presión severa de RAM (picos de 5–10+ GB)**: retención permanente de buffers full-res al cambiar entre las 9 pestañas (y falsa carga perezosa que precarga todas al arrancar), `undo_stack` de 50 pasos sin presupuesto de RAM, cachés sin tope en bytes (`_GRID_CACHE` en Rust hasta decenas de GB), workers IA que nunca liberan `img_rgb`, y `.devloom` decodificando todos los PNG 16-bit solo para leer metadatos.
4. **Basura, duplicación y rutas divergentes**: ~1 000+ líneas de fallbacks Python muertos (cuando `astroloom_rs` ya es obligatorio), 724 imports sin usar en mixins GUI, 6 funciones Rust `#[pyfunction]` (~730 LOC) ni siquiera registradas en `lib.rs`, `PagedGpuSurface` (170 LOC) muerta, 10 implementaciones de `median` en Rust, 4 parsers FITS (uno importando `astropy` inexistente), 4 exportadores PSD divergentes y **6 rutas distintas de renderizado** en el Revelador.
5. **Deuda arquitectónica de crecimiento orgánico**: `DeveloperTab` (~12 387 LOC en un solo `self` por herencia múltiple de 6 mixins), `MaskCanvas` (4 436 LOC), `MaskLayersWidget` (5 667 LOC con 53 señales), y monolitos de 1 200–2 650 LOC (`tab_meteors.py`, `core/meteors.py`, `core/stacking.py`, `core/panorama/stitcher.py`, `dialog_blink.py`).

```mermaid
flowchart LR
    P0["Fase P0: Corrección y Estabilidad\n(Bugs críticos, precisión, crashes Rust/Qt)"] --> P1["Fase P1: RAM y Rendimiento Rápido\n(Liberación por pestaña, cachés, GPU tiles, I/O)"]
    P1 --> P2["Fase P2: Limpieza y Stack\n(Purgar fallbacks/dead code, EXIF/PSD unificados, i18n)"]
    P2 --> P3["Fase P3: Refactorizaciones Estructurales\n(DeveloperState SSOT, 1 pipeline, splits Core/GUI, Rust hot-paths)"]
```

---

## Parte 1 — Bugs Críticos, Precisión Matemática y Estabilidad (Must Fix)

> [!CAUTION]
> Todos los hallazgos de esta sección producen datos corruptos, resultados matemáticamente erróneos, fallos silenciosos o caídas nativas del proceso.

### A. Core Python y Precisión Matemática


7. ✅ **Pérdida innecesaria de precisión matemática en datos reales (truncamientos a `uint8`, clipping HDR y reescalado por toma)** *(Completado 2026-12-19, [test_audit_part1_precision.py](../tests/test_audit_part1_precision.py))*
   - ✅ [deconvolution.py](../core/deconvolution.py#L220): `cv2.medianBlur` directo en `float32` sin truncar a `uint8`.
   - ✅ [eclipse/hdr.py](../core/eclipse/hdr.py#L341-L445): fusión HDR lunar Mertens-Kautz-Van Reeth implementada en `float32` nativo (`_merge_mertens_float32`), preservando los 16/32 bits completos en la umbra sin cuantizar a `uint8`.
   - ✅ [eclipse/coronal_filters.py](../core/eclipse/coronal_filters.py#L688-L975) y [dark_structures.py](../core/eclipse/dark_structures.py#L39-L168): eliminados los `np.clip(image, 0.0, 1.0)` de entrada en `apply_steerable_g2`, `apply_larson_sekanina`, `apply_swap_filter`, `compute_dark_structure_mask` y `apply_dark_structure_enhancement`, preservando estructura HDR > 1.0 cuando `clip_highlights=False`.
   - ✅ [stacking.py](../core/stacking.py#L226-L270): escala fija determinista (por percentil 99.5, inmune a rayos cósmicos y sin min-max por toma) en FITS float (`-32`/`-64`) y XISF float, y mapeo sin truncar negativos en FITS `BITPIX=16` con signo sin `BZERO`.
   - ✅ [stacking.py](../core/stacking.py#L1331) y [substacking.py](../core/substacking.py#L157): corregido desempaquetado seguro de `knnMatch` (`len(pair) == 2`).
   - ✅ [frame_culling.py](../core/frame_culling.py#L409-L433): guard para métricas `NaN`/`Inf` (ya no puntúa `100.0`).
   - ✅ [composer.py](../core/mask_layers/composer.py#L314-L315): eliminada doble opacidad (`opacity²`) en capas de Suelo.

### B. Revelador y GUI (Bugs Funcionales y de Precisión)

8. ✅ **Escala 10× errónea en Deconvolución Deringing y orden PSF invertido** ([panel_deconvolution.py](../gui/developer/panels/panel_deconvolution.py#L114-L155), [pipeline_stages.py](../gui/developer/pipeline_stages.py#L520), [pipeline.py](../gui/developer/pipeline.py#L95-L102))
   - **Solución aplicada:** Corregido divisor a `state.deconv_deringing / 1000.0` y orden PSF `["moffat", "gaussian"]` con `beta` de estado (`4.5`).

9. ✅ **Denoise IA de Suelo se ejecuta sobre proxy 1600 px y se reescala borroso al exportar a 45 MP** ([ai_workers_controller.py](../gui/developer/ai_workers_controller.py#L329-L351))
   - **Solución aplicada:** `_get_stretched_base_for_ai()` calcula siempre sobre `self.image_32bit` a resolución completa.

10. ✅ **Fast-path GPU de Tiles roto con máscaras + Viewport OpenGL desactivado en 1:1** ([tile_engine.py](../gui/developer/tile_engine.py#L668-L802), [viewport_render.py](../gui/canvas/viewport_render.py#L744-L772)) *(Completado 2026-12-19, [test_audit_part1_gpu_tiles.py](../tests/test_audit_part1_gpu_tiles.py))*
    - ✅ Corregido slicing 2D/3D de `mask_3d` en `tile_engine.py:L668`.
    - ✅ Eliminado el bloqueo `not want_ms` sobre `_try_render_tile_wgpu` para que teselas 1:1 frías con filtros espaciales pesados se ejecuten realmente en GPU (`wgpu`) aunque `milestone_cache` esté activo.
    - ✅ Añadido `_needs_zoom_background_fallback()` en `viewport_render.py`: OpenGL permanece activo en zoom 1:1 cuando el recorte cubre el viewport (o la imagen completa) y solo cae temporalmente a CPU `_zoom_background_pixmap` al arrastrar (pan) más allá de los bordes de un recorte parcial.

11. ✅ **Ajuste Kappa de Configuración ignorado + parámetros de guardado TIFF/ICC descartados en `**kwargs`** ([tab_settings.py](../gui/tab_settings.py#L1072), [config_manager.py](../core/config_manager.py#L226-L270), [tab_eclipse_collage.py](../gui/tab_eclipse_collage.py#L1578), [tab_meteors.py](../gui/tab_meteors.py#L2648))
    - **Solución aplicada:** Sincronizados `default_kappa` y `kappa`, escritura atómica + lock en `config_manager.py`, eliminado `**kwargs` silencioso en `save_tiff_with_icc` y corregidos los llamadores de collage (`uint16`) y meteoros (`color_space="srgb"`).

12. 🟡 **Bugs de sincronización en Revelador y QSS roto en rutas con espacios/paréntesis**
    - ✅ [history_presets.py](../gui/developer/history_presets.py#L1304): corregido signo negativo en `gnd_bp_val`.
    - ✅ [render_engine.py](../gui/developer/render_engine.py#L769-L788): clave de caché lee `dust_spots`/`dust_mode` desde `developer_state`.
    - ✅ [io_project_manager.py](../gui/developer/io_project_manager.py#L584): Plate Solving lee `active_filepath`.
    - ⏳ [render_engine.py](../gui/developer/render_engine.py#L1554-L1568): fast-path LUT 1D aún no comprueba todos los parámetros activos ni `current_mask` para `curve_rgb` (Bloque 4B).
    - ✅ [theme.py](../gui/theme.py#L171-L688): entrecomilladas las 16 reglas `image: url("...")`.
    - ✅ [curve_widget.py](../gui/widgets/curve_widget.py#L220-L227): normalización `uint8`/`uint16` en histograma de curvas.

### C. Estabilidad Nativa en Rust (`panic = "abort"`) y Concurrencia Qt

13. ✅ **UB / Aborts directos desde Python en `astroloom_rs` con `panic = "abort"`** ([ai_preprocessing.rs](../astroloom_rs/src/ai_preprocessing.rs), [streaming_io.rs](../astroloom_rs/src/streaming_io.rs), [developer.rs](../astroloom_rs/src/developer.rs), [blend.rs](../astroloom_rs/src/blend.rs), [meteors.rs](../astroloom_rs/src/meteors.rs))
    - **Solución aplicada:** Validaciones de shape (`hann_win`, `acc_weights`, `tiles_batch`, `orig_img`, `matrix (3,3)`, `c >= 3`, `stroke_buf`/`stroke_orig`, `lut_size >= 2`) y guardias de dimensión 0 para `par_chunks_mut` devolviendo `PyValueError` en lugar de abortar.

14. 🟡 **Lecturas Out-Of-Bounds en WGSL por evaluación eager de `select()` + precisión de `quantile.wgsl` + `error_scopes` faltantes** ([atrous_wavelets.wgsl](../astroloom_rs/src/gpu/shaders/atrous_wavelets.wgsl#L99), [tone_curves.wgsl](../astroloom_rs/src/gpu/shaders/tone_curves.wgsl#L165-L218), [compose_layers.wgsl](../astroloom_rs/src/gpu/shaders/compose_layers.wgsl#L157-L166), [sharpen_and_fx.wgsl](../astroloom_rs/src/gpu/shaders/sharpen_and_fx.wgsl#L344-L467), [stages_core.rs](../astroloom_rs/src/gpu/kernels/stages_core.rs))
    - ✅ Eliminadas las lecturas OOB eager de `select()` en los 4 shaders WGSL (verificado con `naga` en `cargo test --lib`) y envueltos `run_atrous_oneshot` y `run_astro_denoise_oneshot` en `with_error_scopes`.
    - ⏳ Pendiente (Bloque 4A): histograma `var<workgroup>` + escala mejorada en `quantile.wgsl`, pivote `contrast_starless` post-curva y refactor seguro de `run_rl_deconv_wgpu` sin bloquear GIL.


---

## Parte 2 — Optimización de RAM, CPU y GPU (Alto Impacto)

> [!IMPORTANT]
> En imágenes de 24–60 MP (`float32` RGB = 288–720 MB por copia), eliminar copias redundantes y cachés sin cota tiene mucho mayor impacto que micro-optimizar bucles aislados.

| # | Ubicación | Cuello de botella / Pico de RAM verificado | Impacto (24–45 MP) | Solución mínima |
|---:|---|---|---|---|
| **16** | [lens_profiles.py](../core/lens_profiles.py#L920-L1055) + `lens_correction.rs` | `_GRID_CACHE` guarda hasta 32 `LensRemapGrid` (363 MB–1.27 GB c/u en heap Rust) sin tope en bytes ni `clear()`. | **Hasta 10+ GB** retenidos invisiblemente. | Limitar por presupuesto de bytes (ej. 1.5 GB o máximo 2–3 entradas LRU) + `clear_lens_grid_cache()`. |
| **17** | [viewer_io.py](../core/viewer_io.py#L149-L168) | ✅ *(2026-12-18)* `extract_file_metadata` ya lee solo `project.json` del ZIP `.devloom` con `zipfile.ZipFile` sin decodificar PNG 16-bit (`read_devloom_project_rs` eliminado de metadatos). | <1 ms, 0 MB (antes cientos de MB – 2 GB). | Completado en Parte 4.2a ([test_audit_part4_2.py](../tests/test_audit_part4_2.py)). |
| **18** | [main_window.py](../gui/main_window.py#L268-L328) + pestañas | Precarga forzada de las 9 pestañas a los 250 ms y **ningún hook de liberación** al cambiar de pestaña (`EclipseTab` retiene hasta **3 GB**, `MeteorTab` 5 arrays full-res, `PanoramaTab` >1 GB, `ViewerTab._active_tasks` fuga infinita). | **4–7 GB** fijados en RAM + 7 tirones al arrancar. | Instanciar pestañas 2..8 solo al hacer clic; añadir `on_tab_deactivated()` / botón liberar caché y purgar `ViewerTab._active_tasks`. |
| **19** | [tab_developer.py](../gui/tab_developer.py#L154) + [history_presets.py](../gui/developer/history_presets.py#L998-L1170) | `MAX_UNDO_STEPS = 50` sin presupuesto de RAM: cada crop/DBE/lens_correction clona hasta **7 arrays full-res**. Además `ai_workers_controller.py` nunca limpia `sn_worker`/`ai_denoise_worker` (retienen `img_rgb`), y `_invalidate_pipeline_caches` olvida `_cache_starless_pre_img`. | **2–5 GB por paso** de Undo + fugas de 500 MB–1.5 GB tras IA. | Poner presupuesto de bytes al Undo (ej. 1–2 GB o volcar snapshots pesados a disco), poner `worker = None` + `deleteLater()` al terminar, y limpiar `_cache_starless_pre_img`. |
| **20** | [stacking.py](../core/stacking.py#L172-L173), [stacking.py](../core/stacking.py#L1537-L1713) | Recalcula `np.median(master_dark/bias)` full-res en **cada Light**; `stream_stack_auto` lanza 4 hilos Python (`~4 GB` de `sub_stack`) sobresuscribiendo a **Rayon** + asigna un `chunk_result` de relleno que tira en la línea siguiente; `focus_stack_ground_frames` nunca borra `fstack_*.bin`. | **2–4× más lento** y **~4 GB** pico + GB huérfanos en disco. | Precalcular medianas de master dark/bias una vez; ejecutar `stream_stack_auto` en 1 hilo que alimente chunks a Rayon (o prefetch I/O de 1 chunk); borrar `fstack_*.bin` en `finally`. |
| **21** | [dust.py](../core/dust.py#L201-L485) | `apply_dust_healing` hace `img.copy()` y recalcula `_to_luma(img)` full-res **en cada mota** (50 motas × 540 MB = 27 GB de tráfico). | **27 GB** de asignaciones transitorias. | Copiar `img` una vez, calcular `luma` una vez y curar in-place sobre la copia. |
| **22** | [ai_denoise.py](../core/ai_denoise.py#L514-L642) + [onnx_runtime.py](../core/onnx_runtime.py#L29-L47) | Mantiene 10–12 arrays full-res vivos a la vez (~5–6 GB en 45 MP) y `clear_session_cache()` tiene **0 callers** en producción (sesiones ONNX fijadas en VRAM/RAM hasta cerrar la app). | **5–6 GB RAM** + 300–800 MB VRAM retenidos. | Liberar temporales intermedios / fusionar pre-post en Rust; liberar sesiones ONNX tras inactividad o al cambiar de módulo. |
| **23** | [psd_writer.rs](../astroloom_rs/src/psd_writer.rs#L256-L565) + [io_project_manager.py](../gui/developer/io_project_manager.py#L135-L248) | 🟡 *(2026-12-19)* `psd_writer.rs` ya escribe en streaming directo a disco (sin `layer_info_buf` duplicado en RAM) y soporta **PSB v2 (`u64`)** con promoción automática `.psd → .psb` >1.95 GB / 30 000 px. *(Pendiente: limitar paralelismo de 4 pipelines en `io_project_manager.py` y liberar GIL antes de `extract_rgb3_channels`).* | Eliminados 3–4 GB de copia en `layer_info_buf` y soporte real >2 GB. | Limitar paralelismo de capas exportadas en `io_project_manager.py`. |
| **24** | [stacking.rs](../astroloom_rs/src/stacking.rs#L68-L227) + [nafe.rs](../astroloom_rs/src/eclipse/nafe.rs#L137-L462) | `stacking.rs` aloca 1–2 `Vec` en heap **por píxel** cuando `n_frames > 128` (48M mallocs en 24 MP!); `nafe.rs` anida Rayon sobre niveles × FFTs y retiene todos los niveles simultáneamente (>4 GB). | Cuello de botella severo en lotes >128 tomas y NAFE. | Usar `for_each_init` en Rayon con buffers reutilizables por hilo; en NAFE paralelizar solo dentro de FFT o acumular por bloques. |
| **25** | [stages_fx.rs](../astroloom_rs/src/gpu/kernels/stages_fx.rs#L288-L418) + [chain.rs](../astroloom_rs/src/gpu/kernels/chain.rs#L588-L805) | `keep_alive` retiene **todos** los buffers temporales GPU hasta fin de cadena (16 `box1_tmp`, 6 `gauss1_tmp`, ~80 uniform buffers simultáneos); `run_chunked_chain_inner` ejecuta el proxy 1600 px **dos veces**; `box_blur_1ch` hace 257 lecturas globales por píxel sin shared memory. | **2–4× más VRAM** de la necesaria y stalls de GPU. | Reciclar 1–2 buffers scratch por etapa en lugar de acumularlos en `keep_alive`; ejecutar el proxy una sola vez; añadir `var<workgroup>` en blur/quantile WGSL. |
| **26** | [sharpening.py](../core/sharpening.py#L206-L224) + [eclipse/hdr.py](../core/eclipse/hdr.py#L187-L215) + [stretch.py](../core/stretch.py#L472-L480) | `apply_texture_clarity` llama a `self_guided_filter_rs` **dos veces** descartando la primera; `subtract_twilight_gradient` y `extract_background_polynomial` construyen mallas 2D `float64` (>1.1 GB × 3) dentro del bucle RGB; `coronal_filters.py` usa `np.indices` (192 MB) en vez de `np.ogrid`. | **2× tiempo** en clarity y **+3.3 GB** pico en fondos. | Quitar la primera llamada muerta en `sharpening.py`; usar `np.ogrid` fuera del bucle de canales. |
| **27** | **GIL retenido en Rust y UI bloqueada en Qt** | `psd_writer.rs`, `gpu/mod.rs` (`upload_rgb`, `init_wgpu_rs`, `compose_layers_gpu`), `fits_io.rs`, `project_codec.rs`, `ai_preprocessing.rs` (`prepare_starnet_stream_rs`, `write_starnet_tile_batch_inplace_rs`) ejecutan I/O o Rayon **con el GIL retenido**. En Qt, `session_timeline_widget.py:L121-L150` hace sort $O(N^2 \log N)$ al escanear, `precision_slider.py:L253` re-estila QSS en cada tick, y 8 pestañas/diálogos hacen `load_image_as_float32` / `rawpy` / export síncrono en el hilo UI. | Congelaciones de interfaz durante cargas, zooms y sliders. | Mover `py.allow_threads` al principio de las funciones Rust; mover lecturas RAW/exportaciones a workers y debounce/batch en `session_timeline_widget`. |

---



## Parte 5 — Funcionalidades que Necesitan Refactorización Completa

Estas 6 áreas crecieron poco a poco y hoy multiplican bugs y coste de mantenimiento cada vez que se toca una feature:

1. **Revelador (`DeveloperTab` + 6 rutas de render) — PRIORIDAD 1**
   - **Síntoma:** `DeveloperTab` agrupa **12 387 líneas** en un solo `self` (6 mixins + alias de widgets de 12 paneles); hay **4 fuentes de verdad** para los parámetros (`DeveloperState`, `self.*`, estado interno de paneles, controles espejo en `MaskLayersWidget`) y **6 rutas de renderizado** (`pipeline_stages.py`, `_process_starless_tile`, WGPU residente, WGPU tiles, Export PSD/Web, LUT 1D). De aquí nacen los bugs #8, #9, #10 y #12.
   - **Rediseño limpio:**
     - Un único `DeveloperState` como **Única Fuente de Verdad (SSOT)** con `stage_keys()` determinista.
     - Un `WgpuChainSpec.from_state(state)` (y en Rust, aceptar un struct/dict `ChainParams` en vez de **50–58 argumentos posicionales** en `gpu/mod.rs`!).
     - Unificar `_process_starless_tile` y `process_starless_base_array` aceptando `global_stats` opcional; enrutar Export por el mismo grafo de etapas.
     - Sustituir herencia múltiple de `DeveloperTab` por composición (`RenderController`, `HistoryStore`, `ProjectIOService`, `AIJobController`) y crear una clase base declarativa `BaseDeveloperPanel` para los 12 paneles.

2. ✅ **`MaskLayersWidget` + `MaskCanvas` (10 100 líneas combinadas en GUI) *(Completado 2026-12-19)***
   - ✅ **5.2a:** Blindado el Copy-on-Write de `TiledMask256` en [masks.py](../core/mask_layers/masks.py), [masking.py](../core/masking.py) (`extract_region` en `estimate_horizon_angle`), [composer.py](../core/mask_layers/composer.py) (evaluación eager en `getattr`), [mask_definition_panels.py](../gui/widgets/mask_layers/mask_definition_panels.py) y [layer_tools.py](../gui/developer/canvas_tools/layer_tools.py); unificado el Split-View de `MaskCanvas` ([viewport_render.py](../gui/canvas/viewport_render.py) + [widget.py](../gui/canvas/widget.py)) sobre [SplitViewHelper](../gui/widgets/split_view_helper.py) (`get_split_rects` + `draw_chrome`), eliminando ~145 LOC duplicadas ([test_audit_part5_2a.py](../tests/test_audit_part5_2a.py), 87/87 pasados).
   - ✅ **5.2b:** Migrada `list_layers` de `MaskLayersWidget` ([mask_layers_widget.py](../gui/widgets/mask_layers_widget.py), −213 LOC) a `QListView` + `LayerListModel(QAbstractListModel)` + `LayerItemDelegate(QStyledItemDelegate)` en [layer_list_view.py](../gui/widgets/mask_layers/layer_list_view.py), eliminando la destrucción/recreación de widgets por fila (`list_layers.clear()` / `setItemWidget`) al hacer clic, alternar visibilidad o invalidar miniaturas ([test_audit_part5_2b.py](../tests/test_audit_part5_2b.py), 128/128 pasados).
   - ✅ **5.2c:** Desacopladas las herramientas y overlays de dominio de `MaskCanvas` (`widget.py` −117 LOC, `overlays.py` −301 LOC) en [tool_plugins.py](../gui/canvas/tool_plugins.py) (`CanvasToolPlugin`, `DustSpotTool`, `BgSampleTool`, `MeteorOverlayPlugin` + `register_tool_plugin()`), conservando intacta la API pública, propiedades y precedencia de eventos ([test_audit_part5_2c.py](../tests/test_audit_part5_2c.py), 64/64 pasados).

3. ✅ **Unificación de Rust `astroloom_rs/src/common.rs` + `gpu/mod.rs` *(Completado 2026-12-18)***
   - **Solución aplicada:**
     - Consolidados en [common.rs](../astroloom_rs/src/common.rs) `gaussian_kernel_1d`, `gaussian_blur_1d_reflect`, `gaussian_blur_2d_separable`, `next_fast_len_235`, `transpose_complex_blocked` y `RealFft2dPlan` (con `ScratchPool` y `for_each_init`), eliminando implementaciones duplicadas en `eclipse/mod.rs`, `spatial_filters/blur.rs`, `spatial_filters/horizon.rs`, `streaming_io.rs`, `deconv.rs` y `eclipse/nafe.rs`.
     - Extendido `ScratchPool` (`crate::scratch::take`/`take_zeroed`) a los buffers temporales pesados de `eclipse/wow.rs`, `eclipse/nafe.rs`, `panorama.rs`, `nonlocal.rs` y `spatial_filters/blur.rs`.
     - Introducido `WgpuChainConfig` (`#[pyclass]` en [gpu/mod.rs](../astroloom_rs/src/gpu/mod.rs) y [lib.rs](../astroloom_rs/src/lib.rs)) con retrocompatibilidad `**kwargs` + rechazo estricto de claves desconocidas, sustituyendo los 38–55 parámetros posicionales de `run_developer_chain`, `run_chunked_developer_chain` y `render_tile_u8`, y unificada su construcción Python en `build_wgpu_chain_config` ([pipeline_stages.py](../gui/developer/pipeline_stages.py)) para [render_engine.py](../gui/developer/render_engine.py) y [tile_engine.py](../gui/developer/tile_engine.py). Verificado en [test_audit_part5_3.py](../tests/test_audit_part5_3.py) (`cargo test --lib` 23/23, `pytest` 848/848).

4. ✅ **Motores monolíticos en `core/` — Alcance mínimo aplicado *(Completado 2026-12-19; splits cosméticos diferidos)***
   - ✅ **Calibración Startrails unificada:** [core/startrails.py](../core/startrails.py) delega `build_master_dark`/`build_master_flat` a `create_master_dark`/`create_master_flat` de [core/stacking.py](../core/stacking.py) (con soporte `progress_callback`, `abort_flag` y limpieza de temporales en cancelación) y aplica calibración CFA pre-debayer en RAW + `calibrate_light` en RGB, eliminando el promediado RGB duplicado.
   - ✅ **Promoción `.psd → .psb` propagada en todos los exportadores:** corregido `FileNotFoundError` en [core/eclipse/psd_export.py](../core/eclipse/psd_export.py) al leer `os.path.getsize(saved_path)`, y propagada la ruta promovida `.psb` en [core/meteors.py](../core/meteors.py), [core/eclipse_collage.py](../core/eclipse_collage.py), [gui/tab_meteors.py](../gui/tab_meteors.py), [gui/tab_eclipse_collage.py](../gui/tab_eclipse_collage.py) y [gui/tab_startrails.py](../gui/tab_startrails.py). Verificado en [test_audit_part5_4.py](../tests/test_audit_part5_4.py) (29/29 pasados incluyendo suites relacionadas y UI headless).
   - ⏸️ **Diferido:** la división en subpaquetes de `stacking.py`, `meteors.py`, `panorama/stitcher.py` y `eclipse_collage.py` se pospone hasta que se modifiquen por funcionalidad real (prioridad a Bloque 2 P1 y Parte 5.1).

5. ✅ **Capa unificada de Workers y Pestañas de Procesos (`tab_meteors.py`, `dialog_blink.py`, `tab_panorama.py`, `tab_startrails.py`, `tab_eclipse_collage.py`) *(Completado 2026-12-19)***
   - ✅ **5.5a:** Creado [gui/base_worker.py](../gui/base_worker.py) (`BaseCancelableWorker`, `stop_qthread_safe`, `stop_qthreads_on`); migrados los 6 `QThread` con señal `finished` sombreada (`EclipseWorker`, `EclipseAnalysisWorker`, `MeteorWorker`, `PanoramaStitchWorker`, `StartrailWorker`, `MetadataScanWorker`) a `task_finished`; añadido contrato `shutdown()` en las 9 pestañas e invocado desde `MainWindow.closeEvent` ([test_audit_part5_5a.py](../tests/test_audit_part5_5a.py), 146/146 tests de workers pasados).
   - ✅ **5.5b:** Eliminados los re-exports de `gui/ai_workers.py` en `gui/worker.py` (10 callers migrados a `gui.ai_workers`) y migrados `StackingWorker`/`SubstackingWorker` a `BaseCancelableWorker`; blindado `BlinkDialog` (`_cache_lock`, `_in_flight`, `_cache_gen`, `_shutdown_executor` no bloqueante y carga vía `core/viewer_io.py::load_raster_float01`); añadidas `ExportTaskWorker` + `run_async_export` en [gui/export_utils.py](../gui/export_utils.py) para sacar las exportaciones TIFF/PNG/JPG/PSD del hilo UI en Startrails, Panorámicas, Meteoros y Eclipses; diferida la normalización `>4 MP` en [dialog_web_export.py](../gui/dialog_web_export.py); implementado PSD/PSB multicapa por paneles en `export_panorama_layered_psd` + escritor **PSB v2** en streaming en [psd_writer.rs](../astroloom_rs/src/psd_writer.rs) ([test_audit_part5_5b.py](../tests/test_audit_part5_5b.py)).

---


**Veredicto:** Base técnica sólida (Rust + `wgpu` + stack ligero), pero con **15 bugs críticos/de precisión o estabilidad** y **picos evitables de 5–10 GB de RAM** que conviene atacar antes de añadir nuevas features.
**Lean posible:** **-2 500 a -3 500 líneas** eliminables de código muerto/duplicado y **-3 imports fantasma** (`cupy`, `torch`, `astropy`).
**No comprobado:** No se ejecutó `pytest`, `cargo test`, PyInstaller ni profiling en vivo con ficheros RAW/GPU reales (auditoría estática y verificación cruzada por AST/grep sobre todo el repositorio).
