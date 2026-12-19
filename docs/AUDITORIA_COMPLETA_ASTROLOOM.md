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
| **Bloque 4 (P3)** | Refactorizaciones estructurales (Core/Rust y GUI por separado) | 🔄 **En progreso** *(4.1 ✅, 4.2 ✅, 4.3 ✅, 5.3 ✅, 5.5a ✅ 2026-12-19)* | `cargo test --lib` 23/23 (0 warnings, `naga 25.0.1`), `cargo clippy -D correctness`, `maturin develop --release`, `pytest` 848/848 + 146/146 workers ([5.3](../tests/test_audit_part5_3.py), [5.5a](../tests/test_audit_part5_5a.py)) |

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

1. ✅ **Perfiles ICC AdobeRGB y ProPhotoRGB faltan en el ejecutable empaquetado** ([Astroloom.spec](../Astroloom.spec#L4-L10), [icc_manager.py](../core/icc_manager.py#L21-L63))
   - **Problema:** `core/icc_profiles/*.icc` no figura en `datas` de `Astroloom.spec`. En `AstroLoom.exe`, exportar en ProPhoto o AdobeRGB convierte los píxeles a ese espacio pero no encuentra el `.icc` y cae silenciosamente al fallback sRGB, corrompiendo la colorimetría del TIFF.
   - **Solución aplicada:** Añadido `('core/icc_profiles', 'core/icc_profiles')` en `Astroloom.spec`, excluidos `torch`/`cupy`/`astropy`, filtrados `.bak`, y `get_icc_profile_bytes` lanza `FileNotFoundError` si falta un `.icc` no-sRGB.

2. ✅ **Crash `NameError` en máscaras dirigidas a Estrellas** ([masks.py](../core/mask_layers/masks.py#L497-L505))
   - **Problema:** `star_gate = _smoothstep(0.02, 0.15, star_luma)` llama a `_smoothstep`, que no existe ni está importado en `masks.py`. Alcanzable desde `MaskLayersWidget` al crear una capa con `SCOPE_TARGET_STARS`.
   - **Solución aplicada:** Reemplazado por smoothstep Hermite en `float32` cubierto por test de regresión.

3. ✅ **Supresión de satélites en Startrails borra la esquina `(0, 0)` en lugar de la traza** ([startrails.py](../core/startrails.py#L430-L436))
   - **Problema:** En modo `morphological`/`hybrid` (>800 px), `pts = np.argwhere(patch_lbl == lbl)` está en coordenadas locales del recorte `[y:y+ch_m, x:x+cw_m]`, pero `L431-L433` proyecta `box * 2` sobre `mask_morph` sin sumar `(x, y)`.
   - **Solución aplicada:** Sumado `(x, y)` antes de escalar a resolución completa.

4. ✅ **MTF de AI Denoise (NAFNet) solo muestrea el canal Rojo cuando hay `sky_mask`** ([ai_denoise.py](../core/ai_denoise.py#L228-L246), [ai_denoise.py](../core/ai_denoise.py#L515-L516))
   - **Problema:** `base[sm_norm > 0.5]` devuelve `(N_sky, 3)`. `_compute_image_stats` calcula `step = ceil(sqrt(3*N/200000))` (~14–28) y corta `img[::step, ::step]`: sobre el eje de canales (longitud 3), `::step` selecciona **solo el canal 0 (Rojo)**, sesgando el estirado MTF global.
   - **Solución aplicada:** Submuestreo solo sobre el eje 0 (`img[::step, :]`) cuando `img.ndim == 2 and img.shape[1] == 3`.

5. ✅ **Modos de fusión PSD rotos silenciosamente (`mul` y `sLit` caen a `Normal`)** ([psd_export.py](../core/psd_export.py#L351-L376), [eclipse/psd_export.py](../core/eclipse/psd_export.py#L178), [psd_writer.rs](../astroloom_rs/src/psd_writer.rs#L241-L252))
   - **Problema:** `eclipse/psd_export.py` pasa `"mul"` (sin espacio) y `psd_writer.rs` exige `"mul "`; `core/psd_export.py` pasa `"sLit"` y `psd_writer.rs` espera `"sftl"` y escribe el 4CC inválido `*b"sftL"` (el estándar Adobe PSD es `*b"sLit"`). Además, `core/psd_export.py:L367-L369` actualiza `running_canvas` siempre en modo `normal` ignorando el blend mode de capas ráster.
   - **Solución aplicada:** Corregido `parse_blend_mode` en `psd_writer.rs` (`*b"mul "`, `*b"sLit"`), `"mul "` en `eclipse/psd_export.py` y `apply_blend_mode` en `running_canvas` de `core/psd_export.py` *(unificación de los 4 exportadores queda en Bloque 3)*.

6. ✅ **Calibración `master_bias` omitida cuando existe `master_dark`, y extensiones RAW incompletas** ([stacking.py](../core/stacking.py#L30-L38), [stacking.py](../core/stacking.py#L556-L567), [stacking.py](../core/stacking.py#L1308))
   - **Problema:** `create_master_dark` resta `master_bias` al `master_dark` (dejando solo señal térmica), pero luego `calibrate_light` usa `elif master_bias` y `align_single_light_task` fuerza `master_bias = None` si hay `master_dark`, dejando el pedestal de bias sin restar. Además `stacking.py` omite `.raf`, `.orf`, `.rw2`, `.pef`, `.srw` (que `exif_utils.py` sí acepta), provocando fallo en `cv2.imread`.
   - **Solución aplicada:** Centralizado `RAW_EXTENSIONS` en `stacking.py` con `.raf/.orf/.rw2/.pef/.srw`, restaurado `master_bias` en `align_single_light_task` y sustracción condicional de `master_bias` en `calibrate_light`.

7. 🟡 **Pérdida innecesaria de precisión matemática en datos reales (truncamientos a `uint8`, clipping HDR y reescalado por toma)**
   - ✅ [deconvolution.py](../core/deconvolution.py#L220): `cv2.medianBlur` directo en `float32` sin truncar a `uint8`.
   - ⏳ [eclipse/hdr.py](../core/eclipse/hdr.py#L376-L386): el HDR lunar convierte frames 16/32-bit a `uint8` antes de `createMergeMertens`, destruyendo 8 bits en la umbra.
   - ⏳ [eclipse/coronal_filters.py](../core/eclipse/coronal_filters.py#L749-L1034) y [dark_structures.py](../core/eclipse/dark_structures.py#L44): hacen `np.clip(image, 0.0, 1.0)` al entrar, recortando datos HDR > 1.0 cuando `clip_highlights=False`.
   - ⏳ [stacking.py](../core/stacking.py#L238-L267): reescala min-max cada FITS/XISF float con `d_max > 1.05` (p. ej. 1 rayo cósmico) destruyendo la fotometría relativa entre tomas; y FITS `BITPIX=16` sin `BZERO` recorta negativos a 0.
   - ✅ [stacking.py](../core/stacking.py#L1331) y [substacking.py](../core/substacking.py#L157): corregido desempaquetado seguro de `knnMatch` (`len(pair) == 2`).
   - ✅ [frame_culling.py](../core/frame_culling.py#L409-L433): guard para métricas `NaN`/`Inf` (ya no puntúa `100.0`).
   - ✅ [composer.py](../core/mask_layers/composer.py#L314-L315): eliminada doble opacidad (`opacity²`) en capas de Suelo.

### B. Revelador y GUI (Bugs Funcionales y de Precisión)

8. ✅ **Escala 10× errónea en Deconvolución Deringing y orden PSF invertido** ([panel_deconvolution.py](../gui/developer/panels/panel_deconvolution.py#L114-L155), [pipeline_stages.py](../gui/developer/pipeline_stages.py#L520), [pipeline.py](../gui/developer/pipeline.py#L95-L102))
   - **Solución aplicada:** Corregido divisor a `state.deconv_deringing / 1000.0` y orden PSF `["moffat", "gaussian"]` con `beta` de estado (`4.5`).

9. ✅ **Denoise IA de Suelo se ejecuta sobre proxy 1600 px y se reescala borroso al exportar a 45 MP** ([ai_workers_controller.py](../gui/developer/ai_workers_controller.py#L329-L351))
   - **Solución aplicada:** `_get_stretched_base_for_ai()` calcula siempre sobre `self.image_32bit` a resolución completa.

10. 🟡 **Fast-path GPU de Tiles roto con máscaras + Viewport OpenGL desactivado en 1:1** ([tile_engine.py](../gui/developer/tile_engine.py#L668-L875), [viewport_render.py](../gui/canvas/viewport_render.py#L729))
    - ✅ Corregido slicing 2D/3D de `mask_3d` en `tile_engine.py:L668`.
    - ⏳ Pendiente (Bloque 2/4B): revisar el guard `want_ms` en tiles GPU y desacoplar `_zoom_background_pixmap` del guard de OpenGL 1:1.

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

15. 🟡 **Destrucción de `QThread` vivos al cerrar ventana/diálogos y señales `finished` sombreadas** ([main_window.py](../gui/main_window.py#L510-L535), [base_worker.py](../gui/base_worker.py), [dialog_web_export.py](../gui/dialog_web_export.py#L857-L895), [dialog_blink.py](../gui/dialog_blink.py#L1780-L1796))
    - ✅ Corregido [dialog_web_export.py](../gui/dialog_web_export.py#L857-L895) (`_DETACHED_WEB_WORKERS`).
    - ✅ *(Parte 5.5a — 2026-12-19)* Creado [base_worker.py](../gui/base_worker.py) (`BaseCancelableWorker` + `stop_qthread_safe` + `stop_qthreads_on`), migrados los 6 `QThread` que sombreaban `QThread.finished` a `task_finished` y conectado `shutdown()` en las 9 pestañas desde `MainWindow.closeEvent` ([test_audit_part5_5a.py](../tests/test_audit_part5_5a.py)).
    - ⏳ Pendiente (5.5b): lock en `BlinkDialog._cache`, limpiar `gui/worker.py` y sacar I/O RAW/export síncrono del hilo UI.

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
| **23** | [psd_writer.rs](../astroloom_rs/src/psd_writer.rs#L256-L536) + [io_project_manager.py](../gui/developer/io_project_manager.py#L135-L248) | Export PSD lanza 4 pipelines full-res en paralelo (6–10 GB), retiene todas las capas, `psd_writer.rs` mantiene el GIL durante Rayon y **duplica** todo el PSD en `layer_info_buf: Vec<u8>` (otros 4+ GB) truncando a `u32` si >4 GiB. | **8–12 GB** pico en 45–60 MP. | Serializar/escribir canales en streaming directo a disco (`Seek` para escribir longitudes), liberar el GIL al inicio, y limitar paralelismo de capas exportadas. |
| **24** | [stacking.rs](../astroloom_rs/src/stacking.rs#L68-L227) + [nafe.rs](../astroloom_rs/src/eclipse/nafe.rs#L137-L462) | `stacking.rs` aloca 1–2 `Vec` en heap **por píxel** cuando `n_frames > 128` (48M mallocs en 24 MP!); `nafe.rs` anida Rayon sobre niveles × FFTs y retiene todos los niveles simultáneamente (>4 GB). | Cuello de botella severo en lotes >128 tomas y NAFE. | Usar `for_each_init` en Rayon con buffers reutilizables por hilo; en NAFE paralelizar solo dentro de FFT o acumular por bloques. |
| **25** | [stages_fx.rs](../astroloom_rs/src/gpu/kernels/stages_fx.rs#L288-L418) + [chain.rs](../astroloom_rs/src/gpu/kernels/chain.rs#L588-L805) | `keep_alive` retiene **todos** los buffers temporales GPU hasta fin de cadena (16 `box1_tmp`, 6 `gauss1_tmp`, ~80 uniform buffers simultáneos); `run_chunked_chain_inner` ejecuta el proxy 1600 px **dos veces**; `box_blur_1ch` hace 257 lecturas globales por píxel sin shared memory. | **2–4× más VRAM** de la necesaria y stalls de GPU. | Reciclar 1–2 buffers scratch por etapa en lugar de acumularlos en `keep_alive`; ejecutar el proxy una sola vez; añadir `var<workgroup>` en blur/quantile WGSL. |
| **26** | [sharpening.py](../core/sharpening.py#L206-L224) + [eclipse/hdr.py](../core/eclipse/hdr.py#L187-L215) + [stretch.py](../core/stretch.py#L472-L480) | `apply_texture_clarity` llama a `self_guided_filter_rs` **dos veces** descartando la primera; `subtract_twilight_gradient` y `extract_background_polynomial` construyen mallas 2D `float64` (>1.1 GB × 3) dentro del bucle RGB; `coronal_filters.py` usa `np.indices` (192 MB) en vez de `np.ogrid`. | **2× tiempo** en clarity y **+3.3 GB** pico en fondos. | Quitar la primera llamada muerta en `sharpening.py`; usar `np.ogrid` fuera del bucle de canales. |
| **27** | **GIL retenido en Rust y UI bloqueada en Qt** | `psd_writer.rs`, `gpu/mod.rs` (`upload_rgb`, `init_wgpu_rs`, `compose_layers_gpu`), `fits_io.rs`, `project_codec.rs`, `ai_preprocessing.rs` (`prepare_starnet_stream_rs`, `write_starnet_tile_batch_inplace_rs`) ejecutan I/O o Rayon **con el GIL retenido**. En Qt, `session_timeline_widget.py:L121-L150` hace sort $O(N^2 \log N)$ al escanear, `precision_slider.py:L253` re-estila QSS en cada tick, y 8 pestañas/diálogos hacen `load_image_as_float32` / `rawpy` / export síncrono en el hilo UI. | Congelaciones de interfaz durante cargas, zooms y sliders. | Mover `py.allow_threads` al principio de las funciones Rust; mover lecturas RAW/exportaciones a workers y debounce/batch en `session_timeline_widget`. |

---

## Parte 3 — Basura, Código Muerto e Higiene del Repositorio *(✅ Completado 2026-12-18)*

> [!TIP]
> Purgados ~2 500+ líneas de código muerto, duplicados y 1 302 imports sin usar sin perder funcionalidad ni regresiones (`pytest` 755/755, `cargo test --lib` 21/21 con 0 warnings).

### 3.1 Código muerto confirmado (0 callers en producción)
- ✅ **Backends GPU fantasma en [gpu_backend.py](../core/gpu_backend.py)**: eliminados `cupy`, `torch`, OpenCV `cv2.ocl`, `is_opencl_available` y `get_array_module`. Reducido solo a `wgpu` + Crash Sentinel.
- ✅ **Import fantasma roto**: eliminado `from astropy.io import fits` en [exif_utils.py](../core/exif_utils.py).
- ✅ **Fallbacks Python muertos purgados**: [stacking.py](../core/stacking.py) (fallbacks de integración/SDF + `HAS_NUMBA = False`; conservado el fallback de `focus_stack_ground_frames` cubierto por tests), [icc_manager.py](../core/icc_manager.py) (6 funciones TRC NumPy muertas), [frame_culling.py](../core/frame_culling.py), [meteors.py](../core/meteors.py), [stitcher.py](../core/panorama/stitcher.py), [stretch.py](../core/stretch.py) (incluyendo `apply_hue_vs_sat_curve` y `apply_luma_vs_sat_curve`), y [ai_denoise.py](../core/ai_denoise.py). *(Conservados `_numpy_fused_layer_adjust` y `buffer_cache.py` porque están cubiertos por tests activos / reutilizables en Bloque 2).*
- ✅ **Código muerto en Rust (~981 LOC purgadas)**:
  - Eliminadas las 6 `#[pyfunction]` sin registrar (`recompose_hann_tiles_rs`, `place_tile_cropped_inplace_rs`, `recompose_cropped_tiles_rs` en `ai_preprocessing.rs`; `match_star_triangles_ransac_rs` + `KdTree2D` + `StarTriangle` en `astrometry.rs`; `apply_display_lut16_dual_rs` en `renderer.rs`; `compute_tps_grid_rs` en `stacking.rs`).
  - Eliminados `PagedGpuSurface` en [paging.rs](../astroloom_rs/src/gpu/paging.rs) y `GLOBAL_CTX` en [gpu_context.rs](../astroloom_rs/src/gpu/gpu_context.rs).
  - Conservadas intencionadamente `atrous_wavelets_enhance_wgpu_rs` (pendiente de cablear en Bloque 2) y `prepare_starnet_tiles_rs` / `assemble_starnet_tiles_rs` (cubiertas por `tests/test_ai_tiling.py`).
- ✅ **Código muerto, imports masivos e iconos en GUI**:
  - Eliminados **1 302 imports top-level sin usar** en 29 archivos de mixins (`gui/eclipse/*`, `gui/stacker/*`, `gui/developer/canvas_tools/*`, `gui/canvas/*`, `core/panorama/*`, `core/eclipse/*`), verificando la importación limpia de los **159 módulos** de `core/` y `gui/`.
  - Eliminado código muerto en [history_presets.py](../gui/developer/history_presets.py) + [tab_developer.py](../gui/tab_developer.py) (combo de presets inexistente), [mask_layers_widget.py](../gui/widgets/mask_layers_widget.py) (`release_heavy_data()`), y [tile_engine.py](../gui/developer/tile_engine.py) (`ond_struct_val` / `usm_amount`).
  - Añadidos los 4 iconos SVG faltantes (`chevron-left`, `chevron-right`, `pause`, `sidebar`) para [dialog_blink.py](../gui/dialog_blink.py) + soporte HiDPI (`devicePixelRatio`) en [icons.py](../gui/icons.py).
- ✅ **Basura en disco y empaquetado**:
  - Borrados `gui/assets/showcase_milkyway.jpg.bak`, `core/config_manager.py.bak` y `gui/widgets/curve_widget.py.bak`.
  - Eliminada la copia manual duplicada de `presets/` en [build_exe.bat](../build_exe.bat) y [release.yml](../.github/workflows/release.yml) (`Astroloom.spec` ya los empaqueta en `_MEIPASS/presets`).
  - `Astroloom.spec` ya excluye `torch`, `cupy`, `astropy` (Bloque 1).
  - Eliminado `"starnet_exe": ""` de [config.default.json](../config.default.json).
  - Añadidas `bias/`, `darks/`, `flats/`, `bkgnd/` a [.gitignore](../.gitignore). *(Conservadas en disco `fotos_prueba/`, `exportaciones/`, `imagenes/` y carpetas de calibración locales por petición del usuario para pruebas).*

### 3.2 Unificación de utilidades duplicadas (Lote 5 — ✅ Completado 2026-12-18)
- ✅ **[core/io_utils.py](../core/io_utils.py)**: fuente única de `RAW_EXTENSIONS` (11 formatos) + `is_raw_file`, helpers OpenCV Unicode-safe (`imread_unicode` / `imwrite_unicode`, sustituyendo las 23 llamadas directas a `cv2.imread`/`cv2.imwrite` en `core/` y `gui/`), y cargador rápido unificado `load_raw_half_size`.
- ✅ **[core/psd_export.py](../core/psd_export.py)**: centralizados `normalize_psd_blend_mode` y `write_psd_layers`, reutilizados por los 4 exportadores PSD (`core/psd_export.py`, `core/eclipse/psd_export.py`, `core/eclipse_collage.py`, `core/meteors.py`).
- ✅ **[astroloom_rs/src/common.rs](../astroloom_rs/src/common.rs)**: unificadas `median_f32`, `median_f64`, `reflect_101`, `reflect_border` y `smoothstep_f32(edge0, edge1, x)` en 10 módulos Rust (corrigiendo el orden de argumentos invertido en [eclipse/hdr.rs](../astroloom_rs/src/eclipse/hdr.rs)).
- ✅ **Fixes UI detectados en prueba en vivo**: eliminados glifos Unicode duplicados en botones de [dialog_blink.py](../gui/dialog_blink.py#L837-L899) (con `RightToLeft` en botones de avance), desvinculación segura de `WebExportWorker` al cancelar [dialog_web_export.py](../gui/dialog_web_export.py#L857-L895), y salida automática del modo indeterminado en `CanvasFooterBar.set_progress()` / `hide_progress()` ([viewer_toolbar.py](../gui/widgets/viewer_toolbar.py#L398-L429)).
- ✅ **Cobertura**: 7 tests en [test_lote5_unified_utils.py](../tests/test_lote5_unified_utils.py) + 3 tests unitarios en `common.rs`.

---

## Parte 4 — Evaluación Específica: Qué Pasar a Rust, Cambios de Librerías y Stack Técnico

### 4.1 ¿Qué merece la pena pasar a Rust (`astroloom_rs`)? *(Partes A–D — ✅ Completada 2026-12-18)*
Ya tienes ~30 000 líneas en Rust muy bien enfocadas. **No hace falta portar todo**: prioriza solo lo que reduce picos de RAM o elimina bucles Python costosos preservando precisión `f64` en acumuladores:

| Prioridad | Estado | Módulo / Función actual | Por qué merece pasar a Rust | Mejora esperada / Implementación |
|---|---|---|---|---|
| **Alta** | ✅ **Parte C** | [ai_denoise.py](../core/ai_denoise.py#L491-L607) (pre/post MTF + YCrCb + mezcla residual) | 12 pasadas NumPy/OpenCV con 5–6 GB de pico RAM en 45 MP. | Implementados `nafnet_pre_mtf_rs`, `nafnet_fuse_ycrcb_inplace_rs` y `nafnet_postprocess_inplace_rs` en [ai_preprocessing.rs](../astroloom_rs/src/ai_preprocessing.rs#L1131-L1413) (paridad verificada en [test_audit_part4_1c.py](../tests/test_audit_part4_1c.py)). |
| **Alta** | ✅ **Parte D** | [streaming_io.rs](../astroloom_rs/src/streaming_io.rs#L933-L1695) (ampliar con `File+Seek`, tags ópticos EXIF + cabeceras FITS) | Elimina el límite de 256 KB, unifica los **4 parsers FITS** y reemplaza `tifffile`/`PIL`/`rawpy` para EXIF en lotes de 500 RAWs. | `TiffReader` con `File+Seek` sin límite de 256 KB, tags ópticos (`focal_length`, `focal_length_35mm`, `f_number`, `lens_model`, `datetime`) y FITS (`BITPIX`, `BSCALE`, `BZERO`, `DATE-OBS`, multibloque) conectados en [exif_utils.py](../core/exif_utils.py#L243-L286) ([test_audit_part4_1d.py](../tests/test_audit_part4_1d.py)). |
| **Alta** | ✅ **Parte B** | [coronal_filters.py](../core/eclipse/coronal_filters.py#L109-L426) (`apply_fnrgf` y `compute_inner_limit_map`) | Únicos filtros coronales que quedan en Python (3 000 `np.interp` y 3 600 `np.median` en bucles); sus hermanos (NRGF/WOW/NAFE) ya están en Rust. | Implementados `compute_fnrgf_detail_rs` y `compute_rim_and_bead_medians_rs` en [eclipse/nrgf.rs](../astroloom_rs/src/eclipse/nrgf.rs#L560-L1060) (commit `d4b0ab9`, [test_audit_part4_1b.py](../tests/test_audit_part4_1b.py)). |
| **Media** | ✅ **Parte D** | [panorama/geometry.py](../core/panorama/geometry.py#L373-L398) (`_refine_astro_camera_rig` Bundle Adjustment LM) | >1 600 llamadas Python a jacobianos finitos + `cv2.Rodrigues` en panorámicas de 15 paneles; `nalgebra` ya está en `Cargo.toml`. | Implementado `refine_astro_camera_rig_rs` (LM + IRLS `soft_l1` en `f64` con `nalgebra`) en [panorama.rs](../astroloom_rs/src/panorama.rs#L1170-L1408) ([test_audit_part4_1d.py](../tests/test_audit_part4_1d.py)). |
| **Media** | ✅ **Parte C** | [stacking.py](../core/stacking.py#L624-L733) (fusión in-place `preprocess_subframe_lp` + `linear_fit` + `sky_gradient_offset`) | Se ejecuta en cada Light del apilado en múltiples pasadas por RAM. | Implementados `subframe_bg_offset_inplace_rs` y `apply_affine_clamp_inplace_rs` en [stacking.rs](../astroloom_rs/src/stacking.rs#L236-L355) (validado también sobre `.NEF` reales de Gemínidas en [test_audit_part4_1c.py](../tests/test_audit_part4_1c.py)). |
| **Media** | ✅ **Parte B** | [meteors.py](../core/meteors.py#L191-L202) (`merge_collinear_segments`) y [dust.py](../core/dust.py#L97-L112) (`detect_dust_spots`) | $O(N^3)$ en Python y `GaussianBlur` con kernels `k≈481` a full-res (reemplazable por SAT/box blur de `ai_preprocessing.rs`). | Implementados `merge_collinear_segments_rs` ([meteors.rs](../astroloom_rs/src/meteors.rs#L468-L583)) y `gaussian_approx_box3_rs` ([ai_preprocessing.rs](../astroloom_rs/src/ai_preprocessing.rs#L1085-L1129)) (commit `d4b0ab9`). |
| **Ya en Rust (cablear)** | ✅ **Parte A** | `atrous_wavelets_enhance_wgpu_rs` ([lib.rs](../astroloom_rs/src/lib.rs#L201)) | Ya compilado y probado en benchmarks, pero **no conectado** en [stretch.py](../core/stretch.py#L712-L748). | Conectado con guardia `max_storage_buffer_binding_size` y fallback automático a CPU (commit `ff564e1`, [test_audit_part4_1a.py](../tests/test_audit_part4_1a.py)). |

- ✅ **Precisión matemática dentro de `astroloom_rs` (Parte A, commit `ff564e1`):** subidos acumuladores de `f32` → `f64` en [stacking.rs](../astroloom_rs/src/stacking.rs#L106-L118) (`kappa_sigma_kernel`), [plate_solver.rs](../astroloom_rs/src/plate_solver.rs#L413-L459), [astrometry.rs](../astroloom_rs/src/astrometry.rs#L639-L695) (momentos de centroide/FWHM) y [deconv.rs](../astroloom_rs/src/deconv.rs#L37-L106) (convolución espacial).

### 4.2 Mejoras de funciones y librerías (estilo *exiftool → tifffile*) *(4.2a y 4.2b ✅ 2026-12-18)*
1. ✅ **Unificar EXIF/FITS/RAW I/O (4.2a — verificado en [test_audit_part4_2.py](../tests/test_audit_part4_2.py))**:
   - ✅ En [viewer_io.py](../core/viewer_io.py#L149-L250), `.devloom` lee solo `project.json` con `zipfile.ZipFile`, y RAW consulta primero `astroloom_rs.scan_raw_metadata_rs` (sin `PIL.Image.open`, cayendo a `rawpy.imread` solo si faltan dimensiones en RAWs no-TIFF).
   - ✅ En [exif_utils.py](../core/exif_utils.py#L293-L344), fusionadas las etapas `thumb` y `raw_other` en una única apertura de `rawpy.imread`.
   - ✅ En [stacking.py](../core/stacking.py#L218-L306) + [fits_io.rs](../astroloom_rs/src/fits_io.rs#L195-L299) + [core/fits_io.py](../core/fits_io.py#L42-L49), FITS usa `read_fits_with_bitpix_rs` y TIFF abre `tifffile.TiffFile` una sola vez para píxeles y tag ICC `34675`.
   - ✅ *(Bloque 3 / Lote 5)* Sustituidas las llamadas directas a `cv2.imread`/`cv2.imwrite` por helpers Unicode-safe en [core/io_utils.py](../core/io_utils.py).
   - ✅ *(Bloque 3 / Lote 5)* Consolidada la carga RAW `half_size=True` en [core/io_utils.py](../core/io_utils.py).
2. ✅ **Sistema `i18n` (4.2b — [i18n.py](../core/i18n.py#L187-L246) + [main_window.py](../gui/main_window.py#L71-L73))**:
   - ✅ `MainWindow.__init__` omite `self._retranslate_ui()` en el arranque cuando el idioma activo es `"es"` (manteniendo la restauración completa al cambiar `en → es`).
   - ✅ Índice `_pattern_index` por prefijo y ancla literal para las 155 reglas `ui_patterns.*` (evita evaluar regex `re.DOTALL` en cada *miss*; paridad 100% verificada en [test_audit_part4_2.py](../tests/test_audit_part4_2.py)). *(Migración gradual de las 1 629 claves `ui.u_xxxx` pendiente si se aborda en el futuro).*
3. ✅ **Evaluación del Stack Técnico actual (`requirements.txt` + `Cargo.toml`)** *(4.3a, 4.3b, 4.3c y 4.3d ✅ 2026-12-18 — verificado en [test_audit_part4_3.py](../tests/test_audit_part4_3.py))*:
   - **Mantener:** `PySide6`, `numpy`, `opencv-python-headless`, `rawpy`, `tifffile`+`imagecodecs`, `xisf`, `onnxruntime(-directml)`, `PyO3`+`rayon`+`nalgebra`+`wgpu`. Es un stack **muy bien elegido** (sin `scipy`, `astropy`, `scikit-image`, `torch` ni `psutil`).
   - **Simplificar / Revisar:**
     - ✅ **Acotado de `Pillow` y eliminación de `PIL.ImageCms` (4.3a):** [icc_manager.py](../core/icc_manager.py#L94-L148) lee directamente los tags binarios ICC v2 (`desc`/`text`) y v4 (`mluc`) con `struct` sin `LittleCMS2`, eliminado el import muerto de Pillow en [meteors.py](../core/meteors.py), acotado `_extract_pillow_exif` en [viewer_io.py](../core/viewer_io.py#L29) solo a extensiones ráster (`.jpg/.jpeg/.png/.bmp/.webp`) y excluido `PIL._imagingcms` en [Astroloom.spec](../Astroloom.spec).
     - ✅ **Actualización `PyO3` y `wgpu` (4.3c y 4.3d):** actualizados `pyo3` (`0.23 → 0.24.2`), `numpy` (`0.23 → 0.24.0`), `wgpu` (`22.1 → 25.0.2`) y `naga` (`22.1 → 25.0.1`) en [Cargo.toml](../astroloom_rs/Cargo.toml#L11-L24) con `poll_wait()` seguro sin `.unwrap()` ante `PollError` (compatible con `panic = "abort"`). *(Hallazgo en pruebas: forzar `backend="dx12"` cuelga la compilación FXC tanto en `wgpu 22.1` como en `25.0.2`, probablemente por el bucle de 4096 bins en `quantile.wgsl`; en arranque normal se selecciona Vulkan. Migración futura a `pyo3 0.25+` `py.detach` queda como mantenimiento menor).*
     - ✅ **Reproducibilidad (4.3b):** añadido [constraints.txt](../constraints.txt) multiplataforma verificado contra PyPI para Windows x64 y Linux Ubuntu 22.04 (`glibc 2.35`), y alineada la versión de Python a `3.13` con `-c constraints.txt` en [ci.yml](../.github/workflows/ci.yml), [release.yml](../.github/workflows/release.yml) y [build_exe.bat](../build_exe.bat).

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

2. **`MaskLayersWidget` + `MaskCanvas` (10 100 líneas combinadas en GUI)**
   - **Síntoma:** `MaskLayersWidget` tiene 53 señales, 28 `@property` passthrough y destruye/recrea toda la lista de widgets en cada clic (`list_layers.clear()`). `MaskCanvas` mezcla 4 mixins (4 436L) y duplica ~150L de Split-View con `split_view_helper.py`. Además varios accesos a `layer.brush_mask` rompen el Copy-on-Write de `TiledMask256Rs` (`masks.py:L398`, `masking.py:L498`).
   - **Rediseño limpio:** Migrar la lista de capas a `QAbstractListModel` + `QStyledItemDelegate`, eliminar la copia de Split-View en `viewport_render.py`, y desacoplar herramientas específicas (meteoros, DBE, polvo) como plugins de herramienta del canvas.

3. ✅ **Unificación de Rust `astroloom_rs/src/common.rs` + `gpu/mod.rs` *(Completado 2026-12-18)***
   - **Solución aplicada:**
     - Consolidados en [common.rs](../astroloom_rs/src/common.rs) `gaussian_kernel_1d`, `gaussian_blur_1d_reflect`, `gaussian_blur_2d_separable`, `next_fast_len_235`, `transpose_complex_blocked` y `RealFft2dPlan` (con `ScratchPool` y `for_each_init`), eliminando implementaciones duplicadas en `eclipse/mod.rs`, `spatial_filters/blur.rs`, `spatial_filters/horizon.rs`, `streaming_io.rs`, `deconv.rs` y `eclipse/nafe.rs`.
     - Extendido `ScratchPool` (`crate::scratch::take`/`take_zeroed`) a los buffers temporales pesados de `eclipse/wow.rs`, `eclipse/nafe.rs`, `panorama.rs`, `nonlocal.rs` y `spatial_filters/blur.rs`.
     - Introducido `WgpuChainConfig` (`#[pyclass]` en [gpu/mod.rs](../astroloom_rs/src/gpu/mod.rs) y [lib.rs](../astroloom_rs/src/lib.rs)) con retrocompatibilidad `**kwargs` + rechazo estricto de claves desconocidas, sustituyendo los 38–55 parámetros posicionales de `run_developer_chain`, `run_chunked_developer_chain` y `render_tile_u8`, y unificada su construcción Python en `build_wgpu_chain_config` ([pipeline_stages.py](../gui/developer/pipeline_stages.py)) para [render_engine.py](../gui/developer/render_engine.py) y [tile_engine.py](../gui/developer/tile_engine.py). Verificado en [test_audit_part5_3.py](../tests/test_audit_part5_3.py) (`cargo test --lib` 23/23, `pytest` 848/848).

4. **Motores monolíticos en `core/` (`stacking.py`, `meteors.py`, `panorama/stitcher.py`, `eclipse_collage.py`, `startrails.py`)**
   - **Síntoma:** Funciones de 580–1 128 líneas (`generate_startrail`, `stitch_nightscape_panorama`), 4 exportadores PSD distintos, calibración dark/flat duplicada (y de peor calidad en `startrails.py`), 6 detectores de estrellas, y 5 copias de carga RAW half-size.
   - **Rediseño limpio:** Dividir `core/stacking.py` y `core/meteors.py` en subpaquetes por responsabilidad (`io`, `calibration`, `registration`, `integration` / `detection`, `astrometry`, `composer`, `session`), reutilizar `create_master_dark/flat` en Startrails y consolidar el exportador PSD.

5. 🔄 **Capa unificada de Workers y Pestañas de Procesos (`tab_meteors.py`, `dialog_blink.py`, `tab_panorama.py`, `tab_startrails.py`, `tab_eclipse_collage.py`) *(5.5a ✅ 2026-12-19)***
   - ✅ **5.5a:** Creado [gui/base_worker.py](../gui/base_worker.py) (`BaseCancelableWorker`, `stop_qthread_safe`, `stop_qthreads_on`); migrados los 6 `QThread` con señal `finished` sombreada (`EclipseWorker`, `EclipseAnalysisWorker`, `MeteorWorker`, `PanoramaStitchWorker`, `StartrailWorker`, `MetadataScanWorker`) a `task_finished`; añadido contrato `shutdown()` en las 9 pestañas e invocado desde `MainWindow.closeEvent` ([test_audit_part5_5a.py](../tests/test_audit_part5_5a.py), 146/146 tests de workers pasados).
   - ⏳ **5.5b:** Limpiar `gui/worker.py`, mover lectura RAW/exportación síncrona fuera del hilo UI y desacoplar `BlinkDialog` sobre `core/viewer_io.py`.

---

## Hoja de Ruta Recomendada (por bloques atacables)

Si prefieres ir **por partes**, este es el orden con mayor retorno y menor riesgo de regresiones:

1. ✅ **Bloque 1 — Parches P0 críticos (completado 2026-12-17):**
   - `Astroloom.spec` (`core/icc_profiles`, filtro `.bak`, exclusión de `torch`/`cupy`/`astropy`), `save_tiff_with_icc` y llamadores de collage/meteoros, `config_manager` `kappa` + escritura atómica.
   - Bugs corregidos: `_smoothstep` (`masks.py`), `startrails.py` offset `(x,y)`, `ai_denoise.py` canal Rojo, `deconvolution.py` `medianBlur` f32, `frame_culling.py` `NaN`, `stacking.py` RAW extensions + `master_bias` + `knnMatch`, `composer.py` `opacity²`, `deconv_deringing / 1000.0` + orden PSF `pipeline.py`, `psd_writer.rs` (`mul`/`sLit`), `ai_workers_controller.py` full-res para AI Ground Denoise, `tile_engine.py:668` 2D mask, `theme.py` comillas en `url(...)`, `history_presets.py` signo `gnd_bp_val`, `render_engine.py` `dust_spots`, `io_project_manager.py` `active_filepath`, `curve_widget.py` `uint8`/`uint16`.
   - Guardias de shape/bounds en `astroloom_rs` para evitar aborts con `panic = "abort"`, fix de `select()` OOB en 4 shaders WGSL y `with_error_scopes` en oneshot GPU. Verificado con `cargo test --lib` (18/18) + `pytest` (10/10 nuevos + 128/128 relacionados).
2. **Bloque 2 — Ganancias rápidas de RAM y velocidad (1–2 sesiones):**
   - Lazy-load real de pestañas en `MainWindow` + liberación de RAM al cambiar de pestaña + `shutdown()` en `closeEvent`.
   - Presupuesto de bytes en `_GRID_CACHE` y `undo_stack`; leer `project.json` en `viewer_io.py` sin decodificar PNGs; liberar workers IA y `_cache_starless_pre_img`; precalcular medianas dark/bias y quitar oversubscription Rayon en `stacking.py`; `dust.py` sin 50 copias; cablear `atrous_wavelets_enhance_wgpu_rs`; desactivar `retranslate_widget_tree` en `"es"`.
3. ✅ **Bloque 3 — Limpieza de basura y unificación de utilidades (completado 2026-12-18):**
   - Purgados `gpu_backend.py` (CuPy/Torch/OpenCL), `astropy` en `exif_utils.py`, fallbacks Python muertos, 1 302 imports muertos en 29 archivos de mixins, ~981 LOC muertas en Rust (`paging.rs`, `gpu_context.rs`, 6 `#[pyfunction]` sin registrar), `.bak`, copia duplicada de `presets/` y `starnet_exe`, más fix de 4 iconos SVG faltantes en `dialog_blink.py` y HiDPI en `icons.py`.
   - Consolidadas utilidades duplicadas en `core/io_utils.py` (`RAW_EXTENSIONS`, `imread_unicode`/`imwrite_unicode`, `load_raw_half_size`), `core/psd_export.py` (`write_psd_layers` + `normalize_psd_blend_mode`) y `astroloom_rs/src/common.rs` (`median`, `reflect_101`, `reflect_border`, `smoothstep_f32`). Verificado con `cargo test --lib` (21/21, 0 warnings), `maturin develop --release`, 159/159 módulos importados y `pytest` (755 passed, 1 skipped).
4. **Bloque 4 — Refactorizaciones estructurales (iterativo, Core y GUI por separado):**
   - **4A (Core + Rust):** `streaming_io.rs` con `Seek` + tags ópticos/FITS; `ai_denoise` pre/post y `apply_fnrgf` a Rust; `f64` en acumuladores críticos; split de `core/stacking.py` y `core/meteors.py`; reciclar VRAM en `stages_fx.rs` + `WgpuChainConfig`.
   - **4B (GUI):** `DeveloperState` SSOT + `WgpuChainSpec` + unificar Fit/Tiles/Export; `BaseDeveloperPanel`; `MaskLayersWidget` con Model/Delegate; capa unificada de Workers.

---

**Veredicto:** Base técnica sólida (Rust + `wgpu` + stack ligero), pero con **15 bugs críticos/de precisión o estabilidad** y **picos evitables de 5–10 GB de RAM** que conviene atacar antes de añadir nuevas features.
**Lean posible:** **-2 500 a -3 500 líneas** eliminables de código muerto/duplicado y **-3 imports fantasma** (`cupy`, `torch`, `astropy`).
**No comprobado:** No se ejecutó `pytest`, `cargo test`, PyInstaller ni profiling en vivo con ficheros RAW/GPU reales (auditoría estática y verificación cruzada por AST/grep sobre todo el repositorio).
