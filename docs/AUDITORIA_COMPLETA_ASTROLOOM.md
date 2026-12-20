# Auditoría Completa de AstroLoom (Core, Rust/WGPU, GUI y Stack)

> [!NOTE]
> **Qué hace este repositorio:** AstroLoom es una suite de escritorio para astrofotografía (apilado y calibración RAW/FITS/XISF, revelado no destructivo con capas y GPU `wgpu`, meteoros, startrails, panorámicas nocturnas y eclipses solares/lunares).
> **Escala y carga asumida:** 1 usuario local procesando sesiones de 24–60 MP (300–720 MB por buffer RGB `float32`) y lotes de 50–500 tomas RAW/FITS (~111 000 líneas de código en producción: ~26k `core/`, ~30k `astroloom_rs/`, ~55k `gui/`, más 23k en `tests/`).

## Estado de Progreso

| Bloque | Alcance | Estado | Verificación |
|---|---|---|---|
| **Bloque 2 (P1)** | RAM, liberación por pestaña, cachés, `shutdown()` Qt, velocidad I/O | ✅ **Completado (alcance práctico)** *(2A ✅ #16, #20, #21, #26; 2B ✅ #18, #19, #22, #23 Py; 2C ✅ #23 Rust, #24, #27 Rust; 2D ✅ #25; 2E ✅ #27 Qt + fix preview Meteoros; #17 ✅; cargas síncronas restantes en meteoros/startrails/web-export diferidas)* | `cargo test --lib` 23/23 (`naga`), `cargo clippy -D correctness`, `maturin develop --release`, `pytest` 144/144 ([2A](../tests/test_audit_part2a.py)), 82/82 + 213/213 ([2B](../tests/test_audit_part2b.py)), 57/57 + 39/39 ([2C](../tests/test_audit_part2c.py)), 8/8 ([2D](../tests/test_audit_part2d.py)), 13/13 + 313/313 GUI ([2E](../tests/test_audit_part2e.py)) |
| **Bloque 4 (P3)** | Refactorizaciones estructurales (Core/Rust y GUI por separado) | ✅ **Completado (alcance práctico)** *(4.1–4.3 ✅, 5.1a/b/c ✅, 5.2–5.5 ✅ 2026-12-19; 5.1d y splits cosméticos 5.4 diferidos)* | `cargo test --lib` 23/23 (0 warnings, `naga 25.0.1`), `cargo clippy -D correctness`, `maturin develop --release`, `pytest` 848/848 + 5.1a/b/c ([5.1a](../tests/test_audit_part5_1a.py), [5.1b](../tests/test_audit_part5_1b.py), [5.1c](../tests/test_audit_part5_1c.py)), 5.2a/b/c ([5.2a](../tests/test_audit_part5_2a.py), [5.2b](../tests/test_audit_part5_2b.py), [5.2c](../tests/test_audit_part5_2c.py)), [5.3](../tests/test_audit_part5_3.py), [5.4](../tests/test_audit_part5_4.py), [5.5a](../tests/test_audit_part5_5a.py), [5.5b](../tests/test_audit_part5_5b.py) |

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


### B. Revelador y GUI (Bugs Funcionales y de Precisión)


11. ✅ **Ajuste Kappa de Configuración ignorado + parámetros de guardado TIFF/ICC descartados en `**kwargs`** ([tab_settings.py](../gui/tab_settings.py#L1072), [config_manager.py](../core/config_manager.py#L226-L270), [tab_eclipse_collage.py](../gui/tab_eclipse_collage.py#L1578), [tab_meteors.py](../gui/tab_meteors.py#L2648))
    - **Solución aplicada:** Sincronizados `default_kappa` y `kappa`, escritura atómica + lock en `config_manager.py`, eliminado `**kwargs` silencioso en `save_tiff_with_icc` y corregidos los llamadores de collage (`uint16`) y meteoros (`color_space="srgb"`).

12. ✅ **Bugs de sincronización en Revelador y QSS roto en rutas con espacios/paréntesis**
    - ✅ [history_presets.py](../gui/developer/history_presets.py#L1304): corregido signo negativo en `gnd_bp_val`.
    - ✅ [render_engine.py](../gui/developer/render_engine.py#L769-L788): clave de caché lee `dust_spots`/`dust_mode` desde `developer_state`.
    - ✅ [io_project_manager.py](../gui/developer/io_project_manager.py#L584): Plate Solving lee `active_filepath`.
    - ✅ [developer_state.py](../gui/developer/developer_state.py) + [render_engine.py](../gui/developer/render_engine.py): `DeveloperState.is_lut_preview_compatible()` valida todos los parámetros post-lineales y `current_mask` para `curve_rgb`, `ghs_color_mode == "luma"`, curvas `hue_sat`/`luma_sat`, enfoque, ondículas, claridad/textura, anti-halo y `dust_visualize` (Parte 5.1a).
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
| **16** | [lens_profiles.py](../core/lens_profiles.py#L920-L1055) + `lens_correction.rs` | ✅ *(2026-12-19, 2A)* `_GRID_CACHE` acotado por presupuesto de bytes (`1.5 GB`, máx. 8 entradas LRU) + `clear_lens_grid_cache()`. | Evita picos >10 GB retenidos. | Completado en Parte 2A ([test_audit_part2a.py](../tests/test_audit_part2a.py)). |
| **17** | [viewer_io.py](../core/viewer_io.py#L149-L168) | ✅ *(2026-12-18)* `extract_file_metadata` ya lee solo `project.json` del ZIP `.devloom` con `zipfile.ZipFile` sin decodificar PNG 16-bit (`read_devloom_project_rs` eliminado de metadatos). | <1 ms, 0 MB (antes cientos de MB – 2 GB). | Completado en Parte 4.2a ([test_audit_part4_2.py](../tests/test_audit_part4_2.py)). |
| **18** | [main_window.py](../gui/main_window.py#L268-L355) + pestañas | ✅ *(2026-12-19, 2B)* Eliminada precarga forzada de pestañas 2..8 (se mantienen Apilador `0` y Revelador `1` al arrancar; `2..8` bajo demanda al hacer clic); añadido hook `_on_tab_changed` / `on_tab_deactivated()` (limpia cachés recreables, VRAM, ONNX y rejillas ópticas sin perder trabajo del usuario); purga automática de `ViewerTab._active_tasks` al terminar/fallar; limpieza en `closeEvent`. | Sin 7 tirones al arrancar ni fuga en Visor; liberación automática al cambiar de módulo. | Completado en Parte 2B ([test_audit_part2b.py](../tests/test_audit_part2b.py)). |
| **19** | [tab_developer.py](../gui/tab_developer.py#L1785-L1855) + [history_presets.py](../gui/developer/history_presets.py#L169-L212) | ✅ *(2026-12-19, 2B)* Presupuesto de RAM (`MAX_UNDO_RAM_BYTES = 1.5 GB`) en `undo_stack`/`redo_stack` preservando continuidad y al menos 1 snapshot pesado reciente; limpieza automática de `sn_worker`, `ai_denoise_worker` y `ground_ai_denoise_worker` (`img_rgb = None`, `deleteLater()`, `= None`) en `finished`; limpiado `_cache_starless_pre_img` en `_invalidate_pipeline_caches()`. | Fin de crecimiento ilimitado de Undo y fugas de 500 MB–1.5 GB tras IA. | Completado en Parte 2B ([test_audit_part2b.py](../tests/test_audit_part2b.py)). |
| **20** | [stacking.py](../core/stacking.py#L172-L173), [stacking.py](../core/stacking.py#L1537-L1713) | ✅ *(2026-12-19, 2A)* `dark_pedestal`/`bias_pedestal` precalculados una vez por sesión (`worker.py`, `startrails.py`); `stream_stack_auto` alimenta Rayon sin sobresuscripción (prefetch I/O de 1 hilo en modo archivo); `focus_stack_ground_frames` borra `fstack_*.bin` en `finally`. | Sin 4× RAM/contención Rayon ni GB huérfanos en disco. | Completado en Parte 2A ([test_audit_part2a.py](../tests/test_audit_part2a.py)). |
| **21** | [dust.py](../core/dust.py#L201-L485) | ✅ *(2026-12-19, 2A)* `apply_dust_healing` copia `img` y calcula `_to_luma` una sola vez, curando in-place y actualizando solo el recorte local de luma por mota. | Elimina ~27 GB de tráfico transitorio en 50 motas. | Completado en Parte 2A ([test_audit_part2a.py](../tests/test_audit_part2a.py)). |
| **22** | [ai_denoise.py](../core/ai_denoise.py#L545-L600) + [onnx_runtime.py](../core/onnx_runtime.py#L29-L47) | ✅ *(2026-12-19, 2B)* Liberados explícitamente temporales intermedios (`small_in`, `small_mask`, `y_orig`, `g1`, `g2`, `d_hf`, `hf_mask`) tras su uso en `ai_denoise.py` y conectado `clear_session_cache()` en `DeveloperTab.on_tab_deactivated()` (cuando no hay IA activa) y `MainWindow.closeEvent`. | Libera temporales y 300–800 MB de VRAM/RAM ONNX al cambiar de módulo o cerrar. | Completado en Parte 2B ([test_audit_part2b.py](../tests/test_audit_part2b.py)). |
| **23** | [psd_writer.rs](../astroloom_rs/src/psd_writer.rs#L99-L380) + [io_project_manager.py](../gui/developer/io_project_manager.py#L215-L230) | ✅ *(2026-12-19, 2B+2C)* `psd_writer.rs` escribe en streaming directo con soporte **PSB v2** y libera el GIL durante `extract_2d_channel`/`extract_rgb3_channels`; `io_project_manager.py` limita paralelismo (`1` hilo ≥30 MP, máx. `2` <30 MP). | Eliminados 3–4 GB en `layer_info_buf`, picos ×4 al exportar capas PSD y bloqueo de GIL en conversión RGB. | Completado en Partes 2B–2C ([test_audit_part2c.py](../tests/test_audit_part2c.py)). |
| **24** | [stacking.rs](../astroloom_rs/src/stacking.rs#L38-L235) + [nafe.rs](../astroloom_rs/src/eclipse/nafe.rs#L323-L370) | ✅ *(2026-12-19, 2C)* `stacking.rs` usa `for_each_init` en Rayon reutilizando buffers por hilo cuando `n_frames > 128` (cero mallocs por píxel); `nafe.rs` procesa niveles secuencialmente en streaming con solo 2 buffers (`prev_buf`/`cur_buf`) y Rayon solo dentro de cada paso/FFT. | Eliminados 48M mallocs en lotes >128 tomas y picos >4 GB / Rayon anidado en NAFE. | Completado en Parte 2C ([test_audit_part2c.py](../tests/test_audit_part2c.py)). |
| **25** | [stages_fx.rs](../astroloom_rs/src/gpu/kernels/stages_fx.rs#L148-L555) + [chain.rs](../astroloom_rs/src/gpu/kernels/chain.rs#L192-L670) + [sharpen_and_fx.wgsl](../astroloom_rs/src/gpu/shaders/sharpen_and_fx.wgsl#L540-L625) | ✅ *(2026-12-19, 2D)* `encode_guided_log_clarity_texture` recicla 1 único `glc_blur_tmp` en las 22 pasadas (`16 box1` + `6 gauss1`) y reutiliza `mean_i`/`mean_ii` en vez de `ma`/`mb`; `encode_usm` recicla 1 `usm_gauss_tmp` en sus 3 gaussianas; `run_chunked_chain_inner` extrae `encode_curves_and_contrast` y continúa desde `p_cur` sin repetir Stage 0/estirado en el proxy 1600 px; `box_blur_1ch_h`/`v` usan `var<workgroup>` (`fx_h_tile` ≤ r=128, `fx_v_tile` ≤ r=64) siguiendo el patrón de `clarity.wgsl`. | 2–4× menos VRAM scratch, proxy 1600 px único y menos lecturas globales en blur. | Completado en Parte 2D ([test_audit_part2d.py](../tests/test_audit_part2d.py)). |
| **26** | [sharpening.py](../core/sharpening.py#L206-L224) + [eclipse/hdr.py](../core/eclipse/hdr.py#L187-L215) + [stretch.py](../core/stretch.py#L472-L480) | ✅ *(2026-12-19, 2A)* Eliminada la primera llamada muerta a `self_guided_filter_rs` en `apply_texture_clarity`; `subtract_twilight_gradient`, `extract_background_polynomial` y los 7 filtros de `coronal_filters.py` usan vectores 1D `float32` con broadcasting sin mallas 2D `float64` ni `np.indices`. | 2× más rápido en clarity y -3.3 GB pico en fondos. | Completado en Parte 2A ([test_audit_part2a.py](../tests/test_audit_part2a.py)). |
| **27** | **GIL retenido en Rust y UI bloqueada en Qt** | ✅ *(2026-12-19/20, 2C Rust + 2E Qt)* GIL liberado en `psd_writer.rs`, `gpu/mod.rs`, `fits_io.rs`, `project_codec.rs` y `ai_preprocessing.rs`. Qt: `SessionTimelineWidget.update_item_metadata` coalesce las actualizaciones (mapa `path→item` + `QTimer` 80 ms + `flush_pending_updates()`); `PrecisionSliderRow._update_styles` solo re-estila al cruzar el valor por defecto; nuevo helper `run_latest_wins` ([base_worker.py](../gui/base_worker.py)) usado en Apilador (`files_culling.py`), Bracketing de Eclipses (`bracketing.py`) y cielo ancla más cercano del preview de Meteoros (`tab_meteors.py` + `core/meteors.py`, con debounce 100 ms + `sliderReleased`, caché LRU de 8 cielos proxy y conservación de `_is_time_preview_active` al conmutar *Radiante* / *Resaltar Todas*). *(Diferido: `rawpy`/`load_image_as_float32` síncronos en `tab_startrails.py`, `dialog_web_export.py`, `eclipse/processing.py` y otras acciones de `tab_meteors.py`.)* | UI fluida al escanear series, mover sliders y cambiar de toma/instante. | Completado en Parte 2E ([test_audit_part2e.py](../tests/test_audit_part2e.py)). |

---

## Parte 5 — Funcionalidades que Necesitan Refactorización Completa

Estas 6 áreas crecieron poco a poco y hoy multiplican bugs y coste de mantenimiento cada vez que se toca una feature:

1. ✅ **Revelador (`DeveloperTab` + rutas de render) — Alcance práctico completado *(2026-12-19)***
   - ✅ **5.1a (SSOT + LUT 1D #12 + curvas con luminancia/ámbito):** `DeveloperState.stage_keys()` determinista como fuente única de claves de caché en Fit y Tiles ([developer_state.py](../gui/developer/developer_state.py), [render_engine.py](../gui/developer/render_engine.py)), `is_lut_preview_compatible()` cerrando bug #12, y corrección de `Tono vs Sat` / `Luma vs Sat` conservando luminancia `Y` + interpolación lineal + selector de ámbito `Global / Solo Cielo / Solo Suelo` en CPU Rust y GPU WGSL ([test_audit_part5_1a.py](../tests/test_audit_part5_1a.py)).
   - ✅ **5.1b (Unificación de rutas de render):** eliminado `_process_starless_tile` duplicado (delegado en `process_starless_base_array(..., global_stats=...)`), extraídos `is_state_wgpu_eligible()` y `prepare_wgpu_sky_mask()` compartidos entre Fit y Tiles 1:1, y unificados `render_stars_layer()` y `_prepare_export_sky_mask()` entre pipeline y Export PSD/Web ([test_audit_part5_1b.py](../tests/test_audit_part5_1b.py)).
   - ✅ **5.1c (Contrato `BaseDeveloperPanel` y sincronización central):** creada [base_panel.py](../gui/developer/panels/base_panel.py) para los 9 paneles paramétricos (completando `DustPanel.get_state/set_state`), registro único `self._param_panels`, `_sync_state_from_panels()` en [history_presets.py](../gui/developer/history_presets.py), y limpieza completa de marcas de polvo al cambiar de proyecto/imagen ([test_audit_part5_1c.py](../tests/test_audit_part5_1c.py)).
   - ⏸️ **5.1d diferido:** la migración de herencia múltiple de los 6 mixins a composición se pospone para evaluarla junto a Bloque 2 #19 (presupuesto RAM Undo / limpieza de workers IA).

4. ✅ **Motores monolíticos en `core/` — Alcance mínimo aplicado *(Completado 2026-12-19; splits cosméticos diferidos)***
   - ✅ **Calibración Startrails unificada:** [core/startrails.py](../core/startrails.py) delega `build_master_dark`/`build_master_flat` a `create_master_dark`/`create_master_flat` de [core/stacking.py](../core/stacking.py) (con soporte `progress_callback`, `abort_flag` y limpieza de temporales en cancelación) y aplica calibración CFA pre-debayer en RAW + `calibrate_light` en RGB, eliminando el promediado RGB duplicado.
   - ✅ **Promoción `.psd → .psb` propagada en todos los exportadores:** corregido `FileNotFoundError` en [core/eclipse/psd_export.py](../core/eclipse/psd_export.py) al leer `os.path.getsize(saved_path)`, y propagada la ruta promovida `.psb` en [core/meteors.py](../core/meteors.py), [core/eclipse_collage.py](../core/eclipse_collage.py), [gui/tab_meteors.py](../gui/tab_meteors.py), [gui/tab_eclipse_collage.py](../gui/tab_eclipse_collage.py) y [gui/tab_startrails.py](../gui/tab_startrails.py). Verificado en [test_audit_part5_4.py](../tests/test_audit_part5_4.py) (29/29 pasados incluyendo suites relacionadas y UI headless).
   - ⏸️ **Diferido:** la división en subpaquetes de `stacking.py`, `meteors.py`, `panorama/stitcher.py` y `eclipse_collage.py` se pospone hasta que se modifiquen por funcionalidad real (prioridad a Bloque 2 P1 y Parte 5.1).


---

**Veredicto:** Base técnica sólida (Rust + `wgpu` + stack ligero), pero con **15 bugs críticos/de precisión o estabilidad** y **picos evitables de 5–10 GB de RAM** que conviene atacar antes de añadir nuevas features.
**Lean posible:** **-2 500 a -3 500 líneas** eliminables de código muerto/duplicado y **-3 imports fantasma** (`cupy`, `torch`, `astropy`).
**No comprobado:** No se ejecutó PyInstaller ni profiling en vivo con ficheros RAW de 45 MP / lotes reales >128 tomas; la prueba interactiva de UI en pantalla para 2A–2D queda pendiente de validación manual del usuario (arranque con pestañas 1+2, carga bajo demanda de 3–9, cambio de pestaña y RAM, Claridad/Textura/USM/Ondículas en GPU Fit + tiles 1:1, Undo/Redo mixto, IA, PSD y cierre limpio).
