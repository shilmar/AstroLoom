# Informe Técnico de Rendimiento, Concurrencia y Memoria — Módulo de Revelado (AstroLoom)

**Fecha de auditoría:** 2026-12-02  
**Alcance revisado:** `gui/tab_developer.py`, `gui/developer/*`, `gui/canvas.py`, `gui/widgets/mask_layers*`, `gui/dialog_presets.py`, `core/*` asociados al Revelado y kernels Rust `astroloom_rs/src/*`.  
**Estado de progreso:** Bloques 1, 2 (2A, 2B, 2C), 3 y **4A (4.1, 4.3, 4.4 de RAM)** completados y verificados; quedan pendientes dentro del Bloque 4 únicamente **4.2 (`undo_stack` híbrido)** y **4.5 (opt. selectivas 2D / `raw_linear_starless`)**.

---

## 0. Decisiones de diseño acordadas con el usuario

1. **Exactitud matemática vs fluidez interactiva:** Se permite una ligera variación matemática **únicamente durante el arrastre activo de deslizadores** (*scrubbing*); al soltar el deslizador, confirmar controles y en la exportación final se exige **exactitud matemática completa** (y corregir divergencias de diseño como la del contraste en el fast-path LUT frente al pipeline real).
2. **Gestión de RAM del historial (`undo_stack`):** Se aprueba mantener una cola acotada en memoria (p. ej. **5–10 pasos recientes**) y **volcar a disco** los pasos pesados más antiguos (o bloques cada 5 pasos) en imágenes de alta resolución.
3. **Caché de modelos ONNX:**
   - **StarNet v2:** Mantener `use_cache=False` (descargar sesión tras cada ejecución para liberar VRAM inmediatamente).
   - **NAFNet Denoise:** Mantener sesión cacheada en memoria (`use_cache=True`) para reutilización rápida entre ajustes de cielo/suelo.
4. **Prioridad de ejecución:** Atacar primero el **Punto 1: Menor sensación de bloqueo al usuario (Desbloqueo del hilo UI Qt)**.

---

## 1. Línea base cuantitativa (Benchmark sintético 24 MP)

Mediciones realizadas sin modificar el código de producción mediante script diagnóstico aislado (`bench_developer.py`) en CPU de **16 hilos lógicos**, imagen sintética **24 MP (`4000x6000x3`, float32)** y su **preview (`1067x1600x3`)**:

| Escenario / Operación | Preview (`1067x1600`) | Full-Res 24 MP (`4000x6000`) | Notas |
|---|---:|---:|---|
| Construcción `ResolutionPyramid` (4 niveles) | — | **10.1 ms** | `303.6 MB` totales (`levels[3]` de `1.90 MB` sin uso) |
| Pipeline básico (`MTF + WB + Sat + Clarity + Sharp`) | **63.6 ms** | **777.0 ms** | — |
| Pipeline pesado (`LP + Deconv 16 + Wavelets + Orton + Denoise + Gnd + DustVis`) | **333.3 ms** | **5256.7 ms** | `linear=101.9 / 1281.3`, `stretch=1.3 / 14.0`, `tone=34.4 / 442.5`, `spatial=110.8 / 2153.5`, `comp/dust=84.9 / 1365.4 ms` |
| Bloqueo síncrono Starless (`auto_stretch + clarity + dehaze + wavelets`) | **37.6 ms** | **471.5 ms** | Ejecutado en hilo UI antes del worker async |
| Deconvolución R-L (20 iters, Moffat `23x23`, FFT) | **89.6 ms** (`step=20`) vs **164.4 ms** (`step=2`) | — | Tile `1024x1024`: **45.6 ms** vs **95.0 ms** (`2.09x` slowdown), **`max_abs_diff = 0.00e+00`** |
| Zoom 1:1 (8 tiles `512x512`, `pad=100` → `712x712`, `1.93x` px) | — | **175.0 ms** (`workers=4, cv2=16`) | `workers=1`: **318.3 ms**; `workers=4, cv2=1`: **182.2 ms**; `workers=2, cv2=4`: **231.0 ms** |
| Zoom 1:1 al cambiar `contrast_starless_val` (8 tiles) | — | **293.4 ms** | Falta de milestones `linear`/`stretch`/`graded` |
| `apply_parametric_light_pollution` (NumPy puro) | — | **562.9 ms** | `meshgrid`, `exp`, temporales 3D |
| `visualize_dust_spots` (`GaussianBlur` + `repeat`) | **39.9 ms** | **396.3 ms** | Se ejecuta en Etapa 16 en cada render |
| PCC `np.median` + MAD en canal G completo | — | **243.3 ms** | Dos ordenaciones completas + copia |
| 2 copias `uint16` por render de Preview (`_apply_pipeline_on_image`) | **22.36 ms** | — | Ejecutado tras cada render Fit no-scrubbing |
| `compute_live_histogram` | **1.76 ms** | **1.25 ms** | Muestreo con `step` automático |
| Guardado `.devloom` (`write_devloom_project_rs`, 4 arrays 24 MP) | — | **700.5 ms** | Archivo `244.0 MB`; **pico WorkingSet `4066.8 MB` (`+2900.0 MB` sobre `1166.8 MB`)** |
| Lectura `.devloom` (`read_devloom_project_rs`, 4 arrays 24 MP) | — | **491.9 ms** | WorkingSet final `2085.2 MB` |
| Compositor 5 capas c/ `LAYER_KIND_IMAGE` (24 MP) | — | **402.5 ms** | `_SUBCOMPOSITE_CACHE` retuvo **4 entradas = `1098.6 MB` (`+1464.9 MB` RSS)** |
| `prepare_starnet_tiles_rs` (`tiles_4d`, 176 tiles `512x512x3`) | — | **73.0 ms** | RAM tensor `528.0 MB` (`upsample=True` 2x ≈ **`2112.0 MB`**) |
| Divergencia LUT fast-path (`compute_combined_stf_lut`) vs pipeline real | `contrast=+30%`: **`max=0.1984`** | — | `contrast=+60%`: **`max=0.3943`**; `contrast=-40%`: **`max=0.1737`** |

---

## 2. Eje 1 (PRIORIDAD): Menor sensación de bloqueo al usuario (Desbloqueo del hilo UI Qt)

### 2.1. Renderizado en segundo plano bloqueado parcialmente en UI
- **Subtarea 1A — Composición Starless síncrona previa al envío al worker:**  
  En `gui/developer/render_engine.py`:
  - `_compose_active_base(for_export=False)` (líneas ~1262–1290) ejecuta `_process_starless_base` y mezcla estrellas **en el hilo principal de Qt** antes de llamar a `async_pipeline.submit(...)`.
  - `_request_zoom_100_draft_scrub` (líneas ~1648–1691) también ejecuta `_process_starless_base` en el hilo UI antes de `_apply_pipeline_on_image(..., asynchronous=True)`.
  - **Impacto:** Bloquea el hilo UI **37.6 ms** (Preview) hasta **471.5 ms** (si opera sobre base completa) en cada recálculo de estrella/starless, además de romper el caché por `id(target_img)`.
  - **Solución:** Pasar la base cruda / starless / stars y parámetros Starless dentro del paquete del worker (`PipelineWorker`) o pre-componer dentro del hilo worker de `AsyncPipelineManager`, cacheando el resultado con clave de contenido estable y no bloqueando la entrada de eventos Qt.

- **Subtarea 1B — Renders síncronos forzados (`immediate=True` → `synchronous=True`) en interacción de usuario:**  
  En `gui/developer/render_engine.py` (líneas 1074–1080), `update_stretch_preview(immediate=True)` ejecuta `_do_update_stretch_preview(synchronous=True)` bloqueando la UI durante **63–333+ ms** (o más con deconvolución).  
  Lugares donde es puramente interactivo y debería **refinar inmediatamente en segundo plano** (`async` sin esperar `throttle` ni bloquear Qt):
  - `gui/developer/history_presets.py`: `_on_slider_interaction_finished` (línea 493) y `_on_control_committed` (línea 506).
  - `gui/developer/canvas_tools.py`: `_on_canvas_gradient_drag_finished` (línea 2413).
  - Controles de máscara / vista de capa / toggles rápidos que no requieren retorno síncrono bloqueante (a diferencia de exportaciones o tests unitarios que esperan el buffer síncronamente).

### 2.2. Cálculos por tick en paneles de Máscaras y Miniaturas
- **Subtarea 1C — Histograma y miniaturas locales de capa en hilo UI:**  
  - `gui/widgets/mask_layers/local_adjustments_panel.py` (líneas 371–405): `_on_adj_ev_changed`, `_on_adj_contrast_changed`, `_on_adj_shadows_changed`, `_on_adj_highlights_changed` invocan síncronamente `self.update_active_layer_histogram()` → `_get_layer_image_for_histogram(layer)` (`gui/developer/canvas_tools.py:1656-1691`), ejecutando `get_canvas_below_layer` + `compute_effective_layer_mask` + `apply_pre_curve_adjustments` sobre `preview_proxy` (`1600 px`) en cada movimiento del slider antes siquiera de encolar el render del lienzo.
  - `gui/widgets/mask_layers/layer_thumbnails.py` (líneas 277–286): `get_layer_thumbnail_pixmap` para capas de ajuste evalúa `compute_effective_layer_mask` a resolución de `preview_proxy` completa para terminar reduciendo la máscara a `42–75 px` (`THUMB_SPECS`).
  - **Solución:** Para el histograma de capa (`compute_live_histogram` ya muestrea a ~65k píxeles), operar sobre una muestra reescalada máx `256–320 px` + pequeño debounce; para miniaturas de máscara algorítmicas (Luminancia, Color HSV, Gradientes, Suelo/Cielo), reducir primero las entradas al tamaño de miniatura (`2x` para nitidez) antes de llamar a `compute_effective_layer_mask`.

### 2.3. Acciones pesadas full-res ejecutadas síncronamente en hilo UI
- **Subtarea 1D — Desacoplamiento a `QRunnable` / `QThread` con progreso y cancelación:**
  - **Horizonte IA / revelado rápido:** `start_astro_reveal` (`gui/developer/ai_workers_controller.py:857-952`), `_run_horizon_developer` (`gui/developer/canvas_tools.py:1264-1276`), `_detect_horizon_from_image` (`gui/widgets/mask_layers/mask_definition_panels.py:835-853`). Corren `detect_sky_mask_ai` (con `fast_guided_filter` y `_recover_fine_foliage` full-res) en el hilo UI.
  - **Auto-Stretch Starless, PSF y ABE/RBF:** `on_auto_stretch_starless_requested` (`ai_workers_controller.py:668-676`), `on_auto_detect_psf_clicked` (`ai_workers_controller.py:754-758`), `on_extract_background_clicked` / `on_auto_abe_clicked` (`ai_workers_controller.py:1069-1165`).
  - **Herramientas de lienzo full-res:** `_apply_crop` Lanczos4 multi-array (`canvas_tools.py:456-495`) y `_compute_mask_from_scribbles` (`canvas_tools.py:1028-1034`).
  - **Exportación e IO de proyecto:** `export_image`, `export_psd`, `_do_save_project` y `load_project` (`gui/developer/io_project_manager.py:579-759, 899-1177`). Hoy usan `QCoreApplication.processEvents()`, congelando el hilo durante segundos cuando el pipeline full-res (`~5.2 s`) o `write_devloom_project_rs` (`~0.7 s`) se ejecuta.
  - **Galería de Presets:** `PresetManagerDialog.__init__` (`gui/dialog_presets.py:495-566`) renderiza síncronamente todas las miniaturas al abrir el diálogo modal.

---

## 3. Eje 2: Tiempo de ejecución y exactitud matemática

1. **Deconvolución R-L (`core/deconvolution.py:240-260`, `astroloom_rs/src/deconv.rs:179-318, 502-565`):**
   - `abort_flag` fuerza `step=2`, recreando `Fft2dConvolver::new` (planes FFT + PSF FFT) 10 veces para 20 iteraciones (**1.84x–2.09x** más lento, diferencia **`0.00e+00`**).
   - Copias de entrada en líneas 502–551 ocurren bajo Python GIL (`py.allow_threads` empieza en línea 553).
   - Asignación de vectores `scratch` por fila/columna dentro de `for_each` en `Fft2dConvolver`.
   - **Mejora:** Pasar un flag atómico / callback por lote dentro de Rust reutilizando un único `Fft2dConvolver` y pre-alocar `scratch` por hilo (`map_init` / TLS).

2. **Invalidación por `id(target_img)` y milestones en Preview/Tiles:**
   - `gui/developer/render_engine.py:616-617`: `key_pre_lp` usa `id(target_img)`. Cada ajuste de Starless o `stars_val` invalida todo el caché `PipelineBufferCache` aguas abajo.
   - `gui/developer/render_engine.py:908-911, 1018-1021`: dos conversiones `uint16` completas en cada render Fit no-scrubbing (**22.36 ms**) además de duplicar buffers en 11 atributos espejo de instancia.
   - `gui/developer/tile_engine.py:438-445`: `render_single_tile` solo consulta milestones `spatial` y `stars`; cambiar contraste, curvas o estirado en Zoom 1:1 recalcula todo desde `linear` (**293.4 ms** medidos para 8 tiles al mover contraste).
   - `gui/developer/tile_engine.py:186-201`: `pad_margin` escala hasta `256 px`, convirtiendo un tile `512x512` en `1024x1024` (**4.00x** píxeles) y reduciendo la capacidad de `milestone_max_bytes` (`192 MB`) a ~15 tiles `spatial`.

3. **Kernels pendientes de optimización en Python / Rust:**
   - `core/light_pollution.py:80-169` (`562.9 ms` a 24 MP): evaluar un kernel Rust fusionado (o reuso de malla / evaluador en 1 pasada).
   - `core/dust.py:436-465` (`396.3 ms` a 24 MP): `visualize_dust_spots` re-ejecuta un blur gaussiano enorme en cada evaluación; cachear `(luma - blurred)` independientemente del `threshold`.
   - `core/pcc.py:35-40` (`243.3 ms` a 24 MP): reemplazar las dos medianas completas de todo el canal G por submuestreo estratificado o `select_nth_unstable` en Rust (para estimación de ruido de fondo en PCC).
   - `gui/developer/pipeline_stages.py:503-575`: corregir doble aplicación de Orton cuando `mask_layers=None` (`apply_mask_layers=False` en exportación PSD `_render_starless`).
   - `gui/developer/pipeline_stages.py:656-706`: compartir luminancia 2D entre `compute_edge_mask`, `apply_unsharp_mask` y `realce_multiescala_ondiculas`.
   - `astroloom_rs/src/developer.rs:323-396` y `spatial_filters.rs:186-309`: paralelizar conteos/muestreos/transposiciones y mover fuera del GIL en `auto_stretch_adaptive_starless_rs`.

4. **Corrección matemática en `core/display_transfer.py`:**
   - Alinear `compute_combined_stf_lut` (que usa `np.tan` con pivote `0.5`) con la sigmoide normalizada con pivote `0.35` de `adjust_contrast_masked_rs` / `adjust_contrast`, eliminando el salto visual de hasta **`0.394`** al soltar el deslizador de contraste. (Durante el arrastre el usuario acepta ligera variación si se usa LUT 16-bit, pero usar la fórmula exacta en LUT 1D cuesta idéntico tiempo).

---

## 4. Eje 3: Paralelización (CPU, GPU/ONNX y Exportación)

1. **Batching en ONNX (`core/starnet_onnx.py` y `core/ai_denoise.py`):** Evaluar inferencia por micro-lotes (si el grafo soporta `batch > 1`) o solapamiento de preparación/acumulación con inferencia DirectML para reducir sobrecoste de 176–704 llamadas síncronas `batch=1`.
2. **Deconvolución RGB (`core/deconvolution.py:262-265`):** Paralelizar canales R/G/B si se reutiliza el plan FFT en Rust cuando `luminance_only=False`.
3. **Exportación PSD (`gui/developer/io_project_manager.py:620-735`):** Evitar lanzar 4 pipelines full-res totalmente independientes sin caché compartida (`is_preview=False` desactiva `buffer_cache`), compartiendo las etapas comunes `linear`/`stretch`/`graded`.

---

## 5. Eje 4: Reducción del consumo de RAM

1. **`_SUBCOMPOSITE_CACHE` y `_REFINED_MASK_CACHE` (`core/mask_layers.py:1337-1435`):**  
   Añadir límite estricto en **bytes** (`LRU` con `move_to_end`) y clave segura (evitando `id(composite_image)` por colisión tras GC); desactivar o evictar inmediatamente al finalizar exportaciones full-res. (Evita retener **~1.1 GB** por cada render multicapa de 24 MP).
2. **`undo_stack` híbrido RAM + Disco (`gui/developer/history_presets.py`):**  
   Mantener **5–10 snapshots pesados recientes en RAM** y serializar/descargar a almacenamiento temporal los pasos anteriores para evitar crecimientos de 4–10+ GB en sesiones largas a 24–60 MP.
3. **Streaming en `.devloom` (`astroloom_rs/src/project_codec.rs`):**  
   Limitar concurrencia de codificación/decodificación PNG por lotes acotados (p. ej. 1–2 arrays en paralelo o streaming al `ZipWriter`) para eliminar el pico observado de **`+2900 MB`** al guardar 4 capas 24 MP.
4. **Streaming de bloques en StarNet ONNX (`core/starnet_onnx.py`):**  
   Evitar construir el tensor completo `tiles_4d` (`528 MB` a 24 MP 1x; **`~2.1 GB`** con `upsample=True` 2x) procesando ventanas en chunks de 8–16 teselas directo hacia el acumulador.
5. **Máscaras 2D nativas y eliminación de copias:**  
   Evitar expandir máscaras `(H, W)` a `(H, W, 3)` (`+183 MB` por copia a 24 MP), aplicar *copy-on-write* para `raw_linear_starless` hasta que se estire (`ai_workers_controller.py:162`), suprimir caches espejo redundantes en `render_engine.py`, y bajar `ResolutionPyramid` a `max_levels=3`.

---

## 6. Plan de ataque: Bloque 1 (Desbloqueo del hilo UI Qt)

| Subtarea | Objetivo concreto | Archivos principales | Estado |
|---|---|---|---|
| **1A** | Mover `_process_starless_base` / composición base fuera del hilo UI dentro del worker asíncrono (`_do_update_stretch_preview(synchronous=False)` y scrub zoom) con clave estable y bypass en modo `Estrellas` | `gui/developer/pipeline_stages.py`, `gui/developer/async_worker.py`, `gui/developer/render_engine.py` | **Completado** |
| **1B** | Sustituir renders síncronos (`immediate=True`) tras soltar sliders / confirmar controles / gradientes / timeout de refinamiento por refinamiento asíncrono sin retardo de throttle (`immediate=True, synchronous=False`) | `gui/developer/render_engine.py`, `gui/developer/history_presets.py`, `gui/developer/canvas_tools.py` | **Completado** |
| **1C** | Desacoplar histograma activo de capa (`local_adjustments_panel` / `_get_layer_image_for_histogram`) usando muestra reducida (`256x256`) + debounce (`80 ms`), y evaluar miniaturas de máscaras algorítmicas sobre proxies reducidos | `gui/widgets/mask_layers/local_adjustments_panel.py`, `gui/widgets/mask_layers/layer_thumbnails.py`, `gui/developer/canvas_tools.py` | **Completado** |
| **1D (Núcleo + Guardado/Horizonte Ráster)** | Mover a `CallableTaskWorker(QThread)` acciones pesadas: ABE/RBF/Polinomial, Auto-PSF, Trazos de máscara, Horizonte IA, `export_image` (TIFF/PNG/JPEG/PSD), `_do_save_project` y `_detect_horizon_from_image` (con `QEventLoop` + bloqueo reentrante), además de miniaturas incrementales en `PresetManagerDialog` | `gui/developer/async_worker.py`, `gui/developer/ai_workers_controller.py`, `gui/developer/canvas_tools.py`, `gui/developer/io_project_manager.py`, `gui/widgets/mask_layers/mask_definition_panels.py`, `gui/dialog_presets.py` | **Completado** |
| **1D (Restante)** | Desacoplar otras operaciones bloqueantes (`load_project`, `start_astro_reveal`, `_apply_crop`). *(`on_auto_stretch_starless_requested` omitido por petición del usuario)* | `gui/developer/io_project_manager.py`, `gui/developer/ai_workers_controller.py`, `gui/developer/canvas_tools.py` | **Pendiente (requiere decisión UI/contrato)** |

---

## 7. Registro de cambios realizados en Bloque 1 y Pruebas

### Cambios aplicados
1. **`gui/developer/pipeline_stages.py` (`process_starless_base_array`) & `gui/developer/async_worker.py` (`PipelineWorker`, `CallableTaskWorker`):**  
   - Se extrajo el preprocesado lineal Starless a `process_starless_base_array` (puro/thread-safe) reutilizado tanto en síncrono como en `PipelineWorker.run()`.  
   - `PipelineWorker` ejecuta el preprocesado y mezcla Starless/Estrellas en `QThreadPool` cuando `_cache_starless_linear` no tiene acierto previo, sin bloquear Qt.
   - Se añadió `CallableTaskWorker(QThread)` con señales `progress_changed`, `finished_success` y `error_occurred`.
2. **`gui/developer/render_engine.py`, `history_presets.py`, `canvas_tools.py`:**  
   - `_select_base_inputs` y `_build_async_starless_mix` preparan entradas sin computar filtros Starless en UI en la ruta asíncrona ni en `_request_zoom_100_draft_scrub`. `view_layer_mode == 2` omite `_process_starless_base`.  
   - `update_stretch_preview(immediate=False, synchronous=None)` permite disparo inmediato no bloqueante (`synchronous=False`) desde `_on_slider_interaction_finished`, `_on_control_committed`, `_on_refine_preview_timeout` y `_on_canvas_gradient_drag_finished`, manteniendo `synchronous=True` para cargas iniciales y tests.
3. **`gui/widgets/mask_layers/local_adjustments_panel.py`, `layer_thumbnails.py`, `canvas_tools.py`:**  
   - `LocalAdjustmentsPanel` aplica debounce (`80 ms`) al histograma de capa durante el arrastre y solicita `target_size=(256, 256)`.  
   - `_get_layer_image_for_histogram` respeta `target_size` en todas las ramas de capa antes de aplicar estirados/ajustes/máscaras.  
   - `get_layer_thumbnail_pixmap` evalúa máscaras algorítmicas sobre proxies reducidos (`max(tw*2, 96)`) en lugar de `1600 px`.
4. **`gui/developer/ai_workers_controller.py`, `canvas_tools.py`, `io_project_manager.py`, `mask_definition_panels.py`, `dialog_presets.py`:**  
   - `on_extract_background_clicked`, `on_auto_abe_clicked`, `on_auto_detect_psf_clicked`, `_compute_mask_from_scribbles` y `_run_horizon_developer` ejecutan su cálculo en `CallableTaskWorker` con barra de progreso y bloqueo seguro de botones.  
   - `export_image` captura el snapshot de Qt en el hilo principal y ejecuta `_execute_export_job` (compuesto + pipeline + TIFF/PNG/JPEG/PSD) en `CallableTaskWorker`.  
   - `_do_save_project` captura instantáneas seguras en hilo UI (incluyendo `shallow_snapshot()` de capas) y ejecuta la detección de recorte + `save_devloom_project` en `CallableTaskWorker` bombeado por `QEventLoop`, con guarda `_is_saving_project` ante acciones concurrentes (`load_image_direct`, `export_image`, `open_project_dialog`, `load_project`).
   - `_detect_horizon_from_image` (usado desde `_apply_raster_horizon_mask`) ejecuta `auto_detect_sky_mask` y su fallback algorítmico en `CallableTaskWorker` con `QEventLoop`, deshabilitando botones ráster y evitando reentradas durante la espera.
   - `PresetManagerDialog._refresh_presets` muestra las tarjetas de inmediato y genera miniaturas incrementalmente vía `QTimer.singleShot(0, ...)`.

### Cobertura de tests
- Nuevo archivo de pruebas: `tests/test_developer_ui_unblock.py` (subtareas 1A, 1B, 1C y 1D, incluyendo `_do_save_project` y `_detect_horizon_from_image` en capa ráster).

### Pruebas manuales de UI recomendadas al usuario
1. Abrir una toma de **24+ MP con capas StarNet activas**, activar **Claridad / Dehaze / Ondículas / Orton** y arrastrar sliders y soltarlos repetidamente (tanto en vista Fit como en Zoom 1:1): validar suavidad sin micro-tirones al soltar ni al disparar el refinamiento a 350 ms.
2. En **Sección 9 (Capas)** con la **curva tonal desplegada**, arrastrar rápido Exposición/Contraste/Claridad locales y comprobar que los sliders no se traban y el histograma se actualiza al instante tras detenerse.
3. Probar **ABE 1-clic / Extracción RBF**, **Auto-PSF**, **Detección de horizonte / Trazos**, **Detección de horizonte en capa Ráster**, **Guardar proyecto (`Ctrl+S`)** y **Exportar TIFF/PSD** observando que la ventana sigue respondiendo (sin "No responde"), actualiza la barra de progreso y al finalizar los resultados/undo son correctos.
4. Abrir **Galería de Presets** y comprobar apertura instantánea e hidratación progresiva de miniaturas.

---

## 8. Plan de ataque y registro de cambios: Bloque 2 (Tiempo de ejecución y exactitud matemática)

| Subbloque | Objetivo concreto | Archivos principales | Estado |
|---|---|---|---|
| **2A** | Estabilizar claves `key_pre_lp` / `key_stars` (sin invalidación espuria por `id(target_img)`), eliminar copia muerta `_cache_ms_stars_u16` y diferir `_cache_ms_linear_u16` a evaluación perezosa en `_get_lut_source_u16`, unificar actualización de hitos (`_store_preview_milestones`), añadir hitos `linear` y `graded` a `render_single_tile` / `_build_tile_context`, y ajustar `compute_tile_pad_margin` dinámico (`0..192 px`) | `gui/developer/render_engine.py`, `gui/developer/tile_engine.py`, `gui/tab_developer.py` | **Completado** |
| **2B** | Alinear fórmula sigmoide de `compute_combined_stf_lut` (`core/display_transfer.py`) con `adjust_contrast`, corregir doble Orton cuando `mask_layers=None`, compartir luminancia 2D en USM (`core/sharpening.py` + `pipeline_stages.py`) y cachear `(luma - blurred)` en `visualize_dust_spots` (`core/dust.py`) | `core/display_transfer.py`, `core/sharpening.py`, `gui/developer/pipeline_stages.py`, `core/dust.py` | **Completado** |
| **2C** | Cancelación interna + TLS por hilo en deconvolución R-L Rust (`deconv.rs` / `core/deconvolution.py`), kernel Rust fusionado para contaminación lumínica (`apply_parametric_light_pollution_rs` + `core/light_pollution.py`), `estimate_background_median_mad_rs` (`select_nth_unstable` en `photometry.rs` + `core/pcc.py`), muestreo sin GIL en `developer.rs` y copias/transposiciones paralelas en `spatial_filters.rs` + guarda teardown en `common.py` | `astroloom_rs/src/*`, `core/deconvolution.py`, `core/light_pollution.py`, `core/pcc.py`, `gui/widgets/mask_layers/common.py` | **Completado** |

### Detalle de cambios aplicados en Subbloque 2A
1. **`gui/developer/render_engine.py` & `gui/tab_developer.py`:**
   - `_apply_pipeline_on_image` calcula `base_key` y `mask_key` estables para StarNet síncrono y recortes Zoom 1:1 en lugar de depender de `id(target_img)` de arrays temporales; además excluye `star_intensity` de `starless_identity` cuando hay capas de imagen activas.
   - Se eliminó el cálculo ansioso de `_cache_ms_stars_u16` (sin lectores) y `_cache_ms_linear_u16` en cada render Fit; `_get_lut_source_u16()` convierte `_cache_ms_linear_img` a `uint16` bajo demanda únicamente cuando se arrastra un slider LUT y reutiliza la conversión mientras `_cache_ms_linear_key` coincide.
   - `_store_preview_milestones()` centraliza el guardado sin retener copias redundantes en espejo ya alojadas en `PipelineBufferCache`.
2. **`gui/developer/tile_engine.py` & `_build_tile_context`:**
   - `TileContext` y `_build_tile_context` incorporan `stretch_key` y `graded_key` (incluyendo `dust_visualize`, `gnd_dn_val` e identidad AI de suelo) y `render_single_tile` reutiliza hitos `spatial`, `graded`, `stretch` y `linear` para omitir `run_linear_stage` y `run_tone_and_contrast_stage` al cambiar sliders tardíos.
   - `compute_tile_pad_margin` escala dinámicamente desde `0 px` (renders puramente pixel-a-pixel), `32 px` (sharpen/claridad/deconv/denoise/capas locales con blur o claridad), `64 px` (dehaze/ondículas/dust_visualize) hasta `[48, 192] px` (`2.0 * radius`) para Orton/StarDiff.
3. **Pruebas:** Nuevo archivo de pruebas `tests/test_developer_phase2a.py` (conversión perezosa LUT `uint16`, claves estables `key_pre_lp`, hitos `linear`/`graded` en teselas y `pad_margin` dinámico sin costuras).

### Detalle de cambios aplicados en Subbloque 2B
1. **`core/display_transfer.py`:**
   - `compute_combined_stf_lut` usa `adjust_contrast(..., pivot=contrast_pivot)` (sigmoide normalizada con pivote `0.35` por defecto, idéntica a `adjust_contrast` y `adjust_contrast_masked_rs`), eliminando la divergencia visual de hasta `0.394` al soltar el deslizador de contraste.
2. **`gui/developer/pipeline_stages.py` & `core/sharpening.py`:**
   - Etapa 11 (Orton) se omite siempre que `image_starless is not None` porque `process_starless_base_array` ya aplicó Orton sobre Starless, corrigiendo la doble aplicación cuando `mask_layers` es `None` o vacío (incluyendo exportación PSD `_render_starless`).
   - `_extract_sharpening_luma` / `precomputed_luma` comparten la extracción de luminancia 2D entre `compute_edge_mask` y `apply_unsharp_mask` (etapa 14b).
3. **`core/dust.py`:**
   - `visualize_dust_spots` cachea `|luma - blurred|` (LRU de 2 entradas protegido por `Lock` con hash blake2b submuestreado), evitando recalcular `_to_luma` y `GaussianBlur` al ajustar el umbral de inspección.
4. **Pruebas:** Nuevo archivo de pruebas `tests/test_developer_phase2b.py`.

### Detalle de cambios aplicados en Subbloque 2C (compilación `astroloom_rs 0.20.0`)
1. **`astroloom_rs/src/deconv.rs` & `core/deconvolution.py`:**
   - `Fft2dConvolver::convolve` pre-aloca buffers `scratch` por hilo (`for_each_init`) y `richardson_lucy_deconv_rs` ejecuta la copia inicial con Rayon dentro de `py.allow_threads` junto a `step_callback` opcional para progreso/cancelación (`InterruptedError`) sin recrear planes FFT cada 2 iteraciones (`1024x1024` 20 iters c/ `abort_flag`: **95.0 ms → 69.0 ms**).
2. **`astroloom_rs/src/developer.rs` & `core/light_pollution.py`:**
   - Añadido kernel fusionado Rayon `apply_parametric_light_pollution_rs` evaluado analíticamente sin matrices `meshgrid` ni temporales 3D (`24 MP`: **562.9 ms → 31.4 ms**, **~17.9x**).
   - Movido el conteo y muestreo de píxeles en `auto_stretch_adaptive_starless_rs` dentro de `py.allow_threads`.
3. **`astroloom_rs/src/photometry.rs`, `core/pcc.py`, `astroloom_rs/src/spatial_filters.rs` & `gui/widgets/mask_layers/common.py`:**
   - Añadido `estimate_background_median_mad_rs` usando `select_nth_unstable` sin copiar `green` ni ordenar completo (`24 MP`: **243.3 ms → 13.1 ms**, **~18.6x**).
   - Paralelizadas copias y transposiciones internas de `suppress_cmos_banding_rs` con Rayon.
   - Protegido `_GroupBoxResetPositioner.eventFilter` frente a eventos tardíos durante destrucción Qt en `common.py`.
4. **Pruebas:** Nuevo archivo de pruebas `tests/test_developer_phase2c.py`.

---

## 9. Plan de ataque y registro de cambios: Bloque 3 (Paralelización CPU, GPU/ONNX y PSD)

1. **`gui/developer/io_project_manager.py` (Exportación PSD):**
   - `_execute_export_job` solicita `return_milestones=True` al renderizar el compuesto principal PSD para reutilizar `shared_spatial` en `_render_base` / `_render_starless` cuando comparten imagen y máscara (`full_mask is None`).
   - `_render_starless` reutiliza `proc_sl` ya calculado evitando duplicar `process_starless_base_array` full-res.
2. **`astroloom_rs/src/deconv.rs` & `core/deconvolution.py` (Deconvolución RGB `luminance_only=False`):**
   - Añadido `richardson_lucy_deconv_rgb_rs` compartiendo un único `Fft2dConvolver` (planes FFT + espectro PSF + buffers temporales) entre R, G y B sin contención Rayon ni triple pico de memoria FFT.
3. **`core/starnet_onnx.py` & `core/ai_denoise.py` (Inferencia ONNX):**
   - Soporte de micro-lotes (`batch_size=4`) cuando la entrada del grafo ONNX declara eje batch dinámico, con degradación automática e instantánea a `batch_size=1` si la sesión/DirectML rechaza `batch > 1`.
   - En `_run_single_scale_tiled` (NAFNet), el post-procesado CPU (`np.transpose` + `accumulate_tile_hann_inplace_rs`) se solapa con la siguiente llamada `session.run` mediante `ThreadPoolExecutor(max_workers=1)` sin condiciones de carrera en los acumuladores.
4. **Pruebas:** Nuevo archivo de pruebas `tests/test_developer_phase3.py`.

---

## 10. Plan de ataque y registro de cambios: Bloque 4A (Reducción de RAM: 4.1, 4.3 y 4.4)

1. **`core/mask_layers.py`, `gui/developer/pipeline_stages.py` & `gui/developer/pipeline.py` (Subbloque 4.1 — Cachés LRU con presupuesto en bytes):**
   - `_SUBCOMPOSITE_CACHE` y `_REFINED_MASK_CACHE` pasan a `OrderedDict` LRU real (`move_to_end()`) con tracking de bytes (`_CACHE_BYTES`) y techos calibrados para cargas interactivas (`1600 px` / tiles Zoom 1:1): **`256 MiB`** para subcompuestos (`~12` previews a `~20.5 MB` o `~26` tiles) y **`96 MiB`** para máscaras refinadas (`~14` máscaras preview a `~6.8 MB`).
   - Tensores individuales `> 50%` del presupuesto (`> 128 MiB` en subcompuesto o `> 48 MiB` en máscara, i.e. exportaciones full-res `>= 12 MP`) se omiten para no expulsar la caché interactiva; `apply_developer_pipeline(..., is_preview=False, crop_rect=None)` pasa `use_layer_cache=False`.
   - Claves reforzadas con `_array_cache_token` (forma, dtype y muestreo O(1) de 5 píxeles) para evitar colisiones por reutilización de `id()` tras GC.
   - **Medición 24 MP (`apply_all_mask_layers`, 5 capas):** caché retenida pasa de **4 entradas = `1098.6 MB` (`+1464.9 MB` RSS)** a **`0 entradas (0.0 MB)`, delta RSS `+367.9 MB`**.
2. **`astroloom_rs/src/project_codec.rs` (Subbloque 4.3 — Streaming y lotes en `.devloom`):**
   - `encode_png_16bit` escribe bloques de hasta 64 filas mediante `stream_writer()` (~2.2 MB en 24 MP frente a `~137 MB` de `raw_bytes`), y `decode_png_to_f32` decodifica fila a fila (`next_row()`).
   - `write_devloom_project_rs` y `read_devloom_project_rs` procesan entradas en lotes acotados (`DEVLOOM_CODEC_BATCH = 2`), escribiendo/entregando y liberando buffers entre lotes.
   - **Medición 24 MP (`write_devloom_project_rs`, 4 arrays):** PeakWS pasa de **`4066.8 MB` (surge `+2900.0 MB`)** a **`2619.1 MB` (surge `+1462.9 MB`, `-1447.7 MB` en pico)** en **`531.0 ms`** (`244.8 MB` archivo).
3. **`astroloom_rs/src/{ai_preprocessing,lib}.rs` & `core/starnet_onnx.py` (Subbloque 4.4 — Streaming por micro-lotes StarNet ONNX):**
   - Añadidas `prepare_starnet_stream_rs`, `extract_starnet_tile_batch_rs` y `write_starnet_tile_batch_inplace_rs`, conservando intactas las funciones batch previas para compatibilidad con `tests/test_ai_tiling.py`.
   - `run_starnet_onnx` evita `base_work.copy()` cuando no hay `sky_mask` y sustituye `mask_3d = np.repeat(..., 3)` por broadcast `mask_2d[..., np.newaxis]`, extrayendo e invirtiendo MTF por lotes (`batch_size = 4` o `1` en fallback).
   - **Medición 24 MP (`176` teselas `512x512x3`):** tensor en RAM pasa de **`528.0 MB`** (`~2112.0 MB` en 2x upsample) a **`12.0 MB`** (`-97.7%` en 1x / `-99.4%` en 2x), con paridad matemática `< 1e-6` en **`277.2 ms`** totales de preparación+escritura.
4. **Pruebas:** Nuevo archivo `tests/test_developer_phase4a.py` (**`170 passed in 23.26s`** junto con fases anteriores, IO `.devloom`, tiling IA y PSD).
5. **Subbloque 4.5 parcial (`gui/developer/ai_workers_controller.py`, `io_project_manager.py`, `pipeline.py`, `render_engine.py`):**
   - *Copy-on-Write* para `raw_linear_starless` (`None` tras `on_starnet_success` y al cargar `.devloom` sin estirar; se asigna únicamente al ejecutar `on_auto_stretch_starless_requested`, ahorrando **275–687 MB** hasta estirar y en snapshots `undo_stack`).
   - `ResolutionPyramid(max_levels=3)` por defecto y en las 3 pirámides de `render_engine.py` (elimina `levels[3]` sin uso).
