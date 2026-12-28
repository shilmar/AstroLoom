# 📖 Manual de Usuario de AstroLoom

Bienvenido a la guía oficial de **AstroLoom**, una suite integral diseñada específicamente para la captura, apilado y revelado de astrofotografía de paisaje (Nightscapes), cielo profundo de campo amplio y eventos astronómicos.

Este manual ha sido redactado pensando en fotógrafos y aficionados: **sin fórmulas matemáticas complejas ni jerga técnica innecesaria**, explicando qué hace cada botón, para qué sirve cada control deslizante y cuál es el flujo de trabajo paso a paso más eficiente para lograr resultados espectaculares.

---

## 🗺️ Índice General

1. [Filosofía y Módulos de la Aplicación](#1-filosofía-y-módulos-de-la-aplicación)
   - [Arranque Rápido en Windows (astroloom.bat)](#-arranque-rápido-en-windows-astroloombat)
   - [Diagnóstico y Depuración en Windows (astroloom_debug.bat)](#-modo-diagnóstico-y-depuración-en-windows-astroloom_debugbat-novedad-v0180)
2. [Flujo de Trabajo Recomendado (Paso a Paso)](#2-flujo-de-trabajo-recomendado-paso-a-paso)
3. [Módulo 1: Apilador (Stacker)](#3-módulo-1-apilador-stacker)
4. [Módulo 2: Revelador / Editor (Guía Detallada de Parámetros)](#4-módulo-2-revelador--editor-guía-detallada)
   - [Sección 1: Presets y Estilos de Revelado](#sección-1-presets-y-estilos-de-revelado)
   - [Sección 2: Contaminación Lumínica y Gradientes](#sección-2-contaminación-lumínica-y-gradientes)
   - [Sección 3: Estirado No Lineal (MTF vs GHS)](#sección-3-estirado-no-lineal-mtf-vs-ghs)
   - [Sección 4: Curvas Tonales (Contraste S-Curve)](#sección-4-curvas-tonales)
   - [Sección 5: StarNet++ y Fondo Nebular (Claridad, Ondículas, Denoise y Banding CMOS)](#sección-5-starnet-y-fondo-nebular)
   - [Sección 5b: Deconvolución Óptica y Enfoque (Richardson-Lucy)](#sección-5b-deconvolución-óptica-y-enfoque-richardson-lucy)
   - [Sección 5c: Máscara de Enfoque, Nitidez y Ondículas Multiescala (USM / Wavelets)](#sección-5c-máscara-de-enfoque-nitidez-y-ondículas-multiescala-usm--wavelets-novedades-v0160--v0170)
   - [Sección 6: Balance de Blancos, Calibración Fotométrica (PCC) y Filtros Dual-Band](#sección-6-balance-de-blancos-y-calibración)
   - [Sección 7: Color, Saturación e Intensidad de Nebulosa](#sección-7-color-saturación-e-intensidad-de-nebulosa)
   - [Sección 8: Tono y Exposición del Suelo](#sección-8-tono-y-exposición-del-suelo)
   - [Sección 9: Gestor de Capas, Máscaras IA y Exportación PSD](#sección-9-gestor-de-capas-máscaras-ia-y-exportación-psd)
   - [Sección 10: Guardado y Gestión de Proyectos (.devloom)](#sección-10-guardado-y-gestión-de-proyectos-devloom)
5. [Módulo 3 y 4: Eclipses (HDR y Collage)](#5-módulos-3-y-4-eclipses-hdr-y-collage)
6. [Módulo 5: Trazas de Estrellas (Startrails)](#6-módulo-5-trazas-de-estrellas-startrails)
7. [Módulo 6: Lluvias de Meteoros](#7-módulo-6-lluvias-de-meteoros)
   - [7.1 Filosofía y Arquitectura Híbrida](#71-filosofía-y-arquitectura-híbrida)
   - [7.2 Flujo de Trabajo Paso a Paso](#72-flujo-de-trabajo-paso-a-paso)
8. [Módulo 7: Panorámicas (Mosaicos)](#8-módulo-7-panorámicas-mosaicos)
9. [Visor de Inspección Rápida y Descarte (Blink Viewer)](#9-visor-de-inspección-rápida-y-descarte-blink-viewer-novedades-v0170--v0180)
10. [Atajos de Teclado y Consejos de Productividad](#10-atajos-de-teclado-y-consejos-de-productividad)

---

## 1. Filosofía y Módulos de la Aplicación

### 🚀 Arranque Rápido en Windows (`astroloom.bat`)
Para iniciar AstroLoom en Windows de la manera más cómoda y sin ventanas negras de consola en segundo plano, haz **doble clic sobre el archivo `astroloom.bat`** en la carpeta principal de la aplicación:
* El lanzador detecta automáticamente si existe un entorno virtual local (`.venv` o `venv`) y arranca la interfaz usando `pythonw.exe`.
* Si no hay entorno virtual, recurre automáticamente a la instalación de Python del sistema.
* En entornos Linux/macOS o desde la terminal, puedes iniciar la suite ejecutando `./astroloom.sh` (o directamente `python run_app.py`).

### 🐞 Modo Diagnóstico y Depuración en Windows (`astroloom_debug.bat`, Novedad v0.18.0)
Si experimentas problemas técnicos, deseas reportar una incidencia o necesitas inspeccionar la traza completa de consola:
* Haz **doble clic sobre `astroloom_debug.bat`** en la carpeta principal del proyecto.
* Activa automáticamente `ASTROLOOM_DEBUG=1` y lanza AstroLoom manteniendo una ventana de consola secundaria activa donde se muestran en tiempo real las trazas completas (*stack traces*), eventos de inicialización de GPU DirectML y registros de `LogHub` (guardados también en `logs\astroloom.log` y `logs\crash.log` dentro de la carpeta de la aplicación, o en `%LOCALAPPDATA%\AstroLoom\logs` como respaldo si es de solo lectura).
* En caso de cierre o excepción inesperada, la ventana no se cerrará automáticamente, permitiéndote copiar el diagnóstico o capturar la pantalla.

### ⚡ Motor de Cómputo Nativo en Rust (`astroloom_rs` en v0.24.0)
A partir de las versiones **v0.14.0** a **v0.24.0**, AstroLoom incorpora un motor de cálculo numérico y renderizado de ultra-alta velocidad programado en Rust (`astroloom_rs` vía `PyO3`, `rust-numpy`, `rayon`, `nalgebra`, `realfft` y compresión paralela), totalmente integrado entre bastidores con la interfaz gráfica:
* **GPU `WgpuSessionRs` Avanzado, Olas 1–4 de Rendimiento y Memoria Extrema (v0.24.0):** PCC fotométrico residente en GPU, especialización de shaders WGSL (`// #if`), bandas `row_offset` anti-TDR (`GpuPacer` + transferencias de 16 MB en doble búfer), readback `u8` para vista Fit (~144 FPS), onda progresiva al entrar en Zoom `1:1` (con píldora `"Refinando 1:1..."`), kernels Rust con tiling L1 y calibración CFA `uint16` en Apilador/Startrails/Meteoros, desbloqueo asíncrono de la interfaz, validación `fp16` anti-`NaN` en NAFNet y gestión de memoria mediante deduplicación `.devloom`, *spill* LZ4 en historial y `MemoryCoordinator`.
* **Auto-nivelación de Horizonte y Regla de Nivel en el Recorte (`CropToolbar`, v0.22.1+):** Botón **`Auto-nivelar`** en la barra de recorte del Revelador (estima la inclinación en milisegundos mediante RANSAC sobre la máscara de cielo o análisis de bordes Hough sin máscara) junto al botón **`Regla`** (y **`Ctrl + arrastrar`** sobre el lienzo) para trazar una línea guía sobre un horizonte o una vertical y nivelar o afinar la rotación automáticamente en el eje más cercano (`H` / `V`).
* **Historial Visual y Salto Multi-Paso en el Revelador (`HistoryPanel`, v0.22.1+):** Sección colapsable **`Historial`** situada encima del histograma en vivo (cerrada por defecto), con lista legible de cada operación realizada, agrupación automática de ajustes consecutivos sobre el mismo parámetro y botón **`Deshacer / Rehacer N pasos hasta aquí`** para retroceder o avanzar varios pasos de golpe manteniendo intactos recortes, máscaras y separación StarNet.
* **Alineación de Reflejos en Agua (3.ª Región en el Apilador):** Soporte opcional en modo `Trípode Fijo` para alinear y apilar por separado reflejos de estrellas en lagos/mar mediante prior especular + asterismos Rust + TPS local, máscara independiente pintable en cian/magenta y persistencia integrada en `.stackloom`.
* **Lluvias de Meteoros con Deslizador de Instante del Cielo, Star Tracker y Sesiones `.meteorloom` (v0.22.1+):** Deslizador temporal continuo **`Instante Cielo:`** en modo `Trípode Fijo` para elegir la hora exacta de la noche en tiempo real (*O*(1) con capa ampliada proxy) y componer a 1:1 sobre el fotograma ancla más cercano; selector de montura (`Trípode Fijo` / `Star Tracker`) en la Sección 4 para omitir la compensación de rotación terrestre con seguimiento, máscara de horizonte IA dinámica (`Fija`, `Cada 4 frames` o `Cada frame`) con caché entre escaneos, y guardado/carga de sesiones `.meteorloom` y `.stackloom` en un único archivo contenedor ZIP autocontenido con todas sus máscaras, astrometría e instante elegidos (manteniendo lectura compatible de sesiones legacy).
* **Nuevo Módulo `8. Visor` y Zoom Continuo en `MaskCanvas` (v0.22.0):** Visor rápido multi-formato (JPG, PNG, TIFF, RAW, FITS, XISF) y de proyectos `.devloom` renderizando su acabado final *headless*, con carga automática a resolución nativa en Zoom `1:1`, tabla filtrable de metadatos (EXIF, cabeceras FITS, TIFF, XISF y `.devloom`), estirado STF de 16 bits en GPU, comparador A/B sincronizado, modo **Max. Visor (`F11`)** y zoom continuo con `Ctrl + Rueda`.
* **Desbloqueo UI en Revelado, Máscaras 2D y Endurecimiento Integral (v0.21.2):** Ejecución en segundo plano (`CallableTaskWorker`) con progreso y cancelación cooperativa para carga `.devloom`, *1-Click Start Astro-Reveal*, recorte multi-array y guardado; máscaras de Revelador en 2D `(H, W)` sin copias redundantes de 3 canales; validación estricta FFI y de shaders WGSL sin *panics*, protección de parsers XML/ALCAT/.devloom, descargas y exportaciones atómicas, detección automática de *bias* en `master_dark` CFA y paridad CPU/GPU en *Blend If*, *Vibrance* y GHS.
* **Revelador GPU `wgpu` Paginado, Claridad Guiada, *Blend If* e Inpainting 32-bit (v0.21.1):** Cadena completa en `WgpuSessionRs` con *Prefix Reuse* en VRAM, exportación paginada `Rgba32Float` para sensores de 65+ MP, compositor de capas y teselas Zoom 1:1 en GPU, curvas RGB `f32` de 4096 niveles, `Claridad (Sin Halos)` + `Textura Fina` en $\log_2(Y)$, fusión condicional *Blend If*, inpainting no-local + membrana de Poisson 32-bit en `core/dust.py`, filtro de orden estadístico con árboles de Fenwick y pool `scratch::Buf` (`-65%` *page faults*).
* **Cómputo GPU `wgpu`, Control de RAM `WorkGate` y Máscaras CoW (v0.21.0):** Aceleración GPU multiplataforma (`wgpu` sobre Vulkan/DX12/Metal) con pool de VRAM reciclado para ondículas à-trous, claridad, deconvolución RL, estirado y *Astro Denoise* residente en GPU con conmutación automática a CPU; semáforo de memoria `WorkGate` en Apilador y Meteoros; caché con compresión LZ4 (`SpillBufferCache`) sin desgaste SSD en borradores; máscaras dispersas `TiledMask256Rs` *Copy-on-Write*; planificador `JobPool` por slot; claridad equivariante en log-luminancia; paridad tonal exacta en Zoom 1:1 y máscaras opcionales en la capa de Estrellas.
* **Optimización de UI, Paralelismo y RAM en el Revelador (v0.20.1):** Hilo de interfaz totalmente desbloqueado en previsualización, capas, guardado `.devloom` y exportación; micro-lotes `batch=4` y streaming de baja RAM en StarNet++ v2 y `.devloom`; cachés LRU por bytes; *Copy-on-Write* en Starless; nuevos kernels Rust para contaminación lumínica, PCC y deconvolución RGB; y exportación PSD con orden y máscaras algorítmicas exactas.
* **Corrección Óptica `.lcp` en Rust y Viewport GPU GLSL 330 (v0.20.0):** Motor nativo `LensRemapGrid` con remapeo Lanczos-3, corrección de aberración cromática transversal (TCA), viñeteo y Auto-Crop integrado en todas las pestañas de la suite; junto a un viewport OpenGL GLSL 330 para LUT STF de 16 bits, split-view y rotación en GPU con fallback automático a CPU.
* **Deconvolución FFT 2D en Rust, Cero `scipy` y Runtime ONNX Unificado (v0.19.2):** Convolución FFT 2D real en Rust (2–3,3× más rápida que OpenCV, 100% *thread-safe* sin OpenCL/UMat), eliminación total de la dependencia `scipy` (~100–130 MB menos en el ejecutable), gestión unificada de sesiones ONNX con `enable_mem_pattern=False` en DirectML y endurecimiento FFI integral del motor Rust.
* **Motor de Teselas 512×512 y Kernels Espaciales en Rust para Zoom 1:1 (v0.19.1):** Rejilla fija asíncrona con caché LRU por tesela, prefetch concéntrico en segundo plano con cancelación instantánea, scrubbing fluido a 0.5× al arrastrar deslizadores con refinado atómico 1:1 al soltar y aceleración nativa en Rust para ondículas à-trous, claridad, dehaze, contraste enmascarado, filtro autoguiado, estirado MTF y reducción de ruido astronómica.
* **Plate Solving Offline y Anotaciones Astronómicas (v0.19.0):** Resolución astrométrica sin conexión en Rust (catálogos estándar y profundos), ajuste radial conjunto con nivelación SO(3) en panorámicas y capa de anotaciones con constelaciones IAU, estrellas nombradas y objetos Messier/NGC.
* **Fluidez Total a 60-160+ FPS:** El renderizado del lienzo (`MaskCanvas`) vuelca directamente a búferes de memoria continua `BGRA8888` compatibles de forma nativa con `QImage(Format_RGB32)`. Las alertas de clipping (`J`) y el comparador Antes/Después con cortina (`Y`) se procesan en microsegundos sin crear copias intermedias en NumPy ni capas secundarias de `QPixmap`.
* **Arrastrar y Soltar Global y Clasificación Inteligente (v0.18.0):** Soporte de *Drag & Drop* universal sobre la ventana principal: los proyectos `.devloom` se abren directamente en el Revelador y las imágenes se enrutan a la pestaña activa. El algoritmo `classify_astro_files` cataloga automáticamente lotes de archivos en tomas de *Darks*, *Flats*, *Bias*, *Suelo* y *Lights*.
* **Resiliencia ante Agotamiento de Memoria (OOM) en IA (v0.18.0):** Interceptación guiada de fallos de memoria RAM o GPU DirectML (`MemoryError` / `bad_alloc`) en StarNet++ v2 y NAFNet Denoise (cielo y suelo), liberando memoria de inmediato con `gc.collect()` y mostrando al usuario recomendaciones directas de optimización (aumento de Stride, recorte previo o caché en disco).
* **Diagnóstico de Modelos Neuronales en Ajustes (v0.18.0):** Panel de supervisión en tiempo real del estado de los pesos ONNX de StarNet v2, NAFNet y SkySeg Horizon, reportando tamaño en disco, GPU DirectML y verificación manual en un clic.
* **Cierre Seguro y Purga Automática de Temporales (v0.18.0):** Comprobación interactiva de cambios pendientes en proyectos del Revelador al cerrar la suite, junto con la eliminación automática garantizada de archivos y carpetas temporales huérfanas en `%TEMP%` (`starnet_run_*`, `astroloom_pano_burst_*`).
* **Exportación Web y Redes Sociales Integrada (v0.18.0):** Motor de re-escalado de alta fidelidad con espacio de color sRGB estandarizado, re-enfoque adaptativo USM, firmas/marcas de agua en 9 cuadrantes y plantillas dedicadas para Instagram, Twitter/X, Stories y AstroBin.
* **Viñeteo, Ganancia In-Place y Curvatura de Arco Zero-Mesh en Rust (v0.17.2):** Corrección analítica continua de caída perimétrica de luz y deformación geométrica vertical del arco panorámico en Rust multihilo con Rayon, evaluada *in-place* en memoria contigua sin copias intermedias.
* **Fusión Robusta y Previsualización Rápida Borrador en Panorámicas (v0.17.2):** Generación ultrarrápida del mosaico previo a escala 25% (*Draft*) para validación ágil de teselas antes del cosido final, y margen de seguridad de 8192 niveles en `MultiBandBlender` contra desbordamiento en zonas hiperluminosas.
* **Filtros Coronales NAFE y WOW Nativos en Rust (v0.17.1):** Evaluación de ecualización difusa adaptativa NAFE con convolución FFT 2D en memoria nativa (`realfft`) y paralelización Rayon multinivel, junto al blanqueamiento de ondículas WOW con suavizado recursivo IIR acelerado al 100% en CPU.
* **Pipeline de Exportación Zero-Copy e In-Place en Rust (v0.17.0 / v0.17.1):** El grafo de capas se evalúa y fusiona en registros de CPU en un único bucle paralelo multihilo de Rayon en Rust, eliminando arrays temporales de NumPy y volcando a enteros `uint16` in-place, lo que acelera entre un 40% y 60% la exportación de proyectos `.devloom` y archivos PSD multicapa.
* **Purga Inteligente Anti-Satélites por Transformada de Hough (v0.17.0):** Escaneo geométrico de trazas lineales a escala 50% con evaluación monocanal de alta velocidad en circumpolares (`Startrails`), suprimiendo satélites artificiales y aviones mientras se preservan con fidelidad las estrellas y trazas circulares.
* **Barra de Progreso Unificada en Lienzo (`CanvasFooterBar`, v0.17.0 / v0.17.2):** Integración homogénea de barras de progreso contextuales directamente sobre la base del lienzo en todos los visores y módulos (Revelador, Circumpolares, Meteoros, Panorámicas, Eclipses y Apilador), con cancelación reactiva instantánea y dimensiones ampliadas de alto contraste (290x16 px).
* **Purga Integral de Numba y Mapeo LUT 16 a 8 Bits en Rust (v0.16.0):** Eliminación total de dependencias LLVM/Numba, reduciendo 2.36 s en el arranque en frío. El estirado interactivo MTF, GHS y curvas tonales se evalúa en Rust Rayon (`apply_display_lut16_rs`, `apply_display_lut16_dual_rs`) a más de 4.000 FPS (0.24 ms por frame de 2 MP), con cálculo de histograma multihilo en OpenCV C++ AVX2/SSE.
* **Aceleración Nativa para Eclipses Solares (v0.16.0):** Centrado solar automático de sub-milisegundo por momentos (`center_solar_disc_rs`), estirado Asinh Luma preservando el color (`asinh_stretch_luma_rs`) y fusión coronal HDR adaptativa multiescala (`coronal_hdr_fusion_rs`) ejecutados en registros paralelos de CPU.
* **Caché LRU de Búferes con Presupuesto de RAM (v0.16.0):** Gestor inteligente de memoria para hitos del pipeline con cuota máxima configurable en MB/GB, purgando búferes antiguos y manteniendo el consumo de memoria acotado incluso en proyectos de alta densidad.
* **Resiliencia de Hardware y Fallback GPU a CPU en IA (v0.16.0):** StarNet++ v2 y AI Denoise detectan automáticamente desbordamientos de memoria de GPU (VRAM OOM) y conmutan en caliente a inferencia CPU sin bloquear el proceso ni perder el trabajo, alertando al usuario mediante una píldora visual en la barra superior.
* **Pincel Acelerado en Rust y Refresco por Dirty-Rects (v0.15.1):** Estampado continuo de trazos de pincel (`stamp_brush_stroke_rs`) con interpolación polinómica Hermite, cálculo analítico de región de interés (ROI) y actualización directa *in-place* sobre búferes compartidos sin reasignación de memoria de pantalla, permitiendo pintar máscaras a 60–144 FPS estables sin tirones ni latencia.
* **Curvas Selectivas Hue/Luma Fusionadas en Registros (v0.15.1):** Bucle paralelo compilado en Rust (`apply_hue_luma_curves_fused_rs`) que procesa simultáneamente las curvas de Tono vs Saturación y Luminancia vs Saturación, eliminando las conversiones intermedias de espacio de color RGB $\leftrightarrow$ HSV y multiplicando por más de 10 la tasa de refresco.
* **Pirámides de Mipmaps para Pincel y Gestión Ligera de Historial (v0.15.1):** Caché de máscaras de pincel multinivel (`brush_mask_preview` ≤1600 px y `brush_mask_draft` ≤800 px) e instantáneas ultraligeras de capas (`shallow_snapshot`) que excluyen arrays pesados de la pila de deshacer/rehacer, reduciendo drásticamente el consumo de memoria RAM.
* **Máscaras Vectoriales y Gradientes Analíticos en Rust (v0.15.0):** Kernels Rayon paralelos (`compute_linear_gradient_rs`, `compute_radial_gradient_rs`) para evaluar degradados analíticos continuos (Hermite smoothstep, lineal, exponencial, reflejado) a más de 120 FPS sin consumo dinámico en el heap.
* **Kernels Fused de Ajustes de Capa y Modos de Fusión (v0.15.0):** Evaluación conjunta en un solo ciclo multihilo (`apply_layer_adjustments_fused` y `apply_blend_mode_rs`) para exposición, contraste, altas luces, sombras, saturación, temperatura, tinte y curvas LUT con modos Normal, Screen, Luminosidad, Soft Light, Overlay y Multiply.
* **Máscaras de Rango de Color y Luminancia Compiladas (v0.15.0):** Segmentación instantánea por tono angular y luminancia (`generate_luminance_range_mask_rs`, `generate_color_range_mask_rs`) acelerada en Rust.
* **Filtrado Coronal Multihilo Científico (Eclipses):** Kernels dedicados en Rust con Rayon para segundas derivadas orientables por tensor de estructura (`steerable_g2_rs`), convolución rotacional de Keys ($a = -0.5$, `compute_larson_sekanina_rs`), mediana circular polar (`polar_circular_median_filter_rs`), pasos à-trous B3 guiados (`paired_b3_step_rs`), máscaras de protuberancias (`compute_red_excess_mask_rs`) y mapeo anular concéntrico (`display_detail_rings_rs`).
* **Ahorro Masivo de Memoria RAM:** La calibración de tomas RAW (Darks, Bias, Flats) opera *in-place* sobre la matriz nativa de fotodiodos sin copias en coma flotante (0 bytes de RAM adicional), y la extracción de gradientes RBF ahorra más de 1.3 GB de memoria en imágenes de 24 a 60 MP.
* **Poda Integral de Dependencias Externas:** Eliminadas dependencias externas pesadas como `astropy` y `psutil`. AstroLoom ahora incluye lectores/escritores nativos en Rust para FITS (`fits_io`), PSD multicapa de 16 bits (`psd_writer`) y monitoreo de memoria del sistema operativo (`system_info`).
* **Ingesta Concurrente de Lotes:** Escaneo multihilo en paralelo de metadatos EXIF, dimensiones y niveles negros de cientos de archivos RAW en décimas de segundo al arrastrar carpetas al Apilador o Startrails.
* **Tiling ONNX y Filtro Guiado O(1):** Pre y post-procesado acelerado para StarNet++ v2 y NAFNet con ventanas 2D de Hann continuas, y refinado de bordes de horizonte con imágenes integrales (SAT) en ~21 ms.
* **Resiliencia Automática (*Drop-in Fallback*):** Si en algún entorno el módulo binario no estuviera presente, AstroLoom conmuta de forma transparente y automática a su motor de reserva en Python/NumPy sin que el usuario experimente errores.

### 🖥️ Cabecera de Telemetría Superior y Espacio Útil (v0.16.0 / v0.24.0)
Para maximizar el área de trabajo vertical dedicada al lienzo de revelado y apilado, se ha suprimido la barra de estado inferior (*status bar*), reubicando toda la información de diagnóstico y monitorización en la esquina superior derecha de la barra de pestañas:
* **Insignia del Motor:** Identifica en todo momento la versión activa de la suite (`● AstroLoom Engine v0.24.0`).
* **Píldora Discreta de Actualización:** Tras el arranque consulta en segundo plano (como máximo una vez cada 24 h y respetando el proxy configurado) si existe una versión más reciente publicada en GitHub Releases. Si no hay conexión falla en silencio; si hay nueva versión aparece junto a la insignia (`Nuevo vX.Y.Z`) y al pulsarla abre la página de descarga en el navegador.
* **Píldora de Alerta Fallback GPU $\rightarrow$ CPU y Reintento GPU:** Si tu tarjeta gráfica se satura de memoria (VRAM) durante la ejecución de StarNet++ o AI Denoise, o si el backend `wgpu` sufre una pérdida de dispositivo, se enciende una píldora ámbar (`⚠️ Fallback CPU (VRAM)`) indicando que el proceso continuó en CPU de forma segura (puedes pinchar en ella para ocultarla). Ante un fallo de dispositivo `wgpu` aparece además el botón **`Reintentar GPU`** junto a la píldora, que permite un único reintento seguro en la sesión para evitar bucles de congelación. En caso de `OutOfMemory` puntual, AstroLoom libera cachés VRAM y reintenta una vez; si recurre, pasa solo esa etapa/resolución a CPU temporalmente manteniendo la GPU activa para imágenes o teselas más pequeñas.
* **Monitor de RAM en Tiempo Real:** Muestra el porcentaje y los gigabytes de memoria en uso del sistema operativo (`RAM: XX% (used / total GB)`), actualizado mediante telemetría cada 2.5 segundos.
* **Botón de Registro de Actividad:** Abre una ventana flotante con el histórico cronológico de operaciones, advertencias, tiempos de ejecución por etapa (`[Render] ... on CPU / on GPU / queued on GPU in / between stages`, visible en `INFO` al exportar o en `DEBUG` con `ASTROLOOM_DEBUG=1`) y telemetría de depuración.
* **Arrastres Pesados Adaptados al Tamaño Real del Visor:** Durante el arrastre de filtros espaciales pesados en el Revelador, AstroLoom reduce la vista previa por el mayor factor entero `k` que mantenga la imagen igual o mayor que el tamaño físico real del visor (incluyendo escala HiDPI/4K) y solo lanza la pasada completa al soltar el deslizador si la vista arrastrada fue reducida o cambió desde el último fotograma completo.

### 🧳 Modo Portable, Idioma (ES/EN) y Modo Offline (`9. Configuración`)
* **Ejecución Portable Autocontenida (`portable.flag`):** La edición portable guarda `config.json`, `logs/`, `models/`, `lens_profiles/`, `presets/` y rutas relativas de sesiones dentro de la propia carpeta de la aplicación. También puedes abrir imágenes o proyectos `.devloom`/`.stackloom` directamente pasando su ruta por línea de comandos o mediante *«Abrir con...»* en el sistema operativo.
* **Migración y Presets hacia Portable:** Desde `9. Configuración` dispones de **Importar ajustes y modelos de versión anterior...** (para traer `config.json`, modelos IA, perfiles de lente y presets de una carpeta previa) y **Enviar presets al portable...** (para copiar tus presets `.json` del Revelador a otra instalación o USB portable).
* **Proxy y Preparación Offline:** Puedes indicar un **Proxy de descargas (opcional)** (`http://usuario:clave@host:puerto` o `http://host:puerto`) aplicado a todas las descargas online. Con **Descargar StarNet v2** instalas automáticamente el modelo neuronal de separación estelar (~131 MB), y con **Preparar modo offline (Descargar pendientes)** descargas de una sola vez modelos ONNX, catálogos astrométricos y la base Lensfun que falten.
* **Cambio de Idioma en Vivo:** Permite alternar al instante entre **Español** e **English** en toda la suite sin reiniciar.

---

AstroLoom opera internamente en **precisión de coma flotante de 32 bits** sin pérdidas de rango dinámico. En la barra superior encontrarás las pestañas de sus diferentes módulos:

| Módulo | Función Principal |
| :--- | :--- |
| **1. Apilador (Stacker)** | Alinea decenas de tomas del cielo para reducir ruido digital y fusiona el paisaje terrestre con máscara de horizonte. |
| **2. Revelador / Editor** | Motor no destructivo de procesado astronómico: estirado hiperbólico (GHS), desacoplo de estrellas con IA, resplandor cósmico Orton y capas. |
| **3. Eclipses (HDR)** | Fusión de tomas con diferentes tiempos de exposición para revelar desde la luna hasta los filamentos tenues de la corona solar. |
| **4. Eclipses (Collage)** | Monta la evolución cronológica del eclipse a lo largo de una trayectoria estética sobre el paisaje. |
| **5. Startrails** | Genera trazas circulares continuas o con efecto cometa eliminando aviones y satélites. |
| **6. Lluvias de Meteoros** | Detecta bólidos en cientos de tomas, los reproyecta al radiante celeste compensando la rotación terrestre y los compone con flujo neto. |
| **7. Panorámicas** | Une mosaicos multi-panel horizontal y vertical con compensación de estrellas y terreno. |
| **8. Visor** | Visor rápido multi-formato y `.devloom`, tabla filtrable de metadatos, estirado STF en GPU y comparador A/B sincronizado. |
| **9. Configuración** | Idioma (ES/EN), rutas portables/migración, aceleración GPU, proxy de descargas, modelos IA y modo offline. |

---

## 2. Flujo de Trabajo Recomendado (Paso a Paso)

Para obtener el máximo partido de tus fotografías nocturnas, sigue este orden recomendado:

```mermaid
flowchart TD
    A["1. Captura de tomas en cámara (RAW)"] --> B["2. Apilador: Cargar Lights, Darks, Flats y Suelo"]
    B --> C["3. Generar Máscara IA y Apilar (Reducción de Ruido)"]
    C --> D["4. Enviar al Revelador / Editor"]
    D --> E["5. Mitigar Contaminación Lumínica (Sección 2)"]
    E --> F["6. Estirado Hiperbólico GHS (Sección 3: revelar Vía Láctea)"]
    F --> G["7. Desacoplar Estrellas con StarNet++ (Sección 5)"]
    G --> H["8. Procesar Fondo Nebular: Micro-contraste y Glow Orton"]
    H --> I["9. Ajustar Presencia de Estrellas (controlar tamaño)"]
    I --> J["10. Balance de Blancos y Color (Secciones 6 y 7)"]
    J --> K["11. Armonizar el Suelo (Sección 8)"]
    K --> L["12. Exportar a TIFF 16-bit o PSD Multicapa con Máscaras"]
```

---

## 3. Módulo 1: Apilador (Stacker)

El apilador combina múltiples tomas cortas para emular una única exposición ultra-limpia sin ruido y sin que las estrellas salgan movidas por la rotación de la Tierra.

### Pestañas de Archivos
* **Botones Superiores de Ingesta:** En la cabecera superior, justo encima del selector de pestañas, los botones **«Añadir Tomas...»** y **«Limpiar Pestaña»** permanecen siempre visibles y a mano sin importar la longitud de tu lista de archivos.
* **⭐ Lights (Tomas de luz):** Las fotos principales de tu cielo nocturno.
* **🌑 Darks (Tomas oscuras):** Fotos tomadas con la tapa del objetivo puesta a la misma temperatura e ISO. Sirven para eliminar píxeles calientes (*hot pixels*) y ruido térmico.
* **💡 Flats (Tomas planas):** Fotos a una superficie blanca uniforme con el mismo enfoque y apertura. Eliminan el viñeteo de las esquinas y las manchas de polvo del sensor.
* **⚡ Bias (Tomas de lectura):** Fotos ultrarrápidas con tapa puesta (mínima velocidad de obturación). Eliminan el ruido de lectura electrónico del sensor.
* **🏞️ Suelo (Foreground):** Una o varias tomas fijas enfocadas y expuestas especialmente para el paisaje terrestre; la tabla incluye casillas **`Usar`** para activar o descartar tomas individuales antes de usar una toma única o ejecutar un *Focus Stack de Suelo*.
* **Calibración Matemática en Espacio Puro CFA (Pre-Debayer In-Place en Rust):** Al cargar tomas maestras de calibración (Darks, Flats, Bias), AstroLoom sustrae el exceso térmico y corrige el viñeteo directamente sobre los fotodiodos de la matriz Bayer mediante el módulo nativo en Rust (`streaming_io.rs`) antes de la interpolación de color, operando *in-place* con 0 bytes de RAM adicional, garantizando máxima fidelidad cromática y cero artefactos de esquina.

### Opciones Clave del Apilador
* **Tipo de Salida:**
  * **📷 Imagen Fija (Compuesto único):** Apila todas las tomas del lote en un archivo final TIFF de 32 bits de rango dinámico superior, ideal para fotografía fija y posterior revelado.
  * **🎬 Vídeo Time-Lapse (Sub-stacking / Ventana Deslizante):** Genera un vídeo continuo `.mp4` en alta definición (1080p, 4K) donde cada fotograma es el resultado de apilar una ventana móvil de tomas consecutivas ($W$). Logra un time-lapse nocturno con la nitidez y limpieza de ruido de una toma de estudio, manteniendo la rotación fluida y natural del cielo estrellado.
* **Parámetros de Vídeo Time-Lapse (Sub-stacking):**
  * *Ventana Deslizante ($W$):* De 3 a 15 tomas (por defecto: 5 tomas). Muestra en directo la ganancia de señal/ruido ($+2.2\times$ SNR, $+1.2\text{ EV}$).
  * *Paso ($Stride$):* Paso 1 (vídeo completo y fluido a 24/30 FPS) o Paso $W$ (bloques discretos acelerados).
  * *Ponderación Temporal:* Gaussiana (máxima nitidez temporal y fidelidad a fenómenos efímeros), Uniforme (máxima reducción de ruido térmico) o Triangular.
  * *Suelo en Vídeo:* Suelo Limpio Apilado (para trípode fijo, erradica el ruido en sombras terrestres) o Suelo de Toma Central (para paneos y sliders motorizados).
  * *Exportación:* Generación directa en contenedor MP4 y casilla para exportar la secuencia completa de imágenes individuales JPEG.
* **Método de Alineación y Registro Estelar:**
  * Detección automática de patrones estelares (ORB/AKAZE) y refinamiento subpíxel por flujo óptico (*Lucas-Kanade*).
  * **Alineación Elástica No Rígida por Thin Plate Splines (TPS):** En tomas de cielo profundo o con montura de seguimiento (*tracker*), genera una malla elástica de deformación subpíxel con interpolación `cv2.INTER_LANCZOS4`, erradicando la distorsión periférica diferencial en las esquinas por rotación de campo en objetivos gran angular.
  * En modo vídeo, precomputa la cadena de homografías adyacentes en tiempo lineal $O(N)$ con consumo acotado de memoria RAM $O(W)$.
* **Auto-Selección Inteligente de Toma de Referencia:**
  * Al evaluar el cribado de tomas o iniciar el proceso, AstroLoom analiza las métricas de calidad óptica (menor FWHM, mayor censo estelar y contraste) y selecciona de forma automática la toma óptima como referencia maestra geométrica y fotométrica.
* **Diagnóstico Óptico 3x3 y Detección de Curvatura de Campo / Sensor Tilt:**
  * Al pulsar **«Analizar Calidad»**, la suite evalúa el FWHM y la excentricidad estelar en 9 zonas del sensor ($3\times 3$).
  * En la lista de tomas, el tooltip de calidad desglosa las medidas y clasifica anomalías individuales.
  * Además, al finalizar el análisis, el registro del sistema ofrece un informe global determinando si la sesión sufre de **Curvatura de Campo** (necesidad de corregir backfocus con el aplanador) o de **Inclinación de Sensor / Tilt Mecánico** (holguras en el enfocador o anillo adaptador).
* **Normalización Fotométrica Previa (Linear Fit):**
  * Ajuste lineal por canal ($I'_k = a_k \cdot I_k + b_k$) antes del rechazo Kappa-Sigma. Iguala la dispersión y el pedestal del fondo de cada toma respecto a la referencia, neutralizando gradientes dinámicos, nubes tenues pasajeras o cambios en la transparencia atmosférica.
* **Integración Kappa-Sigma Iterativa Ponderada (Motor Rust en Caché L1):**
  * Ponderación y rechazo iterativo (hasta 3 pasadas de recorte MAD) ejecutados en paralelo sobre la memoria caché L1/L2 de la CPU mediante kernels nativos en Rust (`kappa_sigma_kernel` con Quickselect $O(N)$), donde cada toma aporta al apilado según su puntuación de calidad estelar y se eliminan automáticamente estelas, satélites o intrusiones de ramas en movimiento; en trípode fijo con máscara, el suelo se excluye mediante una envolvente cerrada y el gradiente 2D del cielo se nivela antes de deformar las tomas móviles para evitar halos, bandas o líneas de desplazamiento en el horizonte.
* **Modos de Integración de Suelo Terrestre (en `Trípode Fijo`):**
  * **Apilar Suelo Completo (Dual):** Integra los *Lights* por debajo de la máscara de horizonte mediante *Kappa-Sigma*, *Mediana Estricta* o *Fusión Mínima (Min-Stack / Anti-Tráfico)*.
  * **Suelo de Referencia (Sin apilar):** Conserva el paisaje estático nítido de la toma maestra seleccionada.
  * **Usar Toma de Pestaña Suelo:** Toma la primera imagen marcada con **`Usar`** en la pestaña **Suelo** (aplicando la corrección óptica del perfil de lente activo).
  * **Focus Stack de Suelo (Pestaña Suelo):** Fusiona por nitidez las tomas activas (`Usar`, mínimo 2) de la pestaña **Suelo** (útil con objetivos gran angulares luminosos a f/1.4–f/2.8 y primer plano cercano a 40–60 cm). Restringe la evaluación de foco a la región del suelo (`1 - sky_mask`), alinea automáticamente entre sí las tomas mediante transformada afín ECC para compensar el *focus breathing* y mezcla en pirámide Laplaciana acelerada en Rust (`MultiBandBlenderRs`), aplicando además el perfil de lente activo. Al añadir 2 o más tomas a la pestaña **Suelo**, AstroLoom selecciona automáticamente este modo (deshabilitado en modo *Star Tracker*).
* **Rechazo de Artefactos (Sigma-Clipping / MAD):**
  * Elimina automáticamente las rayas dejadas por satélites (Starlink), estrellas fugaces y aviones que crucen por el encuadre.
* **Detección de Horizonte por IA y Creación/Edición de Máscaras:**
  * **Auto-Detectar Suelo (IA 1-Click):** Segmenta automáticamente cielo y tierra con inferencia neuronal y refinamiento subpíxel por Filtro Guiado, incorporando recuperación bidireccional a resolución nativa tanto de ramas finas conectadas al suelo como de valles o bolsones de cielo atrapados en el borde, adaptada a gradientes locales de polución lumínica.
  * **Pintar en Máscara:** Aplica al instante los trazos verde (cielo) o rojo (suelo) directamente sobre la máscara activa con centro sólido y borde suavizado local, ideal para retoques manuales inmediatos sin esperar ningún cálculo.
  * **Refinar con GrabCut:** Algoritmo de refinado matemático asistido por trazos con recuperación automática de ramas conectadas. Permite aportar trazos de ambos colores o, si ya cuentas con una máscara base (ej. generada por IA), introducir únicamente trazos verdes o rojos para corregir zonas locales concretas.
  * **Expandir Suelo (+2px) / Contraer (-2px):** Dilatación y contracción morfológica perimétrica en un solo clic para asegurar que ramas finas queden cubiertas o para recortar transiciones no deseadas.
  * **Fusión Anti-Ghosting Continua (SDF):** Emplea campos de distancia con signo (*Signed Distance Function*) y *matting* guiado por luminancia local por franjas horizontales para generar una transición óptica limpia de 2.5 px de radio sin halos claros alrededor de las hojas ni ramas lavadas, protegiendo de forma opaca el núcleo de la vegetación y suprimiendo motas aisladas de 1 px.
  * **Alineación de Reflejos en Agua (3.ª Región, solo en `Trípode Fijo`):**
    1. Define primero la máscara de horizonte (dejando el lago dentro del suelo rojo).
    2. Marca **`Alinear reflejos en agua (3.ª región)`** en la Sección 5 y pulsa **`Editar Reflejo Agua (Cian)`**.
    3. Pinta trazos **cian** sobre el agua donde haya estrellas reflejadas (evitando reflejos oscuros de montañas, nieve o árboles) y trazos **magenta** sobre orillas, rocas o juncos a excluir, y aplica con **`Aplicar al Reflejo`** o **`Refinar Reflejo`** (también dispones de **`Contraer Agua (-2px)`**, **`Expandir Agua (+2px)`** y carga/exportación PNG).
    4. Al apilar, AstroLoom alinea el reflejo por separado mediante homografía guiada por prior especular + asterismos en Rust y deformación elástica TPS acotada, heredando la calibración y `.lcp`; si el agua tiene `< 8` estrellas detectables, omite automáticamente la 3.ª región y conserva el suelo estándar.
* **Sesión y Proyecto (`.stackloom`):** Guarda y restaura en un único archivo contenedor ZIP autocontenido la lista de tomas (Lights, Darks, Flats, Bias, Suelo), caché de metadatos, resultados del cribado óptico, parámetros de apilado y las máscaras de horizonte y reflejo en agua de 16 bits integradas (sin depender de PNGs sueltos en `sesiones/mascaras/`).
* **Botón "Revelar en Editor ➔":** Una vez terminado el apilado estático, transfiere la imagen de 32 bits directamente a la mesa de revelado.

### Cómo añadir y usar perfiles de lente (`.lcp`)

AstroLoom busca automáticamente la corrección óptica de tu objetivo (distorsión geométrica, aberración cromática lateral TCA y viñeteo opcional) en el siguiente orden:
1. **Carpeta personal de AstroLoom:** `~/.astroloom/lens_profiles/` (y la carpeta `lens_profiles/` junto a la aplicación).
2. **Carpeta de Adobe Camera Raw / DNG Converter** (si está instalado en tu equipo).

#### ¿Qué hago si mi objetivo aparece sin perfil disponible?
Muchos objetivos gran angulares luminosos muy usados en fotografía nocturna (como **Irix**, **Samyang**, **Laowa** o **Viltrox**) ofrecen sus perfiles `.lcp` gratuitos en sus páginas oficiales:
- **Irix (11mm, 15mm, 21mm, 30mm, 45mm, 150mm):** Descarga el paquete `.lcp` desde `irixlens.com/support/`.
- **Samyang / Rokinon:** Disponibles en la sección *Download / Lens Profiles* de `samyanglens.com`.
- **Venus Optics (Laowa):** Disponibles en las fichas de producto o soporte de `venuslens.net`.
- **Biblioteca general (Nikon, Canon, Sony, Sigma, Tamron, Zeiss):** Si instalas gratuitamente **Adobe DNG Converter**, AstroLoom detectará automáticamente su carpeta de perfiles sin necesidad de copiar archivos.

**Instalación:** Pulsa el botón **`+ Importar .lcp`** en la sección *Corrección Óptica de Lente (.lcp)* (disponible en Apilador, Startrails, Lluvias de Meteoros, Panorámicas y Revelador), o copia el archivo `.lcp` dentro de `~/.astroloom/lens_profiles/` y pulsa **Refrescar** (o usa **`↓ Lensfun`** para descargar la base XML oficial).

> **Nota sobre el viñeteo:** Si utilizas tomas de calibración **Master Flat**, AstroLoom dará prioridad absoluta a tu *Master Flat* y desactivará automáticamente el viñeteo del perfil de lente para evitar sobrecorregir las esquinas.

---

## 4. Módulo 2: Revelador / Editor (Guía Detallada)

El Revelador es el corazón creativo de AstroLoom. Trabaja en tiempo real y permite deshacer/rehacer cualquier acción con `Ctrl+Z` / `Ctrl+Y`.

A continuación se detalla qué hace cada sección y cada uno de sus parámetros de forma intuitiva:

---

### Sección 1: Presets y Estilos de Revelado
Permite aplicar recetas rápidas, explorar la galería gráfica o guardar tus ajustes favoritos para usarlos en futuras sesiones.
* **Galería Visual de Tarjetas (*Cards*, Novedad v0.16.0):** Al pulsar sobre la galería de presets se abre un diálogo interactivo estilizado con tarjetas visuales, miniaturas y descripción de cada receta fotométrica (*Vía Láctea Profunda*, *Dorado Sagitario*, *Frío Nórdico*, *H-Alfa Intenso*, *Suave Natural*). Al pasar el ratón sobre una tarjeta con la vista previa en vivo activada, el lienzo muestra una previsualización temporal sin cambiar tu selección ni añadir pasos al historial.
* **Notificaciones Discretas (*Toasts* por Ranura):** Las acciones completadas del Revelador (preset guardado/aplicado, calibración PCC, exportación lista o proyecto guardado) muestran un aviso breve en la parte inferior central del visor que reemplaza mensajes previos de la misma categoría sin bloquear el ratón.
* **Modulación de Intensidad (0% a 150%):** Permite atenuar o potenciar la fuerza del preset sobre la imagen de forma continua mediante interpolación segura.
* **Guardado Seguro sin Colisión de Máscaras (v0.16.0):** Al guardar un preset personalizado, AstroLoom excluye deliberadamente las máscaras vectoriales o de pincel locales para garantizar que aplicar el preset en otra fotografía no sobreescriba ni altere las máscaras específicas del nuevo encuadre.

---

### Sección 2: Contaminación Lumínica y Gradientes
La atmósfera, la luna y los núcleos urbanos generan gradientes y cúpulas de luz brillante en el horizonte que apagan el contraste de las nebulosas y la Vía Láctea. Esta sección combina dos motores avanzados:

#### A. Extracción de Gradientes de Fondo (Muestreo RBF 2D y Superficies Polinómicas)
Permite modelar con precisión matemática la superficie del fondo cósmico y sustraerla o dividirla para lograr un cielo homogéneo, plano y libre de dominantes:

* **Modelos Disponibles:**
  * **Muestreo RBF (Puntos 2D) (Recomendado):** Interpolación multiescala bidimensional ejecutada de forma nativa en Rust (`fit_and_eval_rbf_proxy` y `apply_bg_model_fused` con kernel *Thin-Plate Spline* calibrado) mediante muestreo interactivo DBE. Procesa imágenes Full-Frame de 24 MP en milisegundos, modelando gradientes caóticos, asimétricos o con múltiples cúpulas urbanas, y neutralizando la dominante cromática del fondo en modo sustracción.
  * **Cuadrático (Grado 2):** Ajusta una superficie parabólica analítica mediante *sigma-clipping* iterativo asimétrico (excluye estrellas y Vía Láctea sin recortar la cúpula del horizonte), con pedestal neutro de cielo oscuro y mezcla sin halos sobre la máscara de suelo.
  * **Lineal (Grado 1):** Ajusta un plano inclinado bidimensional con el mismo filtrado iterativo de estrellas para rampas luminosas en una dirección fija.
* **Herramientas de Muestreo Interactivo (Modo RBF):**
  * **Botón "Puntos" (Edición en Lienzo):** Activa el modo de edición interactiva directamente en el visor de imagen:
    * *Clic izquierdo:* Añadir una nueva muestra de fondo o hacer clic y arrastrar para reubicar una muestra existente.
    * *Clic derecho:* Eliminar la muestra seleccionada bajo el cursor.
  * **Botón "Rejilla Auto":** Genera automáticamente una distribución inteligente de puntos (`12×9`) en el cielo limpio, excluyendo suelo por fracción real de máscara, estrellas mediante mediana con *kappa-sigma clipping*, y Vía Láctea/nebulosas mediante detección de estructura local (MAD sin pendiente) y *sigma-clipping* espacial iterativo.
  * **Botón "Borrar":** Elimina al instante todos los puntos de muestreo activos en el lienzo.
  * **Caja Muestra (px):** Ajusta el radio de análisis (10 a 60 px) para estimar el cielo en cada ancla sin contaminación estelar.
  * **Modo de Corrección:**
    * *Sustracción:* Para resplandores aditivos de luz (contaminación lumínica, claridad crepuscular o brillo lunar), neutralizando además la dominante cromática del cielo hacia un pedestal neutro oscuro.
    * *División:* Para gradientes ópticos multiplicativos (viñeteo o transmisión óptica desigual), preservando el balance de color original por canal.
* **Botón "Auto Gradiente 1-Clic (ABE)" (Mejorado):**
  * Extracción automática de fondo (*Automatic Background Extraction*).
  * Ejecuta con un solo clic el muestreo no supervisado con caja adaptativa a la resolución, descarte de Vía Láctea y nebulosas por estructura local y *sigma-clipping* espacial asimétrico, y ajuste *Thin-Plate Spline* (`smoothing=0.015`) con neutralización de fondo en modo sustracción.
* **Botón "Eliminar Gradientes":** Aplica la neutralización analítica sobre el fondo del cielo protegiendo el 100% de la silueta del terreno terrestre. La operación se integra por completo en el historial de **Deshacer (`Ctrl+Z`) y Rehacer (`Ctrl+Y`)**.

#### B. Reducción Paramétrica y Cúpula 2D de Contaminación Lumínica
Modela analíticamente cúpulas de luz urbanas situadas en el horizonte mediante superficies super-gaussianas 2D:

* **Atenuar Cúpula (%):** Deslizador principal de reducción de brillo parásito en el cielo.
* **Botón "Cúpula 2D":** Despliega los controles analíticos avanzados:
  * **Centro X / Centro Y:** Ubicación espacial del foco de la ciudad. Puedes usar el botón **"Pinchar Centro"** para hacer clic directamente sobre el punto más brillante del horizonte en el lienzo, o pulsar **"Auto-Detectar"** para localizar automáticamente el foco mediante apertura anti-estrellas y convolución normalizada inmune al suelo y bordes.
  * **Ancho (W) y Alto (H):** Controlan la dispersión horizontal y el ascenso vertical de la cúpula hacia el cenit.
  * **Tinte Cromático:** Selector de fuente lumínica:
    * *Vapor de Sodio (Ámbar):* Tinte clásico de lámparas de sodio a baja/alta presión (589 nm).
    * *LED Urbano Cálido:* Alumbrado público moderno (3000K–3500K).
    * *LED Frío / Mercurio:* Iluminación comercial fría o lámparas de vapor de mercurio.
    * *Atenuación Neutra:* Atenuación pura de luminancia sin desbalance de color.
    * *Personalizado:* Muestreado directamente o elegido manualmente.
  * **Cuadradito de Color (Swatch):** Muestra en tiempo real el color de tinte actualmente activo. Haz clic sobre él para abrir el selector de color del sistema (`QColorDialog`) y ajustar o seleccionar manualmente cualquier color RGB.
  * **Botón "Muestrear Color":** Activa la pipeta interactiva en el lienzo. Al hacer clic sobre cualquier zona con resplandor, toma la mediana `11×11` (inmune a estrellas) del búfer lineal pre-LP y extrae el tinte espectral exacto sin artefactos de estirado.
  * **Neutralización (%):** Porcentaje de corrección cromática selectiva (0% = atenuación neutra, 100% = neutralización cromática completa).
  * **Modo (Atenuación Suave vs Sustracción Física):** *Atenuación Suave* reduce proporcionalmente el resplandor con protección de altas luces para no apagar las estrellas del horizonte; *Sustracción Física* retira el flujo aditivo de polución con compresión suave en sombras (preserva estrellas sin recortar los negros lineales a cero).

#### C. Corrección y Curación de Manchas de Polvo del Sensor (Sensor Dust Healing)
Módulo no destructivo especializado en erradicar motas de polvo del sensor, sombras y anillos (*donuts*) en áreas lisas de cielo o fondo:
* **Sensibilidad:** Deslizador (0 a 100) que regula el umbral de detección. Valores superiores permiten capturar motas tenues o difusas en cielos crepusculares o degradados suaves.
* **Modo de Curación:**
  * *Curar (Tonal Seamless):* (Recomendado) Reconstrucción continua mediante aproximación de Poisson / convolución normalizada que iguala gradiente y tono de fondo preservando el grano.
  * *Inpainting Puro:* Reconstrucción fluida sin necesidad de zona donante mediante inpainting Navier-Stokes/Telea.
  * *Clonar (Directo):* Transferencia directa de píxeles desde el parche donante seleccionado con muestreo bilineal subpíxel.
* **Detección Automática («Auto-Detectar»):** Escanea el cielo libre descartando estrellas y texturas complejas, encontrando las motas y seleccionando de forma automática parches donantes limpios y sin colisiones.
* **Herramienta Manual en Lienzo («Añadir Manual»):**
  * *Clic izquierdo:* Añade una nueva mota bajo el cursor o haz clic y arrastra sobre una existente para reposicionarla.
  * *Clic derecho:* Elimina la mota sobre la que se hace clic.
  * *Control del parche donante:* Al seleccionar/colocar una mancha puedes pulsar **`Alt + Clic`** (o el botón **«Nuevo Donante»**) para elegir automáticamente otro parche donante limpio (`pick_donor_source_rs`), o arrastrar directamente el círculo cian del donante.
* **Pincel Libre de Borrado de Trazas («Pincel Trazas»):**
  * Permite tachar con un trazo continuo estelas de satélites, aviones o cables en tomas únicas y reconstruirlas con *PatchMatch* no local + membrana de Poisson en 32 bits (preservando el grano natural del cielo y el rango HDR).
  * *Clic derecho* con el pincel activo deshace el último trazo; el deslizador **Radio Pincel** ajusta el grosor y **`Esc`** sale del modo pincel.
* **Modo de Diagnóstico («Visualizar Manchas» / Atajo `A`):**
  * Activa una vista de inspección por paso alto donde el cielo se vuelve negro y las motas de polvo brillan en blanco intenso.
  * Pulsa la tecla **`A`** en cualquier momento para alternar rápidamente entre la vista normal y la vista de diagnóstico.
  * Deslizador de umbral de visualización para ajustar la sensibilidad del diagnóstico de inspección.

---

### Sección 3: Estirado No Lineal (MTF vs GHS)
Las imágenes astronómicas apiladas salen casi negras porque la luz del espacio es muy débil. El "estirado" (stretch) amplifica esa luz tenue sin quemar las estrellas brillantes.

Puedes alternar entre dos motores:

#### Modo A: MTF Clásico (Curvas Tradicionales)
* **Medios Tonos (Midtones):** Ilumina progresivamente todo el cielo nocturno sacando la Vía Láctea de la oscuridad.
* **Sombras / Punto Negro (Shadows):** Ajusta el nivel de negro del espacio profundo para que no se vea lavado ni grisáceo.
* **Luces (Highlights):** Controla el punto blanco para evitar que las estrellas más brillantes se saturen.
* **Prot. Estrellas (% / Highlight Protection, Novedad v0.17.0):** Comprime suavemente las altas luces para evitar que los núcleos estelares colapsen a blanco plano saturado, preservando el color fotométrico original en las estrellas más brillantes.
* **Auto-Estirado MTF:** Analiza el histograma y calcula automáticamente un estirado equilibrado.

#### Modo B: GHS Hiperbólico (Generalized Hyperbolic Stretch)
Es el algoritmo más avanzado de la astrofotografía moderna. A diferencia de las curvas clásicas que inflan las estrellas, GHS enfoca todo el estirado exclusivamente en el polvo cósmico. En AstroLoom, la precomputación de la LUT de 16 bits y su proyección en paralelo se ejecutan de forma nativa en Rust (`compute_ghs_lut_rs` y `apply_ghs_stretch_rs`), garantizando previsualización instantánea a más de 60 FPS sin tirones.

* **Factor de Estirado (D):** La fuerza con la que se expande la imagen (entre 5.0 y 20.0 para empezar).
* **Punto de Simetría (SP):** **El parámetro más importante de GHS.** Determina exactamente qué brillo recibirá el máximo contraste.
  * *Consejo:* Pulsa el botón **"🎯 Cuentagotas SP"** y haz clic sobre una nube de polvo o gas de la Vía Láctea que quieras hacer estallar de detalle.
* **Protección de Luces Altas (HP):** Cuanto más alto sea este valor, más protegerá los núcleos de las estrellas para que sigan siendo pequeños puntos afilados.
* **Desplazamiento de Negros (BP):** Ancla el fondo del cielo oscuro para que el estirado no levante ruido de fondo.
* **Modo de Color (Luminancia vs RGB):**
  * *Luminancia (Recomendado):* Estira la luz sin alterar la saturación ni cambiar los tonos originales de las estrellas.
  * *RGB Enlazado:* Estira los tres canales juntos, aumentando la saturación al mismo tiempo.
* **Auto-GHS:** Configura automáticamente D, SP y BP tras una lectura estadística del cielo.

---

### Sección 4: Curvas Tonales
* **Contraste Curva S:** Aumenta la pegada de la imagen oscureciendo sutilmente los tonos medios-bajos e iluminando los medios-altos.
* **Medios Tonos:** Desplaza suavemente el centro de brillo global sin tocar los extremos de negro y blanco.
* **Histograma de Entrada Fijo:** El fondo del editor de curvas muestra los tonos **previos** a la curva activa (respetando el ámbito *Global / Cielo / Suelo*), de modo que no se desplaza mientras arrastras un nodo. Los recortes extremos (`0` y `255`) no aplastan los tonos medios visibles, la curva **Luma vs Sat** propaga el histograma tras la curva RGB sin huecos, y los indicadores de recorte de las esquinas siguen reflejando la **salida final**.

---

### Sección 5: StarNet++ y Fondo Nebular
Esta sección permite separar la fotografía en dos realidades independientes: el **Fondo Nebular (sin estrellas)** y las **Estrellas**.

* **Botón "Desacoplar Estrellas (StarNet++)":**
  * Ejecuta una red neuronal de inteligencia artificial que borra limpiamente todas las estrellas de la imagen dejando únicamente el polvo galáctico, las nebulosas y el cielo.
  * **Nuevo Motor Nativo ONNX con Aceleración GPU DirectML (v0.11.3):** Ya no necesitas instalar manualmente ni configurar rutas de binarios CLI externos (`starnet2.exe`). AstroLoom ejecuta el modelo `starnet2.onnx` directamente en tu tarjeta gráfica (DirectML) o CPU. Si el archivo de pesos (~131 MB) no está presente, la aplicación ofrece descargarlo e instalarlo de forma automática en un clic con barra de progreso interactiva. Si deseas usar un binario `starnet2.exe` personalizado existente, puedes seguir vinculándolo en la pestaña de Ajustes.
  * Se crean automáticamente dos capas independientes en el Gestor de Capas.
* **Presencia de Estrellas (%):**
  * Al mover este control al 50-70%, reduces el tamaño y densidad de las estrellas para que el polvo de la Vía Láctea sea el protagonista sin verse tapado por un millón de puntos blancos.
* **Bloqueo Inteligente de Controles Globales (Coherencia y Rendimiento):**
  * Una vez separadas las capas, los paneles de la izquierda de **Balance de Blancos**, **Color / Saturación** y **Estirado Tonal (MTF/GHS)** se bloquean automáticamente con insignias (`🔒 Integrado`, `🔒 En capas`, `🔒 Base fijada`). Esto previene desincronizaciones cromáticas entre el cielo y las estrellas y ahorra cálculos redundantes en cada redibujado.
  * **La Contaminación Lumínica permanece 100% libre:** Puedes seguir ajustando la cúpula de polución del horizonte en cualquier momento; el motor utiliza una caché lineal intermedia para responder en milisegundos sin recalcular el balance de color.
* **Protección Espectral en la Capa de Estrellas:**
  * En la *"⭐ Capa de Estrellas"*, los deslizadores de Temperatura y Tinte se ocultan para proteger la física cromática natural de las estrellas (índice B-V). La saturación, intensidad y filtro difusor permanecen totalmente configurables.

#### 🚀 Estirado Adaptativo RGB (Starless)
* **Botón "Estirado Adaptativo RGB":** Ubicado directamente bajo la selección de vista del panel StarNet y accesible también desde los controles de la tarjeta de capa *Fondo Nebular (Starless)*.
* **Propósito:** Aplica un estirado no lineal analítico MTF calibrado específicamente para el fondo galáctico sin estrellas. Aísla de forma matemática el cielo mediante la máscara de horizonte, evitando que las sombras oscuras del terreno o el horizonte alteren la mediana y el rango dinámico de las nebulosas.
* **Parámetros configurables en la tarjeta de capa (icono ⚙️):**
  * **Fondo Objetivo:** Nivel de brillo medio asignado al fondo cósmico tras el estirado (por defecto 15%).
  * **Corte Sombras (σ):** Nivel de corte de punto negro en unidades de dispersión estadística MAD (por defecto 2.0σ), maximizando el contraste sin empastar estructuras débiles.
  * **Saturación:** Multiplicador del canal de saturación HSV (por defecto 2.5x) para exaltar la crominancia del polvo interestelar y nebulosas de emisión.
  * **Suavizado Borde:** Radio gaussiano en píxeles (por defecto 2 px) para una transición imperceptible entre el cielo estirado y el suelo base.
  * **Canales RGB independientes:** Calcula de forma independiente las curvas de los canales R, G y B, eliminando dominantes frías o verdes del sensor y destacando la calidez dorada del núcleo galáctico.
* **Totalmente No Destructivo y Reajustable:** Compatible con `Ctrl+Z` / `Ctrl+Y`, preservando la base lineal intacta en memoria para modificar los parámetros y volver a pulsar **Estirado Adaptativo RGB** tantas veces como sea necesario.

#### Controles de Textura de Polvo Galáctico
* **Claridad Textura (Novedad v0.17.0 / unificada en v0.21.0):** Realce avanzado de textura y micro-estructuras finas mediante filtro bilateral con preservación de bordes, modulado por una máscara analítica en campana de medios tonos $4L(1-L)$ para no levantar grano en fondos oscuros ni crear halos en altas luces.
* **Dehaze (Anti-Niebla):** Retira la bruma atmosférica aumentando la profundidad visual.
* **Ondículas (Estructura):** Aumenta el relieve y la tridimensionalidad de las nubes moleculares galácticas.
* **Ondículas (Fondo):** Suaviza el grano y el ruido de alta frecuencia del fondo del cielo.
* **Contraste Nebular:** Otorga mayor fuerza y dinamismo a las nubes de gas.
* **Reducción de Ruido (Astro Denoise Multietapa):** Limpia el ruido preservando el detalle mediante filtrado bilateral en luminancia y suavizado de crominancia en espacio YCrCb. Mediante el icono de engranaje (⚙️), permite acceder a:
  * **Ruido Color (Croma):** Filtra manchas térmicas y ruido de color del sensor sin lavar los colores estelares ni los filamentos tenues.
  * **Máscara Bordes/Sombras:** Pondera la doble máscara inteligente (luminancia invertida para actuar en fondos oscuros de bajo SNR y gradiente Sobel para blindar estrellas y filamentos de contraste).
* **Supresión de Banding CMOS de Sensor (Banding Reduction):**
  * Control deslizante de reducción (0% a 100%) y selector de orientación (**Horizontal**, **Vertical** o **Ambos**).
  * Erradica las líneas y bandas fijas producidas por circuitos ADC y raíles de potencia en sensores CMOS a sensibilidades ISO elevadas, aislando el fondo y protegiendo el relieve nebular y estelar mediante separación de frecuencias 1D.
* **Reducción de Ruido por IA (NAFNet / ONNX Runtime):**
  * Motor neuronal convolucional especializado (*Nonlinear Activation Free Network*) ejecutado localmente sin dependencias en la nube.
  * Diseñado para suprimir el grano profundo en fondos estelares y paisajes nocturnos de alta sensibilidad ISO, blindando el filo de las estrellas y el micro-contraste estructural de las nebulosas.
  * En escenas con máscara de horizonte, protege el suelo terrestre (`sky_mask`) omitiendo teselas puramente de suelo para evitar lavado de texturas en el paisaje, rellena localmente el suelo en los bloques fronterizos (tanto en **NAFNet**, con igualación de ruido, como en **StarNet++ v2**, donde además evita sesgar el estirado MTF y elimina halos en siluetas) e incluye un botón dedicado `↻` (o `Ctrl+Clic` sobre el botón de IA) para forzar el recálculo de la inferencia sin tener que volver a estirar la imagen.
  * **Mayor solape NAFNet (128 px, anti-costuras):** casilla opcional bajo `Reducción Ruido:` en la capa `Fondo Nebular (Starless)` (Columna 3), desactivada por defecto para no alargar tiempos de cálculo; actívala en panorámicas grandes con gradientes exigentes para duplicar el solape entre bloques (`64 → 128 px`).

#### ✨ Efecto Orton y Glow Específico para Polvo Galáctico
Crea un halo de luz celestial suave y etéreo alrededor de las partes más luminosas de la galaxia, emulando la técnica analógica inventada por Michael Orton.
* **Intensidad Glow (%):** La cantidad de resplandor que aplicas a la imagen.
* **Radio (Difusión):** El alcance del resplandor en píxeles. Un radio bajo (20-40 px) da un resplandor concentrado; un radio alto (80-120 px) produce una atmósfera cósmica envolvente.
* **Umbral Polvo:** Qué zonas tienen derecho a emitir resplandor.
  * Un valor bajo (0.05) hace que todo el polvo y nebulosas brillen.
  * Un valor más alto (0.20) reserva el efecto únicamente para el brillante centro galáctico.
  * *Importante:* El fondo oscuro del espacio queda protegido para que no se lave ni pierda negros.
* **Tinte Cromático:**
  * *Dorado Vía Láctea:* Calidez natural para el núcleo de Sagitario y Rho Ophiuchi.
  * *Azul Reflexión:* Tinte fresco para nebulosas de reflexión y cúmulos jóvenes.
  * *Rubí H-Alfa:* Tonalidad magenta-rojiza para regiones de hidrógeno ionizado.
  * *Neutro:* Sin alteración de color (monocromático).
* **Modo de Fusión:**
  * *Luz Suave (Recomendado):* Brillo aterciopelado con excelente contraste en medios tonos; **las estrellas no se oscurecen jamás**.
  * *Trama (Screen):* Velo luminoso, transparente y etéreo.
  * *Aditivo:* Resplandor directo de gran energía para efectos dramáticos.

#### 🌟 Filtro Difusor Digital y Realce de Constelaciones (Star Mist Filter)
Emula los filtros físicos de difusión estelar (como *Kenko Pro1D Pro Softon-A*, *Kase Star Diffusion* o *Lee Soft Mist*) y el realce espectral estelar de forma matemática y no destructiva:
* **Intensidad Difusor (%):** Cantidad de difusión estelar aplicada. Al 0% permanece desactivado.
* **Radio (Halo):** Diámetro óptico del halo difuso que envuelve a las estrellas (5 a 60 px).
* **Umbral de Magnitud:** Controla qué estrellas reciben el halo difusor:
  * *Valores altos (0.60 - 0.80):* El halo se restringe exclusivamente a las estrellas más brillantes de las constelaciones (Orión, Casiopea, Escorpio, Osa Mayor), haciéndolas destacar como en una carta celeste.
  * *Valores medios (0.35 - 0.50):* Añade un resplandor elegante tanto a las estrellas principales como a las de brillo intermedio.
  * *Protección de estrellas débiles:* Los millones de estrellas diminutas del fondo cósmico quedan protegidas para que permanezcan nítidas y puntuales sin formar niebla.
* **Color Espectral (%):** Recupera el color intrínseco de la estrella a partir de la periferia de su disco de Airy (tipo espectral estelar) y lo propaga por todo el halo (ej. el naranja cálido de Betelgeuse o Antares, el azul eléctrico de Rigel o Vega).
* **Modo de Fusión:**
  * *Trama (Screen - Recomendado):* Velo estelar etéreo y luminoso, libre de quemaduras o saturaciones agresivas.
  * *Luz Suave (Soft Light):* Resplandor aterciopelado con cero oscurecimiento.
  * *Aditivo (Additive):* Energía lumínica directa para una atmósfera nocturna brillante y romántica.
* *Nota:* Disponible de forma contextual al seleccionar la capa **⭐ Estrellas** en el Gestor de Capas o en el revelado general. Protege el horizonte y suelo terrestre mediante la máscara de cielo para no generar halos en luces terrestres ni relieve.

#### 🔬 Óptica Física (Resplandor / Halación / Difusión)
Sección independiente en el panel izquierdo del Revelador (disponible con o sin StarNet++) que opera en **luz lineal** mediante dispersión multi-octava $O(N)$ con núcleo estrecho y cola larga invariante a la resolución (Fit, Zoom 1:1 y exportación):
* **Ámbito:** Permite acotar exactamente dónde actúan los efectos para evitar halos sobre la contaminación lumínica o siluetas de horizonte:
  * *Solo Estrellas* (por defecto): aplica únicamente sobre la capa **Estrellas** si StarNet++ está activo (o aislando estrellas puntuales por morfología sin StarNet++), sin tocar la contaminación lumínica ni el suelo.
  * *Fondo sin Estrellas (Starless)*: aplica solo a la capa nebular/Vía Láctea respetando la máscara de suelo.
  * *Solo Cielo (sin suelo)*: estrellas + cielo protegiendo la frontera terrestre sin sangrado.
  * *Imagen Completa*: aplica a toda la imagen (incluyendo focos terrestres).
* **Resplandor (%):** (*Bloom*) Resplandor óptico suave alrededor de estrellas brillantes y altas luces con compuerta suave sin levantar el cielo oscuro.
* **Halación (%):** (*Halation*) Simula la dispersión rojizo-cálida de emulsión analógica alrededor de focos intensos (luces urbanas en horizonte, estrellas brillantes).
* **Difusión (Niebla, %):** Dispersión óptica conservadora de energía estilo filtro físico de niebla (*Pro-Mist / Softon*), suavizando micro-contraste alrededor de luces sin lavar el fondo oscuro.
* **Controles avanzados (`⚙`):** **Radio Óptico** (5–100), **Umbral Luces** (0.10–0.95, por defecto 0.45) y **Calidez Halación** (0–100%).

* **Focus Peaking (`Foco` / `Shift+F`):** Disponible en la barra superior del **Revelador** y del **Visor** junto a `1:1`; resalta en verde (`#00f273`) los bordes de máxima nitidez en GPU/CPU para comprobar el foco en primer plano terrestre y estrellas sin afectar al revelado ni a la exportación.

---

### Sección 5b: Deconvolución Óptica y Enfoque (Richardson-Lucy)
Restaura la resolución óptica y nitidez perdida debido a la difracción de la lente, desenfoque atmosférico (*seeing*) o aberraciones de coma/guiado, aflojando los discos estelares y recuperando micro-contraste en filamentos de polvo y nebulosa. El algoritmo iterativo y la convolución reflectiva se computan en Rust nativo (`richardson_lucy_deconv_rs`), procesando iteraciones completas con multihilo y amortiguación Bayesiana sin pausas de recolección de basura (*GC*).

* **🎯 Estimar PSF Automática de Estrellas:** Analiza automáticamente las estrellas aisladas y no saturadas de la imagen para inferir el perfil empírico de la función de dispersión de punto (PSF), determinando con precisión subpíxel el diámetro FWHM y la relación de aspecto/elipticidad.
* **Iteraciones (R-L):** Número de ciclos del algoritmo iterativo de Richardson-Lucy (0 = Desactivado, 1 a 40). Valores entre 10 y 25 proporcionan la máxima nitidez sin introducir grano.
* **FWHM (px):** Ancho a media altura de la PSF modelada (1.0 a 8.0 px). Si se calculó automáticamente con el botón de estimación, se ajusta al valor óptico exacto de tus estrellas.
* **⚙️ Opciones Avanzadas:**
  * **Antianillos (Halos):** Factor de deringing local que calcula un suelo de protección en el entorno de las estrellas más brillantes, eliminando completamente los halos oscuros de Gibbs ("donuts").
  * **Amortiguación Ruido:** Regularización bayesiana basada en la dispersión MAD (*Median Absolute Deviation*) de las altas frecuencias del sensor. Amortigua las iteraciones en áreas suaves de cielo oscuro para que el ruido de fondo no explote.
  * **Aspecto (Elipticidad) y Ángulo (°):** Modela estrellas elongadas por coma en bordes del encuadre o deriva de seguimiento/trípode fijo.
  * **Perfil PSF:** Permite alternar entre el modelo astrofísico **Moffat 2D** ($\beta=4.5$, recomendado para estrellas reales) y el perfil clásico **Gaussiano 2D**.
  * **Ámbito:** Permite enfocar *Toda la Imagen*, *Solo Estrellas* o *Solo Fondo / Nebulosa*.
  * **Solo Luminancia (Preservar color):** Aplica la deconvolución en el canal de luminancia perceptual (ITU-R BT.709) y recompone los canales de color multiplicativamente, garantizando cero aberración cromática o alteración de tonos en las estrellas.

---

### Sección 5c: Máscara de Enfoque, Nitidez y Ondículas Multiescala (USM / Wavelets, Novedades v0.16.0 / v0.17.0)
Diseñada con un flujo de trabajo profesional de detalle y complementada con descomposición frecuencial de ondículas (B3-Spline Wavelets), esta sección restituye microcontraste y acentuación espacial en texturas del suelo (rocas, árboles, montañas) y estructuras astronómicas contrastadas:

* **Cantidad (Amount, 0% a 150%):** Determina la fuerza del afilado aplicado sobre las altas frecuencias espaciales. Al `0%` el módulo permanece desactivado (`0 (Off)`).
* **Radio (Radius, 0.5 a 3.0 px):** Controla el grosor en píxeles del halo de acentuación de bordes. Para fotografía de paisaje nocturno se recomiendan valores entre `0.8 px` y `1.2 px` para obtener definición nítida sin engrosar la textura.
* **Detalle (Detail, 0% a 100%):** Regula la cantidad de altas frecuencias enfatizadas. Valores altos realzan texturas finas pero pueden amplificar el grano del sensor; valores bajos suprimen el ruido manteniendo el microcontraste en contornos limpios.
* **Máscara (Masking, 0% a 100%):** Umbralización adaptativa de gradiente de bordes. Al `0%`, el enfoque se aplica uniformemente a toda la superficie; a medida que aumentas el valor hacia `50-80%`, el enfoque se retira de áreas lisas (como el cielo oscuro homogéneo o zonas en sombra) y se concentra exclusivamente en los bordes nítidos y líneas de contraste.
* **👁️ Previsualización Interactiva Monocroma:**
  * Pulsa el botón de ojo junto al deslizador de Máscara para conmutar la visualización del lienzo a **blanco y negro puro**: las zonas blancas reciben enfoque y las zonas negras quedan completamente protegidas del grano.
  * **Atajo Ergonómico `Alt`:** Puedes mantener pulsada la tecla `Alt` mientras arrastras el deslizador de Máscara; el lienzo cambiará automáticamente a la vista de máscara de bordes en tiempo real y regresará al renderizado en color al soltar el ratón.
* **Ámbito (Scope):**
  * `Solo Suelo (Recomendado)`: Utiliza la máscara de horizonte de IA para confinar el afilado exclusivamente al paisaje terrestre, evitando que el cielo o las estrellas sufran incremento de ruido.
  * `Cielo sin Estrellas`: Aplica el enfoque a las nebulosas y polvo interestelar respetando las estrellas.
  * `Todo el Fotograma (Global)`: Aplica el afilado uniformemente a lo largo de todo el encuadre.

#### 🌊 Ondículas Multiescala (B3-Spline Wavelets, Novedad v0.17.0)
Descompone la imagen mediante la transformada de ondículas (*À Trous*) para aislar bandas espaciales de frecuencia y regular su presencia:
* **Estructura (-1.00 a +1.00):** Realza las escalas intermedias de frecuencia correspondientes a bandas de polvo interestelar y filamentos de la Vía Láctea, aportando tridimensionalidad y volumen sin engrosar el diámetro estelar ni amplificar el grano de fondo.
* **Atenuar Fondo (0% a 100%):** Regula la capa residual de frecuencia ultra-baja (pedestal y gradiente homogéneo), profundizando los negros del cielo y mejorando el contraste general del campo estelar.

---

### Sección 6: Balance de Blancos, Calibración Fotométrica (PCC) y Filtros Dual-Band
* **Temperatura (Azul ↔ Ámbar):** Corrige si la noche se ve demasiado anaranjada o excesivamente gélida.
* **Tinte (Verde ↔ Magenta):** Corrige dominantes verdosas del sensor o del *airglow* atmosférico.
* **🎯 Cuentagotas Gris Neutro:** Haz clic en una zona del cielo donde no haya estrellas ni Vía Láctea (un parche de cielo oscuro libre de nebulosas) para neutralizar la dominante de color al instante.
* **⭐ Calibración Fotométrica del Color (PCC Real contra Gaia DR3 / Locus Estelar G2V):**
  * Pulsa **«Calibración PCC (Gaia)»** para calcular la fotometría de apertura circular sobre las estrellas y ajustar las pendientes de ganancia fotométrica ($k_r, k_b$) mediante regresión robusta Theil-Sen $O(N^2)$ ejecutada en microsegundos en Rust (`fit_theil_sen_pcc_rs`), anclada al estándar solar G2V ($(BP - RP) = 0.82$), devolviendo el color físico astrofísico real de las estrellas sin alterar el fondo cósmico ni lavar nebulosas.
  * Pulsa **«Restablecer»** para regresar a ganancias unitarias neutras.

#### 🌌 Paletas Dual-Band OSC y Corrección Estelar
Diseñado para fotógrafos que disparan con filtros de doble banda estrecha ($H\alpha + [OIII]$ tipo L-eNhance, L-eXtreme, Optolong L-QFilter, Antlia, Askar) en cámaras a color (OSC / DSLR / Mirrorless), procesado en un único pipeline fusionado en Rust (`apply_dualband_pipeline_fused`):
* **Paleta OSC:**
  * *Desactivado (RGB):* Imagen en color natural.
  * *HOO Bicolor:* Mapea $H\alpha$ a rojo y $[OIII]$ a verde y azul.
  * *SHO Hubble Sintético:* Sintetiza una banda de azufre ($SII$) a partir de $H\alpha$ y genera la clásica paleta dorada y azul del telescopio espacial Hubble.
  * *Foraxx Dinámico:* Algoritmo moderno de modulación cromática no lineal entre $H\alpha$ y $[OIII]$ para contraste y dinamismo máximo.
  * *Cannistra Bicolor:* Mezcla adaptativa que realza estructuras tenues de oxígeno ionizado.
* **Boost [OIII] (0.10x - 3.00x):** Multiplica la presencia de las emisiones azul-verdosas de oxígeno $[OIII]$, habitualmente mucho más débiles que el hidrógeno $H\alpha$.
* **Recuperar Núcleos Estelares (Unclip Stars):** Devuelve la saturación y relación cromática a estrellas cuyos centros se han quemado a blanco puro, usando la información espectral de su corona.
* **Atenuar Halos Violetas (Unpurple):** Reduce la aberración cromática púrpura/magenta en torno a estrellas brillantes sin decolorar las nebulosas de emisión rojas.

---

### Sección 7: Color, Saturación e Intensidad de Nebulosa
* **Saturación Global:** Intensifica todos los colores por igual.
* **Intensidad (Vibrance):** Satura primero los tonos apagados y débiles del polvo protegiendo los colores que ya están vivos.
* **Realce de Nebulosa:** Enfatiza selectivamente las longitudes de onda del hidrógeno cósmico (rojos intensos y magentas) y los marrones cálidos del polvo interestelar.

---

### Sección 8: Tono y Exposición del Suelo
Cuando realizamos una fotografía de paisaje nocturno, el suelo terrestre suele quedar demasiado oscuro o con una temperatura de color incompatible con el cielo.
* **Exposición Suelo (EV):** Sube o baja la luz del suelo de forma independiente respecto al cielo (rango de -3.0 EV a +3.0 EV).
* **Tono / Temperatura Suelo:** Permite darle un matiz más frío o cálido al paisaje terrestre sin contaminar el cielo estrellado.
* **Supresión de Halos en Horizonte (Anti-Halo):** Algoritmo bidireccional de supresión de rebordes en la frontera tierra/cielo. Atenúa tanto halos claros sobre siluetas oscuras (percentil $P_{75}$ en suelo erosionado) como halos oscuros en el borde del cielo (mediana local anti-estrellas), e incluye suavizado cromático guiado para suavizar costuras de color sin degradar roca iluminada ni follaje fino.
* **Desplazamiento de Borde (`Desplazar Borde`):** Permite contraer o expandir la máscara (`-8` a `+8 px`) para ajustar con precisión la transición entre cielo y suelo.
* **Suavizado de Frontera (`Suavizado Frontera`) e `Inspeccionar Borde 1:1`:** Control de suavizado guiado de transición (`0` a `20 px`) sincronizado entre el panel de Suelo y su tarjeta de capa, acompañado del botón **Inspeccionar Borde 1:1** que centra automáticamente la vista `1:1` sobre la transición del horizonte para calibrar recorte y anti-halo sin perder la vista general al regresar a *Fit*.
* **Aislamiento Espacial de Filtros entre Cielo y Suelo:** Los filtros de Claridad, Textura, Enfoque, Dehaze y Orton aíslan el otro lado de la frontera antes de filtrar para evitar halos brillantes u oscuros en la línea de horizonte, preservando intacta la zona externa a la máscara.
* **Sincronización Pre-Estirado Lineal y Aislamiento de Capa:** Los ajustes de suelo operan en dos niveles rigurosamente desacoplados: ajustes físicos lineales en espacio float32 (EV lineal, sombras, reducción de ruido y supresión de halos) y ajustes tonales de capa post-estirado. Asimismo, la miniatura de la capa en el Gestor de Capas aísla estrictamente el suelo multiplicando por $(1 - \text{sky\_mask})$, eliminando sobreexposiciones parásitas provenientes del cielo.
* **Memoria de Suelo:** Si capturaste una toma durante la hora azul o con larga exposición para el suelo, AstroLoom la recuerda y mantiene sus valores de exposición calibrados.

---

### Sección 9: Gestor de Capas, Máscaras IA y Exportación PSD
El compositor multicapa de AstroLoom ofrece un flujo de composición por capas no destructivo automatizado para astrofotografía.

* **Control y Visualización Rápida de Máscara:**
  * **Botón `👁️ Ver Máscara` en la Barra Superior:** Ubicado directamente junto a `🧠 Máscara IA` y `🖌️ Máscara Suelo (M)`. Permite activar u ocultar la superposición en cualquier momento con un solo clic, sin necesidad de desplegar menús ni sub-barras.
  * **Indicador Visual Dinámico:** Cambia a **Verde Brillante (`👁️ Máscara Visible`)** cuando la superposición está proyectándose en pantalla, y a tono oscuro cuando está oculta. Sincronizado en tiempo real con la barra secundaria de trazado.
  * **Generación Limpia por Trazos:** Al calcular la máscara desde trazos (`✨ Generar`), los trazos gruesos de semillas se ocultan automáticamente, dejando visible la máscara refinada calculada.

* **Máscaras con Inteligencia Artificial:**
  * Pulsa **"Generar Máscara IA"**: el modelo neuronal detecta árboles, montañas, personas y arquitectura, creando un recorte limpio sin halos ni bordes blancos entre el cielo y la tierra.

* **Refinar Bordes por Filtro Guiado Cruzado (Guided Cross):**
  * Casilla **«Refinar Bordes (Guided Cross)»** y deslizador de **Intensidad (0% a 100%)** en la definición de cada capa de máscara.
  * Imanta de forma no destructiva los contornos de la máscara a las aristas y microestructuras reales de la escena (copas de árboles, crestas montañosas, horizontes complejos o arquitectura) utilizando la luminancia logarítmica de la fotografía como guía fotométrica continua.

* **Pila de Capas con Miniaturas Visuales Dinámicas (S / M / L):**
  - **Previsualización Fotorrealista en Vivo:** Cada fila de la lista muestra una miniatura nítida con el contenido real de la capa: las estrellas aisladas sobre fondo oscuro en la capa de estrellas, el gas y polvo galáctico a todo color en la capa *Starless*, la silueta del paisaje en la capa de suelo, y máscaras monocromáticas en capas de pincel, luminancia o color.
  - **Selector de Tamaños `[S]`, `[M]`, `[L]`:**
    - **S (Compacto):** Fila de 42 px, ideal para pantallas pequeñas o proyectos con muchas capas.
    - **M (Equilibrado):** Fila de 56 px, tamaño estándar para trabajo cómodo.
    - **L (Amplitud XL):** Fila de 74 px con miniatura de alta resolución (44×66 px en retrato / 75×50 px en apaisado) para inspeccionar núcleos estelares, bordes y detalles finos de un vistazo.
  - **Detección Automática de Orientación:** Si tu fotografía nocturna fue tomada en vertical (retrato) o en horizontal (paisaje), las miniaturas se adaptan automáticamente a la relación de aspecto real de la imagen sin recortar ni deformar la toma.

* **Ajuste de Altura Adaptativo y Tirador de Arrastre Libre:**
  - **Altura Automática Óptima:** La lista de capas calcula por defecto la altura exacta para que se vean todas tus capas sin necesidad de barras de desplazamiento internas molestas.
  - **Tirador Central de Redimensión:** Situado justo debajo de los botones de ordenar capas. Arrastra la barra con el ratón hacia abajo para expandir la lista libremente (hasta 850 px).
  - **Doble Clic para Restaurar:** Haz doble clic sobre el tirador central para volver instantáneamente a la altura automática calculada.
  - **Anti-Colapso al Cambiar de Capa:** Al seleccionar una capa con numerosos controles (como *Fondo Nebular / Starless* con sus paneles de Claridad, Efecto Orton y Glow de polvo), la lista mantiene su altura intacta sin comprimirse nunca a una sola línea.
  - **Previsualización Rápida al Pasar el Ratón (*Hover*):** Al detener el cursor brevemente sobre cualquier fila de la lista de capas (sin hacer clic), su máscara se superpone en rojo rubí sobre el lienzo para localizar de un vistazo qué zona afecta. Al sacar el ratón se restaura la vista previa anterior sin cambiar la selección ni crear pasos en el historial.

* **Curvas Tonales Dedicadas por Capa:**
  - Despliega la **"📈 Curva Tonal de Capa"** dentro de cualquier capa (Estrellas, Starless, Suelo, Base o Ajuste local).
  - Permite modelar el contraste, realzar sombras o comprimir altas luces de forma no destructiva e independiente para ese componente específico de la imagen.
  - **Histograma Armonizado en Vivo:** El fondo de la curva muestra la distribución fotométrica real de los píxeles de esa capa concreta (después de su estirado y filtrada por su máscara espacial), lo que te permite colocar los nodos de control exactamente donde reside la información que deseas modular.

* **Máscaras de Rango de Color (HSV) con Pipeta Muestreadora:**
  - **🎯 Muestrear Color en Imagen:** En las capas de tipo Color, activa la pipeta interactiva y pincha directamente sobre el lienzo (nebulosas de emisión H-Alfa, OIII, cúpulas de sodio o airglow).
  - El sistema calcula de forma instantánea el Matiz (Hue de 0° a 360°) y el umbral de saturación mínima a partir de la muestra en pantalla, activando automáticamente la previsualización de la máscara en rojo rubí.
  - También dispones de presets astronómicos rápidos: 🔴 H-Alfa (0°), 🔵 OIII (190°), 🟠 Sodio (38°) y 🟢 Airglow (115°).

* **Herramientas de Pincel (Acelerado en Rust y Dirty-Rects en v0.15.1):**
  - **Pintado y Borrado Continuo sin Lag:** Pinta manualmente sobre la máscara de capa con respuesta instantánea a 60–144 FPS. El kernel nativo `stamp_brush_stroke_rs` calcula cápsulas continuas interpoladas (polinomio Hermite) entre muestras de ratón, acumulando opacidad por flujo (*flow*) de forma natural.
  - **Actualización Selectiva por Rectángulos Sucios (*Dirty-Rects*):** El lienzo solo repinta el área modificada por la punta del pincel sobre un búfer RGBA persistente, eliminando la creación de imágenes completas en memoria y permitiendo trazos fluidos en imágenes 4K u 8K.
  - **Caché Multinivel de Mipmaps:** Las máscaras de pincel generan representaciones de resolución intermedia (`preview` ≤1600 px y `draft` ≤800 px) de forma perezosa con control de versiones para evitar recalculaciones durante el arrastre de deslizadores.
  - **Atajos Ergonómicos:** Ajusta el radio con `[` y `]`, varía el tamaño con la rueda del ratón manteniendo pulsado, o conmuta temporalmente a modo goma de borrar manteniendo pulsado `Shift`.
  - **Inicialización desde Cielo / Suelo (`+ Máscara Suelo` / `+ Máscara Cielo`):** También puedes generar la máscara inicial de una capa de pincel a partir del horizonte de la escena (o detectándolo con IA) y refinarla después pintando o borrando manualmente.
* **Máscaras Vectoriales Analíticas en el Lienzo (Novedad v0.15.0):**
  - **Filtro Graduado Lineal (Lineal):** Diseñado para corregir o matizar gradientes de contaminación lumínica, viñeteo asimétrico o brillo crepuscular.
    - Se evalúa de manera continua y analítica mediante kernels Rust Rayon (`compute_linear_gradient_rs`).
    - **Manipulador Directo en Pantalla (Gizmo):** Haz clic y arrastra directamente sobre el lienzo para orientar la línea de inicio y fin, desplazar la posición o ajustar el punto medio de transición.
    - **Perfiles de Degradado:** Permite alternar entre curva suave *Smoothstep (Hermite)*, respuesta *Lineal*, caída *Exponencial* o degradado simétrico *Reflejado*.
  - **Filtro Graduado Radial / Elíptico (Radial):** Diseñado para centrarse en objetos celestes específicos (núcleo de la Vía Láctea, Galaxia de Andrómeda, nebulosas de emisión o cúmulos estelares).
    - Permite definir de forma interactiva el centro, radio horizontal ($R_x$), radio vertical ($R_y$), ángulo de rotación libre y suavizado periférico (*feather*), tanto en vista *Ajustar (Fit)* como en **Zoom `1:1`** (manteniendo `Ctrl` al arrastrar un tirador cardinal para conservar un círculo perfecto en píxeles).
    - Evaluado analíticamente en Rust Rayon (`compute_radial_gradient_rs`) con previsualización fluida a 60 FPS sin asignaciones de memoria intermedias y sincronización bidireccional con los deslizadores del panel y la opción **Previsualizar Máscara en Lienzo** (superposición en rojo rubí).
  - **Máscara de Capa de Recorte en Capas de Ajuste (Radial, Lineal, Luminancia y Color):**
    - Además de las capas ráster y de estrellas, las capas de **Gradiente Radial**, **Gradiente Lineal**, **Luminancia** y **Color HSV** admiten una segunda **Máscara de Capa** pintable para restringir el ajuste solo a una parte de la imagen (por ejemplo, crear una máscara radial o de luminancia y borrarla con el pincel sobre el suelo o sobre un objeto concreto). Activa **Previsualizar Máscara en Lienzo** (o haz doble clic en la miniatura de la capa) para visualizar en rojo rubí la máscara espacial activa directamente sobre el visor, incluida la **Capa de Estrellas**.
    - **Doble Miniatura:** La miniatura izquierda representa la selección base (clic para ajustar parámetros de luminancia/color o arrastrar el gizmo vectorial del radial/lineal; su casilla *Invertir* invierte la selección base) y la miniatura derecha (`+ M`) gestiona la máscara de recorte (clic para añadirla/pintar, desactivando temporalmente el gizmo mientras usas el pincel). En las capas puras de **Pincel**, la casilla *Invertir* se oculta para evitar ambigüedad: usa el botón **Invertir** (`Ctrl+I`) del panel de pincel, que invierte los píxeles de la máscara y alterna automáticamente entre pintar y borrar (los proyectos `.devloom` antiguos con `inverted: true` en capas de pincel se migran automáticamente al abrirse).
    - Usa **`+ Revelar Todo`** (para borrar zonas puntuales), **`+ Ocultar Todo`** (para pintar dónde actúa), **`+ Máscara Suelo`** / **`+ Máscara Cielo`** o **`Quitar Máscara`** desde el panel de definición de máscara; la exportación PSD exporta automáticamente la máscara combinada resultante.
  - **Restricción Espacial Automática (`Limitar a:` — Edge-Snapping al Suelo/Cielo):**
    - En el panel de definición de máscara de capas de **Pincel**, **Luminancia**, **Color HSV**, **Gradiente Lineal**, **Gradiente Radial** y **Ráster**, puedes elegir la restricción espacial en el selector **«Limitar a:»** (la capa **Estrellas** lo oculta y actúa siempre sobre la imagen entera, aunque proyectos antiguos hubieran guardado un valor distinto; para recortarla manualmente puedes usar su máscara de capa pintable o los botones `+ Máscara Suelo` / `+ Máscara Cielo`):
      - `Sin límite (Toda la escena)`: Afecta a toda la escena de borde a borde.
      - `Imantar / Solo Cielo`: La máscara se intersecta automáticamente con la segmentación de horizonte de IA, afectando exclusivamente a la bóveda celeste sin tocar el terreno.
      - `Imantar / Solo Suelo`: La máscara se restringe exclusivamente al paisaje terrestre, evitando desbordarse hacia las estrellas.

* **Transformación Espacial 2D y Capas Ráster Externas (Novedad v0.15.0):**
  - **Importación de Capas Ráster:** Pulsa el botón **«+ Ráster»** para cargar cualquier imagen externa astronómica o procesada (TIFF, FITS, PNG o JPG) directamente como una nueva capa independiente en la pila.
  - **Herramienta de Mover y Transformar (`M`):**
    - Activa el modo de transformación para reposicionar capas ráster directamente en el lienzo.
    - Arrastra con el ratón para desplazar la capa (`offset_x`, `offset_y`).
    - Usa la rueda del ratón sobre la capa para ampliar o reducir su escala en incrementos suaves (`scale_x`, `scale_y`).
    - Ajusta numéricamente la rotación angular libre (-180° a +180°) desde el panel de la capa.
  - **Miniatura Dual Interactiva:**
    - Las capas ráster presentan dos miniaturas diferenciadas: la miniatura de la **Imagen** (izquierda) y la miniatura de la **Máscara de Capa** (derecha).
    - Haz clic en la miniatura de la imagen para ajustar parámetros tonales, curvas, traslación y escala.
    - Haz clic en la miniatura de la máscara para pintar con el pincel espacial, invertirla o aplicar/sustituir rápidamente una máscara **`+ Máscara Suelo`** o **`+ Máscara Cielo`** (disponibles incluso cuando la capa ya tiene una máscara creada).
  - **Fluidez y Modo Borrador (Draft Mipmaps):**
    - Durante la manipulación y arrastre en el lienzo, AstroLoom conmuta de forma automática a pirámides de mipmaps de alta velocidad (≤1000 px) y activa una caché incremental de subcomposición $O(1)$, garantizando una tasa de refresco constante de 60 a 144 FPS sin congelamientos de la interfaz.

* **Gestor Avanzado de Presets con Modulación de Intensidad y Capas Preparadas (v0.15.0 / v0.19.4):**
  - Abre el diálogo interactivo de presets de revelado (`DeveloperPreset v1.2`) desde el botón de la barra superior.
  - **Presets Adaptativos y Capas Preparadas (v0.19.4 / v0.23+):** Al guardar un preset puedes elegir qué bloques incluir (*Tono y Suelo*, *Color*, *Estrellas y Detalles*), activar **Auto-MTF si es lineal** y adjuntar capas de máscara preparadas sin sobrescribir las máscaras locales del usuario. De fábrica se incluyen 4 presets adaptativos v1.2: *Vía Láctea Adaptativa (Banda Reflejada)*, *Núcleo Sagitario Dorado*, *Paisaje Nocturno Equilibrado* (sin requerir StarNet++) y *Vía Láctea Invernal / Cygnus*.
  - **Galería Visual de Tarjetas (*Cards*, v0.16.0):** Visualización interactiva y limpia mediante tarjetas gráficas estilizadas con previsualización para una selección intuitiva.
  - **Guardado Seguro sin Máscaras (v0.16.0):** Los presets guardados omiten automáticamente las máscaras locales de pincel o vectoriales de usuario para no alterar ni sobreescribir las máscaras propias de la fotografía receptora.
  - **Deslizador de Intensidad (0% a 150%):** Permite modular la fuerza del preset de forma continua mediante interpolación lineal segura (*lerp*):
    - Al `100%`: Aplica exactamente la receta fotométrica del preset.
    - Al `50%`: Aplica una versión sutil y atenuada a la mitad del efecto sobre tu imagen actual.
    - Al `150%`: Intensifica el efecto respetando estrictamente los límites físicos de los deslizadores.
  - **Inferencia Automática de Requisitos:** El gestor detecta e indica mediante insignias si un preset requiere separación de estrellas con StarNet++ o máscara de horizonte cielo/suelo.
  - **Filtro de Ámbito:** Selecciona si deseas aplicar la receta completa (`Todo`), únicamente el `Color y Balance de Blancos`, el `Contraste y Curvas` o los `Detalles y Reducción de Ruido`.

* **AI Denoise NAFNet Multiescala y Preservación Lineal (Novedad v0.15.0):**
  - **Reducción de Ruido Cromático Multiescala:** Ejecuta un pipeline desacoplado en dos pasadas (escala nativa 1.0x para luminancia y detalle fino; escala reducida 0.5x en espacio YCrCb para croma), erradicando manchas térmicas y grano de color sin destruir la microtextura estelar.
  - **Estirado Analítico MTF Dinámico Invertible:** Para tomas en espacio lineal, AstroLoom calcula automáticamente una curva MTF óptima para situar la información en la zona de máxima respuesta de la red neuronal NAFNet, y posteriormente invierte analíticamente la curva (`_apply_inv_mtf`) preservando con rigor el 100% de la fotometría astronómica de partida.
  - **Modulación por Máscara de Cielo y Microdetalles:** Ajusta la potencia del filtrado independientemente en cielo y suelo, e incorpora un paso de protección de altas frecuencias ($>2.5\sigma$) para evitar que los núcleos estelares o filamentos de nebulosas pierdan nitidez.
  - **Caché de Sesiones ONNX y Soporte `width64`:** Reutiliza sesiones en memoria entre ejecuciones evitando retardos de carga y añade soporte nativo para pesos NAFNet de 64 canales de ancho.

* **Capas Nativas:**
  - **🌌 Fondo Nebular:** Ajusta selectivamente el polvo de la Vía Láctea e integra los controles de Estirado Adaptativo RGB, Claridad, Dehaze, Ondículas y Reducción de Ruido multietapa.
  - **⭐ Estrellas:** Ajusta el brillo, nitidez o saturación de las estrellas y los efectos de difusión estelar, con soporte opcional de máscara de pincel u horizonte integrable en la exportación PSD.
  - **🏞️ Suelo:** Ajusta el paisaje terrestre (exposición, balance de blancos, contraste y curvas tonales locales).
  - **🎨 Capa Ráster / Filtros Coronales:** Aloja imágenes y filtros astronómicos procesados de forma independiente (como la pila multicapa de eclipses solares o imágenes externas importadas). Destacadas con temática ámbar (`#ff9800`) en la lista de capas.
    - **Selector de Modo de Fusión (Blend Mode):** Permite elegir entre `Normal`, `Trama (Screen)`, `Luminosidad (Luminosity)`, `Luz Suave (Soft Light)`, `Superponer (Overlay)` y `Multiplicar (Multiply)`, acelerados en paralelo con Rust Rayon.
    - **Máscara de Pincel Espacial Integrada:** Puedes pintar o borrar sobre la capa ráster con el pincel interactivo (`[ / ]` para tamaño, `Shift` para borrar) para aplicar el filtro coronal exclusivamente en las regiones de interés (por ejemplo, protegiendo las protuberancias o aislando los streamers exteriores).
    - **Ajustes y Curvas Dedicadas:** Cada capa ráster cuenta con sus propios controles tonales (EV, contraste, sombras, luces, balance) y su propia curva spline LUT independiente.
* **Capas de Ajuste Personalizadas:** Crea capas locales para iluminar un árbol, apagar una farola o dar volumen a una nube.
* **Orden de Pila y Bloqueo de Fondo (Revelador v2):** En sesiones nuevas (y proyectos migrados a v2), las capas se evalúan siempre de **abajo hacia arriba** (coincidiendo con la lista visual, la vista previa de máscaras y la exportación PSD). Además, las capas base (`Fondo Base` / `Fondo Nebular (Starless)`) quedan ancladas al fondo de la pila para evitar que capas de ajuste o ráster queden por debajo.
* **Estampar Visible (`Ctrl + Alt + Shift + E`):** Fusiona el resultado actual de la pila (a resolución nativa) en una nueva capa ráster superior sin eliminar las capas originales, ideal para aplicar procesos destructivos o máscaras sobre la mezcla conservando el historial editable.
* **Auto-STF no Destructivo en la Barra del Lienzo:** El botón **`Auto-STF`** aplica un estirado automático MTF solo en pantalla para inspeccionar tomas FITS/RAW lineales (en vista Fit, Zoom 1:1 y comparador Antes/Después) sin tocar deslizadores, historial ni exportación; se desactiva al pulsar de nuevo o al realizar cualquier ajuste real de revelado.
* **Inspector Flotante FITS / EXIF / `.devloom`:** Disponible sin decodificar la imagen desde el **Revelador** (botón **`Info`** o **`Alt + I`**, con conmutador entre la imagen origen y el manifiesto `.devloom`), el **Apilador** (botón **`Info / FITS`** para la pestaña activa: `Lights`, `Darks`, `Flats`, `Bias` o `Suelo`) y el **Visor Blink** (botón **`Info / FITS`** o tecla **`I`**). Incluye tira resumen con claves clave (`EXPTIME`, `GAIN`, `CCD-TEMP`, `FILTER`, `DATE-OBS`, `RA`/`DEC`, ISO/apertura/focal), filtro instantáneo y botón **Copiar**.
* **Exportación Profesional y Redes Sociales (Novedad v0.18.0):**
  - **Botón de Exportación Unificado (`ExportButton`):** Disponible de manera consistente en todos los módulos creativos (Revelador, Eclipses HDR, Eclipses Collage, Startrails, Meteoros y Panorámicas). Al pulsar sobre el icono principal ejecuta la exportación por defecto, y mediante su flecha desplegable permite elegir entre:
    - *Exportación Maestra:* Archivo TIFF de 16 bits sin pérdidas o proyecto PSD multicapa con máscaras reales editables.
    - *Exportar para Web y Redes Sociales...:* Abre el nuevo diálogo optimizador interactivo (`WebExportDialog`).
  - **Diálogo de Exportación Web y Redes Sociales (`WebExportDialog`, Novedad v0.18.0):**
    - **Presets de Resolución y Reescalado sin Interpolación:** Ajusta al instante el tamaño de salida manteniendo la relación de aspecto:
      - *Original (100%):* Mantiene la resolución nativa completa.
      - *50% sin interpolación (2×2) y 25% sin interpolación (4×4):* Reducción mediante promediado exacto de bloques `2×2` o `4×4` sin interpolación cruzada entre vecinos ni *ringing* en estrellas puntuales (en recortes no divisibles entre 2 o 4, descarta hasta 1–3 px del borde derecho/inferior).
      - *4K UHD ($3840\text{ px}$ lado largo)*, *Web / Portfolio ($2048\text{ px}$ lado largo, por defecto)*, *Full HD ($1920\text{ px}$ lado largo)*, *Instagram / Vertical ($1350\text{ px}$ lado largo)* y *Personalizado...*: Reescalado Lanczos de alta fidelidad (o *binning* exacto si la resolución coincide con un factor entero `2×` o `4×`).
    - **Conversión de Espacio de Color sRGB:** Transforma matemáticamente el espacio lineal de 32 bits al perfil estándar internacional sRGB, evitando que los colores y la saturación se apaguen o distorsionen al subir la foto a plataformas web y aplicaciones móviles.
    - **Máscara de Enfoque Adaptativa (USM Post-Escalado):** Compensa la suavización natural generada por el algoritmo de reducción de resolución mediante un filtro de nitidez adaptativo con controles de *Cantidad* y *Radio*, resaltando estrellas puntuales y detalles nebulares sin producir halos.
    - **Firmas y Marcas de Agua:** Permite estampar texto de copyright o un logotipo PNG transparente con posicionamiento en 9 cuadrantes (esquinas, centros y bordes), control de escala porcentual y deslizador de opacidad (transparencia).
    - **Control Fino de Compresión JPEG / WebP:** Deslizador de calidad porcentual que calcula y muestra en tiempo real una estimación exacta del peso del archivo en disco (KB/MB) antes de guardarlo (o de ambos archivos en modo carrusel).
    - **Comparativa / Redes (Antes/Después y Carrusel):** Permite exportar en un clic sin pasar por otro editor:
      - *Modos de salida:* **Imagen única (Normal)**, **Imagen partida 50/50 (Vertical u Horizontal)** con línea divisoria opcional, y **Carrusel de 2 imágenes** (genera dos archivos consecutivos con sufijos y exactamente las mismas dimensiones, enfoque, calidad y perfil sRGB).
      - *Fuentes de comparación:* **Foto limpia vs Anotaciones (Plate Solver)** (cuando existen constelaciones/estrellas/Messier en el Revelador o Panorámicas), **Sin revelar (Base lineal) vs Revelado** (en el Revelador) y **Toma única externa** (permite elegir un RAW, FITS, TIFF, PNG o JPEG como imagen «Antes», aplicando auto-estirado si es lineal).
  - **TIFF 16-bit:** Para impresión o archivo maestro de máxima calidad.
  - **PSD Multicapa:** Exporta el proyecto completo conservando cada capa separada (Cielo, Suelo, Estrellas, Fondo Nebular, Capas Ráster con transformaciones afines espaciales 2D y Capas de Ajuste) y **con sus máscaras de capa reales y editables**, listas para continuar trabajando en cualquier editor compatible con PSD sin perder nada.

---

### Sección 10: Guardado y Gestión de Proyectos (.devloom)
AstroLoom permite congelar y reanudar todo tu flujo de trabajo en cualquier momento sin perder precisión ni calidad fotométrica.

* **¿Qué es un archivo `.devloom`?**
  * Es un contenedor comprimido (ZIP estándar) autocontenido que almacena el archivo `project.json` con todos los parámetros de revelado (deslizadores de exposición, contraste, GHS, balances, MTF, curvas tonales splines, versión de pipeline de composición `pipeline_version`), las máscaras espaciales de ajuste local y las capas ráster de filtros coronales en formato **PNG de 16 bits sin pérdida** (`uint16`) dentro de la carpeta `rasters/`, deduplicando por firma `blake2b` las máscaras o rasters idénticos para reducir tamaño manteniendo plena retrocompatibilidad. Ante presión de RAM en sesiones largas, el coordinador de memoria (`MemoryCoordinator`) vuelca automáticamente snapshots antiguos del historial a *spill* comprimido LZ4 sin perder pasos de Deshacer.
* **Compatibilidad y Migración de Proyectos Antiguos (v1 → v2):**
  * Los archivos `.devloom` creados antes de la versión 2 se abren automáticamente en modo legado (`v1`, orden *top-down* cuando no hay capas de imagen) para respetar su aspecto original. Al abrir uno, aparece el botón **`Migrar a Revelador v2 (orden inferior→superior)...`** en el Gestor de Capas: al pulsarlo muestra un aviso de confirmación sobre posibles cambios visuales, permite probar el resultado al instante, revertirlo con `Ctrl + Z` y guardar el proyecto solo si te convence.
* **Empaquetado de Capas StarNet:**
  * Si desacoplaste las estrellas con StarNet++, AstroLoom guarda dentro del `.devloom` las capas de *Fondo Nebular* y *Estrellas* en formato **TIFF comprimido de 16 bits** (`uint16`). Al reabrir el proyecto, tus capas separadas estarán listas inmediatamente sin necesidad de volver a ejecutar la red neuronal.
* **Incrustación Automática de Base en Temporales de Transferencia:**
  * Al guardar un `.devloom` que proviene de una exportación temporal de **Eclipse** (HDR/Collage), **Startrails**, **Meteoros** o **Panorámica** (así como de una imagen recortada o que ya tenía base incrustada), AstroLoom guarda la imagen base dentro del propio contenedor (`base/cropped_base.png`, PNG de 16 bits) para que futuras regeneraciones o limpiezas de `%TEMP%` no rompan la sesión. Al abrirlo, usa directamente esa base incrustada sin depender del TIFF externo (aumentando el tamaño del `.devloom`, especialmente en panorámicas grandes). Las imágenes propias del **Apilador** siguen referenciándose externamente salvo recorte o StarNet++.
* **Flujo de Trabajo y Atajos:**
  * **Guardar Proyecto (`Ctrl + S`):** Si el proyecto ya fue guardado previamente, sobrescribe los cambios de forma instantánea. Si es la primera vez, abre el diálogo para elegir ubicación y nombre.
  * **Guardar Como... (`Ctrl + Shift + S`):** Guarda una copia independiente del proyecto con otro nombre o en otra carpeta.
  * **Abrir Proyecto (`Ctrl + O`):** Permite seleccionar tanto archivos `.devloom` como imágenes astronómicas individuales (TIFF, FITS, PNG, JPG).
  * **Arrastrar y Soltar (Drag & Drop):** Puedes soltar cualquier archivo `.devloom` directamente sobre el lienzo del Revelador para cargarlo de inmediato.
* **Barra de Progreso y Reporte Paso a Paso:**
  * Las operaciones de guardado y apertura muestran un diálogo de progreso modal interactivo (`QProgressDialog`) y notifican cada etapa en el Registro de Actividad (empaquetado de capas, compresión de máscaras de 16 bits, verificación de integridad).
* **Protección contra Pérdida de Trabajo:**
  * Cuando realizas cambios en los controles o capas, el título de la ventana muestra un asterisco (`*`) indicando cambios pendientes. Si intentas abrir otro archivo o enviar una nueva imagen desde otro módulo (Apilador, Eclipses HDR/Collage, Startrails, Meteoros o Panorámicas) con cambios sin guardar, AstroLoom te preguntará qué hacer antes de continuar (y si el proyecto actual ya está guardado, lo reemplazará en silencio).
  * Toda imagen enviada desde otro módulo se abre como un proyecto nuevo (`Proyecto: Sin guardar *`), de modo que al pulsar `Ctrl + S` tendrás que asignarle un nombre nuevo y, si intentas cerrar sin guardarlo, recibirás un aviso.
* **Asistente de Re-vinculación de Imágenes Base:**
  * Si la imagen base original fue movida a otra carpeta o disco, AstroLoom detecta la ausencia y te muestra un diálogo con el **nombre exacto del archivo que busca**, permitiéndote localizarlo con un solo clic y continuar trabajando sin inconvenientes.
* **Scopes en Vivo (`RGB`, `Wave`, `Parade`, `Vect`) y Ponderación por Máscara:**
  * En la cabecera del panel **Histograma RGB en Vivo** puedes alternar entre **Histograma RGB**, **Waveform** (luminancia y canales por columna para detectar gradientes o viñeteo), **RGB Parade** (R, G y B lado a lado para neutralizar el fondo del cielo) y **Vectorscopio** (croma Cb/Cr Rec.709 en escala logarítmica con anillos de referencia 25 %/50 % y línea guía de tono piel a 123°).
  * El botón **`Máscara`** (*Solo selección*) pondera cualquiera de los cuatro scopes por la máscara de la capa seleccionada, permitiéndote analizar únicamente el cielo, el suelo o una zona pintada. Las alertas triangulares de recorte de sombras y luces siguen disponibles en las esquinas en todos los modos.
* **Lecturas RGB/L Ancladas (*Pinned Readouts*):**
  * Pulsa **`Ctrl + Clic Derecho`** sobre el lienzo para abrir el menú de lecturas fijas (el clic derecho normal sigue alternando **Zoom 1:1**). Puedes fijar varios puntos, arrastrarlos para moverlos, eliminarlos y elegir el formato (**`RGB + L (0–255)`**, **`Solo L (0–255)`** o **`Lineal [0..1]`**).
  * Las lecturas siguen el zoom y el paneo, se actualizan en tiempo real al editar y se ocultan automáticamente si caen en la mitad *Antes* del comparador **Split View**.
* **Control de Precisión en Deslizadores (`Shift` + Zona Muerta):**
  * Todos los deslizadores de precisión incluyen una zona muerta inicial de 4 px sin salto al hacer clic sobre el tirador y un modo de **ajuste fino 1/10 manteniendo `Shift`** (puedes pulsar o soltar `Shift` en mitad del arrastre sin saltos). Un arrastre mantenido se consolida siempre como **un único paso** de historial al soltar el ratón.
* **Historial Visual y Salto Multi-Paso (`Historial` encima del Histograma):**
  * En el panel derecho, justo encima del **Histograma RGB en Vivo**, dispones de la sección colapsable **`Historial`** (cerrada por defecto). Al desplegarla muestra cronológicamente el punto inicial, cada operación realizada con su nombre descriptivo, el **estado actual (`●`)** y en cursiva atenuada los pasos deshechos que aún puedes rehacer.
  * Los ajustes consecutivos sobre un mismo parámetro deslizante se agrupan en un solo paso para mantener el historial limpio.
  * Selecciona cualquier paso anterior o futuro en la lista y pulsa **`Deshacer N pasos hasta aquí`** / **`Rehacer N pasos hasta aquí`** (o haz **doble clic** sobre la fila) para saltar varios pasos de golpe. Si realizas una nueva edición tras retroceder, se descartan los pasos futuros posteriores a ese punto.
* **Historial Limpio:**
  * Al abrir un proyecto `.devloom`, el historial de Deshacer / Rehacer (`Ctrl+Z` / `Ctrl+Y`) se reinicia tomando el estado del proyecto como punto de partida base, evitando saltar accidentalmente a imágenes de sesiones anteriores.

---

## 5. Módulos 3 y 4: Eclipses (HDR y Collage)

* **Selector de Modo Solar / Lunar Ergonómico:** En la cabecera del módulo dispones de un selector por sub-pestañas integradas con iconografía visual específica (☀️ **Eclipse Solar** con corona dorada y 🌙 **Eclipse Lunar** con tinte cyan), lo que permite alternar instantáneamente entre los flujos de trabajo de corona solar y fases de sombra umbral.

### Módulo 3: Eclipses (HDR)
Durante un eclipse total de sol o de luna, el rango dinámico de la corona y el limbo solar/lunar excede con creces la capacidad lineal de cualquier sensor:

1. **Carga y Alineación Automática con Recorte ROI (Acelerado en Rust en v0.16.0):**
   * Carga la serie de exposiciones (desde tomas ultracortas de $1/4000\text{ s}$ para las protuberancias cromosféricas hasta $2\text{ s}$ o más para los tenues filamentos de la corona lejana).
   * El algoritmo calcula el centro y el radio del limbo mediante el kernel nativo multihilo en Rust `center_solar_disc_rs` con momentos espaciales en menos de 3 ms por toma (con escaneo radial refinado en dos pasadas, filtrado de tomas atípicas y suavizado *antialiasing* de 1 px en la máscara lunar) y delimita dinámicamente una **Región de Interés (ROI)** optimizada, acelerando el filtrado multiescala ~3x y reduciendo drásticamente el consumo de memoria RAM. Al abrir el **Visor Blink**, reutiliza la caché EXIF (ISO y exposición) ya escaneada para evitar lecturas repetidas.

2. **Fusión HDR Adaptativa y Estirado Asinh Luma (Acelerados en Rust en v0.16.0):**
   * Fusión de exposiciones en coma flotante de 32 bits acelerada con Rayon (`coronal_hdr_fusion_rs`) y estirado Asinh no lineal sobre el canal de luminancia (`asinh_stretch_luma_rs`) para proteger el color cromático de las llamaradas cromosféricas.
   * **Casilla "Traspaso gradual de exposición (anti-anillos de grano)":** En fusiones HDR convencionales, el corte brusco de tomas largas en el límite de saturación provoca un salto repentino en la varianza del grano local. Esta opción modula la ponderación suavemente mediante la relación de tiempos $t_i / t_{i-1}$, erradicando por completo los falsos anillos o halos anulares en las isófotas de bracketing al aplicar filtros de microcontraste posteriores.
   * **Casilla "Igualación fotométrica entre exposiciones (anti-costuras)":** Mide discrepancias reales de obturador y transparencia en celdas de 16 px suavizadas a 48 px respecto al apilado inicial, evitando microescalones entre exposiciones. Además, la alineación utiliza el radio lunar medido en la toma más corta no saturada y restringe la fusión al campo común observado sin replicar bordes.
   * **Casilla "Rechazar píxeles calientes y rayos cósmicos (anti-puntos)":** Descarta automáticamente en la fusión HDR picos aislados presentes en una única toma (píxeles calientes generados por temperatura elevada del sensor) evitando que la deriva de la montura los estampe en forma de pequeñas constelaciones de puntos de colores, manteniendo intactas las estrellas reales y protuberancias.

3. **Arsenal de Filtros Coronales Avanzados (Acelerados en Rust con Rayon):**
   * **Casilla "Límite interno automático (proteger limbo, protuberancias y perlas)":** Detecta desde los datos el borde blanco del limbo solar (*white rim*), protuberancias cromosféricas y perlas de Baily para excluirlos del soporte de los filtros coronales, limpiar la neblina H-alfa tenue antes de extraer detalle y conservar intacta la base HDR original en esas zonas sin generar halos ni artefactos.
   * **Steerable G2 (Freeman & Adelson 1991 / Weickert 1999) [Recomendado 2026]:** Calcula el tensor de estructura local de la corona para orientar analíticamente la respuesta de segunda derivada a lo largo de las líneas magnéticas locales. Sigue lazos cerrados y bucles curvados cerca del limbo con **más del 50% de reducción de ruido aleatorio** frente a filtros tangenciales.
     - *Deslizador Mezcla (Blend):* Regula la proporción de detalle direccional inyectado sobre la corona base.
   * **Gradiente Rotacional de Larson–Sekanina (Larson & Sekanina 1984):** Diferencia angular de segundo orden en coordenadas polares evaluada con interpolación cúbica de Keys ($a = -0.5$) libre de artefactos periódicos.
     - *Ángulo $\Delta\theta$:* Apertura angular de rotación (habitualmente $0.4^\circ$ para texturas ultra-finas o $1.0^\circ$ para chorros anchos).
     - *Casilla "Proteger protuberancias H-alfa (Anti-fantasmas)":* Analiza el exceso cromático $R/G > 1.12 \times \text{mediana}$ en la cromosfera y enmascara las protuberancias solares, impidiendo que generen copias fantasma oscuras a $\pm\Delta\theta$.
   * **Filtro SWAP / Misión PROBA2 de la ESA (Seaton et al. 2023):** Filtrado polar de mediana móvil ($\pm 15^\circ$) y compresión de potencia $I / (F + t_0)^{c_0}$ con reescalado por raíz cuarta en $[0.5, 2.0]$. **Genera una imagen solar autónoma completa**, revelando al mismo tiempo la estructura interna brillante y los filamentos externos tenues sin requerir mezclas adicionales.
     - *Ventana angular:* Sector azimutal de suavizado de fondo (por defecto $15.0^\circ$).
     - *Factor $c_0$:* Grado de compresión radial de la corona (por defecto $0.75$).
   * **WOW Bilateral Guiado Edge-Aware (Nativo en Rust en v0.17.1):** Descomposición à-trous con spline B3 normalizado, pares simétricos y pesos de rango calculados a partir de una guía sin bilateral, erradicando la inversión de signo en filamentos tenues y acelerado nativamente en Rust Rayon con filtrado gaussiano recursivo IIR.
     - *Escalas:* Número de niveles de descomposición de ondículas (por defecto 5).
     - *Casilla "Pesos de rango guiados":* Garantiza que el detalle fino mantenga siempre su signo fotométrico positivo y elimina halos en el limbo.
   * **NAFE (Noise Adaptive Fuzzy Equalization - Miloslav Druckmüller 2013 / Nativo en Rust en v0.17.1):** Ecualización difusa con vecindario de 129 px (12 componentes gaussianas), convoluciones FFT 2D nativas con `realfft` y compuerta de ruido adaptativa en el eje de intensidad ($12\times$ el ruido medido en la corona lejana), ejecutada en paralelo con Rust Rayon.
     - *Deslizador Sigma:* Umbral de adaptación de ruido difuso (por defecto $12.0$).
     - *Casilla "Modo de mezcla Overlay":* Combina el microcontraste NAFE en modo Superposición sobre la imagen base o muestra la salida directa.
   * **FNRGF Armónico Libre de Aliasing (Novedad v0.17.1):** Filtro de gradiente radial normalizado con descomposición armónica en frecuencia angular; procesa sectores equidistantes mediante FFT evitando completamente los patrones de muaré y aliasing de rejilla cartesiana en la corona media y exterior.
   * **Realce de Estructuras Oscuras / Cavidades y Canales de Filamentos (Novedad v0.17.1):** Deslizador dedicado para acentuar selectivamente las cavidades coronales oscuras y los canales de filamentos magnéticos donde la densidad del plasma es mínima, sin empastar el fondo ni saturar los bucles brillantes de plasma.
   * **Ecualización de Gradiente Crepuscular Asimétrico (Novedad v0.17.1):** Modela y neutraliza el gradiente asimétrico de cielo en el horizonte crepuscular durante la totalidad solar, permitiendo homogeneizar el fondo astronómico sin deformar la corona lejana.
   * **Ajustes de Precisión (Novedad v0.17.1):** Control independiente de **Radio Lunar Dual** (disco interno y limbo externo), **Balance Térmico Dual** para compensar gradientes térmicos del sensor, y botón de **Bypass A/B Instantáneo** para conmutar con un solo clic entre la vista procesada y la imagen original.
   * **NRGF Continuo sin Sesgo de Perfil (`Hermite`/`PCHIP`):** Normalización radial continua sobre anillos de 2 px centrados en su radio medio exacto $\bar{r}_k$, con spline cúbico monótono de Hermite (desesgado en pendiente y curvatura) para $\mu(r)$, dispersión $\sigma(r)$ centrada en el perfil continuo ajustada con PCHIP en $\log \sigma$, y compuerta radial suave (*Radial Gate*) que elimina anillos concéntricos residuales en coronas muy empinadas ($r^{-3}$).
     - *Casilla "Encadenar sectores angulares (chain)":* Restringe los perfiles a sectores angulares compartidos, evitando saltos de brillo en tomas con Luna descentrada o recortada por el encuadre.
   * **MGN Invariante (Morgan & Druckmüller 2014):** Descomposición multiescala en 6 frecuencias espaciales con adaptación dinámica a la escala de datos flotante (`data_scale`), eliminando variaciones de contraste por normalizaciones externas.
     - *Casilla "Ajuste polinómico local orden 2 en bordes (anti-halos MGN)":* Sustituye la media ponderada simple por un ajuste cuadrático local en la banda de borde de la máscara lunar para reducir halos conservando la invarianza de escala.
   * **Casilla "Normalización de detalle por anillos (Anti-quemado en Limbo)":** Mide la mediana y la dispersión MAD ($1.4826 \cdot \text{MAD}$) en anillos concéntricos de 2 px en torno al centro solar e interpola radialmente con función sigmoidal $\tanh$. Evita que el limbo solar brillante se sature en blanco puro o que el cielo exterior se empaste.

4. **Comparador Interactivo de Pantalla Dividida (Split-View, Novedad v0.17.1):**
   * Incorpora un modo de inspección en pantalla dividida interactiva con cortina deslizable en tiempo real:
     - **División Vertical:** Permite contrastar el antes (izquierda) y después (derecha) arrastrando la línea divisoria por el lienzo.
     - **División Horizontal:** Divide superior e inferior para evaluar la corona en diferentes elevaciones.
   * Totalmente fluido y reactivo, facilitando la calibración milimétrica de cualquier filtro coronal antes de consolidarlo.

5. **Pipeline Reactivo de Doble Fase (Proxy 50% y Render Final 1:1, Novedad v0.17.1):**
   * Mientras ajustas deslizadores y parámetros, el cálculo se evalúa instantáneamente sobre un proxy reactivo al 50% de resolución, reduciendo el tiempo de respuesta a décimas de segundo.
   * Al pulsar el botón de exportación o confirmar el procesado, AstroLoom ejecuta automáticamente el renderizado a máxima fidelidad 1:1 a resolución completa nativa.

6. **Exportación Nativa a PSD Multicapa (16 Bits):**
   * Pulsa el botón **"Exportar PSD Multicapa"** para generar automáticamente un proyecto `.psd` de 16 bits por canal listo para editores externos compatibles con PSD, estructurado en capas maestras estandarizadas (`Fondo HDR Base`, `01 NRGF`, `02 WOW Edge-Aware`, `09 NAFE`, `11 Steerable G2`, `15 Larson-Sekanina`, `16 SWAP`) con sus modos de mezcla nativos (`Normal`, `Overlay`), permitiendo ajustar la opacidad de cada filtro de forma no destructiva.

7. **Transferencia Directa de la Pila Coronal al Revelador:**
   * Pulsa el botón **«Transferir Pila Coronal al Revelador»** en la barra de acciones de la pestaña de Eclipses.
   * Se abrirá el diálogo interactivo de **Configuración de Pila Coronal Multicapa**, permitiéndote seleccionar qué filtros astronómicos computar (NRGF, SWAP, Larson-Sekanina, Steerable G2, NAFE, WOW Bilateral Guiado y MGN Multiescala).
   * Cada filtro viene preconfigurado con su modo de fusión óptimo (`Luminosidad`, `Trama`, `Luz Suave`, `Normal`) y su opacidad recomendada por defecto para un revelado físico equilibrado.
   * Un proceso en segundo plano asíncrono (`QThread`) calculará secuencialmente los filtros seleccionados sin bloquear la interfaz y conmutará automáticamente a la pestaña **2. Revelador / Editor**, montando toda la composición multicapa en el lienzo.
   * En el Revelador dispondrás de control total no destructivo: graduar opacidades, conmutar visibilidad con un clic, cambiar modos de fusión, retocar con el pincel de máscara o aplicar curvas tonales específicas a cada filtro.

8. **Calibración Espectral y Flujo de Trabajo:**
   * **Balance de Blancos Coronal Automático:** Muestrea fotométricamente el anillo coronal intermedio ($1.2 - 1.8 R_\odot$) para neutralizar dominantes de dispersión atmosférica manteniendo intacta la crominancia roja de las protuberancias solares ($H\alpha$).
   * **Reducción de Ruido Cromático Local:** Suavizado selectivo en los canales de color ($A, B$) guiado por la señal coronal con máscara protectora del limbo para suprimir grano térmico sin emborronar estructuras.
   * **Exportación y Envío:** Guarda directamente en formato **TIFF de 16 bits** de máxima calidad o pulsa **Enviar al Revelador** para transferir una imagen aplanada rápida o la pila completa multicapa.

### Módulo 4: Eclipses (Collage)
* Selecciona las fotos clave de las distintas fases (inicio parcial, totalidad, final parcial).
* Elige una trayectoria de composición: *Línea recta diagonal, Arco parabólico o Diamante concéntrico*.
* AstroLoom monta las fases en orden cronológico sobre tu foto de paisaje con espaciado regular y fusión transparente.

---

## 6. Módulo 5: Trazas de Estrellas (Startrails)

Especializado en transformar cientos de fotos fijas en espectaculares círculos de movimiento celeste con acumulación secuencial en streaming SIMD y recuperación cartesiana de color en Rust (`accumulate_startrail_step_rs` y `recover_star_trail_colors_rs`).

* **Flujo y Secciones de Trabajo:**
  1. `1. Calibración y Tomas`: carga las tomas *Lights*, *Darks*, *Flats*, *Bias* y *Suelo*.
  2. `Corrección Óptica de Lente (.lcp)`: activa opcionalmente la rectificación de distorsión geométrica y TCA (si hay *Master Flat*, el viñeteo del perfil se desactiva automáticamente).
  3. `2. Fusión de Suelo Limpio (Separación Cielo / Suelo)`: define o detecta por IA la máscara de horizonte justo tras elegir el perfil óptico, alineada automáticamente con la geometría del objetivo.
  4. `3. Algoritmo de Trazas (Cielo)`: elige *Máximo Estándar* o *Modos Creativos (Cometa / Fundido / Destello)*, supresión de satélites, relleno de huecos y realce de color estelar.
  5. `4. Vídeo Time-Lapse de la Circumpolar (Opcional)` y `5. Exportación y Acabado`.
* **Modos de Apilado y Modos Creativos:**
  * *Máximo (Lighten):* El modo clásico que mantiene los trazos continuos sin oscurecer.
  * *Cometa y Modos Creativos (Fundido / Destello):* Permite elegir dirección de cometa (*hacia atrás*, *hacia adelante*, *doble simétrico*) o perfiles de *Fundido inicial (`Fade In`)*, *Fundido final (`Fade Out`)*, *Destello inicial (`Flash In`)* y *Destello final (`Flash Out`)* combinados con curvas *lineal*, *cosenoidal* o *exponencial*.
  * *Relleno de Huecos (Gap Filling):* Si la cámara tardó 1 segundo entre foto y foto, este filtro rellena las micro-interrupciones para que las trazas sean líneas continuas perfectas.
* **Purga Inteligente Anti-Satélites por Transformada de Hough (Novedad v0.17.0):**
  * Detección geométrica lineal ultrarrápida a escala 50% basada en `cv2.HoughLinesP` con evaluación monocanal.
  * Identifica y suprime con precisión matemática las estelas rectilíneas de satélites artificiales y trayectorias de aviones sin degradar las trazas circumpolares naturales de las estrellas.
* **Eliminación de Tráfico Aéreo:**
  * Detecta y suprime automáticamente las luces intermitentes rojas y verdes de los aviones para que no estropeen las trazas.
* **Suelo Estático:**
  * Fusiona una toma limpia del terreno para que los árboles o rocas se vean nítidos y libres de ruido.
* **Pestañas de Calibración Unificadas y Master Flat (Novedad v0.18.0):**
  - Soporte integral de calibración científica mediante pestañas especializadas: **Lights** (tomas de trazas), **Darks** (ruido térmico), **Flats** (viñeteo y motas ópticas), **Bias** (ruido de lectura) y **Suelo** (paisaje estático).
  - Generación y aplicación matemática automática de Master Flat para corregir la caída perimétrica de luz y manchas antes de acumular las trazas estelares.
* **Gestor Tabular y Cronograma de Sesión (`SeriesFilesTableWidget` y `SessionTimelineWidget`, Novedad v0.18.0):**
  - Tabla de fotogramas enriquecida con miniaturas cacheadas en memoria, lectura de metadatos EXIF e indicadores de calibración.
  - Cronograma visual interactivo que permite seleccionar, aislar o recortar segmentos temporales de la noche con un solo gesto del ratón.
* **Barra de Progreso Integrada en Lienzo (`CanvasFooterBar`, Novedad v0.17.0):**
  * Muestra el porcentaje y fotograma activo directamente en la base del lienzo con soporte de cancelación reactiva instantánea.

---

## 7. Módulo 6: Lluvias de Meteoros

El módulo de **Lluvias de Meteoros** está diseñado específicamente para capturar cientos de tomas a lo largo de una noche durante el pico de una lluvia de estrellas (Perseidas, Gemínidas, Líridas, etc.) y componer una imagen final donde todos los bólidos y meteoros reales converjan con rigor astronómico en el radiante celeste, eliminando automáticamente satélites y aviones, y fusionando cada traza sin emborronar las estrellas ni añadir ruido de fondo.

### 7.1 Filosofía y Arquitectura Híbrida

* **Escaneo Ultrarrápido en Binning 2:1 (Rust Rayon / C-Level):**
  * Analizar 100 a 200 fotos RAW de 24 a 45 megapíxeles a resolución nativa requeriría decenas de minutos. AstroLoom implementa un escaneo previo en submuestreo 2:1 optimizado con kernels paralelos en Rust (`meteor_positive_diff_and_stats_rs`), detectando todas las trazas de la sesión en pocos segundos (~8 a 18 s para 160 tomas RAW).
* **Fusión Fotométrica Garantizada en Resolución Nativa 1:1:**
  * Una vez curadas y seleccionadas las trazas en la tabla, el motor lee exclusivamente los archivos originales al 100% de su resolución nativa (por ejemplo, $6064 \times 4040$). El escalado de coordenadas y el recorte vectorial se realizan con precisión subpíxel, garantizando la máxima nitidez de los detalles del bólido sin artefactos ni pérdida de resolución.
* **Alineación Astrométrica y Reproyección al Radiante:**
  * Al girar la Tierra durante la noche, las constelaciones se desplazan por el encuadre. Si se apilaran las fotos directamente, las trazas no convergerían en su origen físico real. AstroLoom calcula matrices homográficas mediante asterismos y triángulos estelares respecto a una toma de referencia, rotando cada meteoro para que apunte fielmente al radiante de la lluvia activa.
* **Fusión por Cápsula Vectorial y Modo Aclarar (Lighten) Fotométrico:**
  * En lugar de insertar rectángulos toscos que ensucian el cielo, AstroLoom genera una cápsula vectorial continua subpíxel (`compute_meteor_capsule_mask_rs`) ceñida al trazo del meteoro con un desvanecimiento Hermite (*smoothstep*).
  * El motor calibra y neutraliza el fondo de cielo RGB local en cada fotograma antes de componer en modo *Aclarar (Lighten)* fotométrico directamente sobre el *bounding box* en Rust (`blend_meteor_capsule_lighten_rs`), sin crear matrices intermedias de 288 MB. Esto evita por completo halos blanquecinos o descompensación tonal, integrando el meteoro de forma natural sobre el fondo estelar limpio.

---

### 7.2 Flujo de Trabajo Paso a Paso

```mermaid
flowchart TD
    A["1. Ingesta de Serie Temporal"] --> B["2. Corrección Óptica de Lente (.lcp)"]
    B --> C["3. Máscara de Horizonte y Suelo"]
    C --> D["4. Detector de Meteoros y Trazas"]
    D --> E["5. Radiante Celeste y Clasificación"]
    E --> F["6. Fusión Fotométrica y Acabado"]
    F --> G["7. Exportación y Acabado"]
```

#### Paso 1: Ingesta de Serie Temporal
1. Haz clic en **"Cargar Serie..."** (o arrastra archivos) para añadir la serie continua de tomas (RAW, DNG, TIFF o FITS). Al cargar las tomas se detecta automáticamente el perfil de lente por EXIF.
2. Selecciona una toma base y pulsa **"Marcar REF"** para fijar el encuadre de referencia astronómica y composición.

#### Paso 2: Corrección Óptica de Lente (.lcp)
* Opcionalmente activa **"Corregir distorsión geométrica"** y elige un perfil `.lcp` o Lensfun (con corrección de aberración cromática lateral TCA y *Auto-Crop*).
* Cuando está activo, AstroLoom rectifica la previsualización, la detección de horizonte por IA, el escaneo rápido, las homografías hacia la toma de referencia, la fusión 1:1 y la exportación PSD multicapa. Esto mejora la alineación en bordes y el cálculo del radiante en objetivos gran angulares (14–24 mm) y mantiene coherencia geométrica si cargas un cielo apilado rectificado desde el Apilador.
* *Nota:* Si usas **"Cargar Cielo Apilado..."** en la Sección 6 con una imagen ya rectificada en el Apilador, AstroLoom la conserva sin aplicar una segunda corrección encima.

#### Paso 3: Máscara de Horizonte y Suelo
Para evitar que el viento en copas de árboles, antenas o luces en tierra provoquen falsas detecciones:
1. Haz clic en **"Detectar por IA"**, **"Cargar Archivo..."** o **"Del Apilador"**.
2. Si generas la máscara por IA con el perfil de lente activo, la segmentación se calcula directamente sobre la geometría rectificada; si cargas o importas una máscara sin rectificar, se adapta automáticamente al perfil activo durante el escaneo y la fusión.

#### Paso 4: Detector de Meteoros y Trazas
En el panel lateral izquierdo encontrarás los controles que gobiernan el algoritmo de detección diferencial:
* **Montura:** *Trípode Fijo (Suelo Estático)* o *Star Tracker (Seguimiento)* (con máscara fija o dinámica IA).
* **Sensibilidad Detección ($\sigma$):** Define cuántas desviaciones estándar por encima del ruido de fondo debe elevarse una traza para ser detectada (por defecto `4.2 σ`).
* **Longitud Mínima (px):** Filtra destellos de ruido térmico, rayos cósmicos o residuos estelares cortos en esquinas de gran angular (por defecto `24 px`; en objetivos muy luminosos/angulares con coma en bordes puede convenir subirlo a `35–45 px`).
* **Relación de Aspecto (Elongación):** Exige que el objeto sea visiblemente lineal (largo vs ancho), descartando estrellas puntuales o manchas circulares.
* **Filtros Inteligentes Anti-Parásitos:**
  * *Descartar trazas de satélites (Starlink):* Analiza la continuidad colineal a través de fotogramas contiguos (satélites que cruzan en 2 o 3 tomas sucesivas) y los cruces en 'X' dentro del mismo fotograma, clasificándolos automáticamente como satélite.
  * *Descartar balizas de aviones (Rojo/Verde):* Analiza la fotometría espectral a lo largo de la traza para detectar luces estroboscópicas rojas y verdes de navegación aérea.
  * *Clasificación de Esporádicos (Sección 5):* Compara la inclinación del vector de la traza respecto a la posición calculada del radiante astronómico. Las trazas que divergen por encima de la tolerancia se catalogan como "Meteoro Esporádico".

#### Paso 5: Escaneo, Galería de Culling y Radiante
1. Pulsa **"ESCANEAR SERIE DE METEOROS"**.
2. El motor procesará en segundo plano todas las tomas a gran velocidad. Al finalizar, la tabla inferior (**Galería de Trazas Detectadas / Culling Interactivo**) se poblará automáticamente con cada candidato hallado.
La tabla de culling es la herramienta central de supervisión del fotógrafo:
* **Información por Traza:** Cada fila muestra la casilla de inclusión, el ID único, el nombre de archivo origen, su clasificación (*Meteoro Radiante*, *Esporádico*, *Satélite*, *Avión*), longitud en píxeles, ángulo de inclinación, brillo de pico, multiplicador de brillo individual y divergencia en grados respecto al radiante.
* **Brillo Individual por Meteoro:** Al seleccionar cualquier traza en la tabla, el deslizador **`Brillo Individual`** (`0.25x`–`3.00x`, doble clic para restablecer a `1.00x`) permite realzar o atenuar solo ese bólido preservando intacto su gradiente longitudinal (cabeza brillante y cola decreciente). Se combina multiplicativamente con el *Realce de Flujo* global, se refleja al instante en el preview proxy temporal, se respeta al exportar el PSD multicapa y se persiste automáticamente en la sesión `.meteorloom`.
* **Acciones Masivas Rápidas:**
  * **"Incluir Todos":** Activa todas las trazas del lote.
  * **"Descartar Aviones/Satélites":** Desmarca con un solo clic cualquier traza clasificada como avión o satélite.
  * **"Descartar Esporádicos":** Desmarca los bólidos erráticos que no proceden del radiante principal si deseas una composición purista de la lluvia.
* **Inspección en el Visor:**
  * Al hacer clic en cualquier fila de la tabla, el visor muestra la toma original correspondiente.
  * **Resaltar Traza:** Dibuja una retícula amarilla en forma de cápsula alrededor del meteoro activo con su etiqueta de ID y longitud.
  * **👁️ Resaltar Todas (Novedad v0.17.0):** Muestra de forma simultánea sobre el lienzo todas las cápsulas y etiquetas de los meteoros activos seleccionados, tanto sobre los fotogramas fuente individuales como re-proyectadas sobre la imagen compuesta de referencia.
  * **🔍 Centrar Traza (1:1):** Ajusta instantáneamente el zoom del visor al 100% centrado sobre el meteoro seleccionado para evaluar su color, detalle y veracidad sin tener que buscarlo manualmente.
  * **👁️ Ver Compuesto:** Botón conmutable que permite alternar entre la toma individual seleccionada y el compuesto final fusionado, manteniendo las retículas y selecciones sincronizadas en todo momento.
  * **Barra de Progreso Integrada (`CanvasFooterBar`, Novedad v0.17.0):** Monitorea el escaneo de la sesión y la fusión en la base del lienzo con cancelación reactiva.

#### Paso 6: Fusión Fotométrica y Generación del Compuesto
1. **(Solo en Trípode Fijo) Deslizador `Instante Cielo:`:** Permite elegir cualquier hora continua de la noche entre la primera y la última toma para encuadrar la Vía Láctea y el radiante sobre el paisaje sin perder los meteoros capturados horas antes o después (doble clic en `"Instante Cielo:"` restablece la toma de referencia).
   * Al moverlo, AstroLoom precompone en segundo plano los meteoros activos en una capa proxy ampliada (que conserva trazas inicialmente fuera de encuadre) y rota cielo, trazas, retículas y radiante en tiempo real (*O*(1)) manteniendo el suelo estático bajo la máscara de horizonte.
   * La fusión pesada desde RAWs originales no se dispara hasta pulsar el botón principal.
2. Cuando estés satisfecho con las trazas marcadas y el instante elegido, pulsa **"FUSIONAR LLUVIA DE METEOROS"**. Durante la carga previa del fotograma maestro y la fusión, el botón permanece activo como **"DETENER FUSIÓN"** para cancelar limpiamente en cualquier momento.
3. **Alineación Astrométrica en 3 Niveles (v0.20.0):** AstroLoom calcula automáticamente la transformación de cada fotograma hacia la toma de referencia mediante *Plate Solving* offline con interpolación temporal EXIF en rotación SO(3), respaldo por asterismos/ORB enmascarando el suelo y encadenamiento adyacente para sesiones largas, recalculando el radiante si cambias la toma de referencia.
4. En resolución nativa 1:1, si seleccionaste un instante distinto a la referencia (sin cielo apilado externo), el motor toma automáticamente como cielo base el fotograma real más cercano a esa hora para evitar huecos en esquinas u horizonte, reproyectando cada meteoro con precisión subpíxel sobre un paisaje limpio y estrellas puntuales.

#### Paso 7: Exportación y Sesión
* **💾 Guardar Compuesto:** Exporta la imagen final fusionada en formato TIFF de 16 o 32 bits de alta profundidad.
* **🚀 Enviar al Revelador:** Transfiere el resultado directamente a la pestaña *Editor / Revelador* para aplicar estirado GHS, curvas tonales o realce de color sin salir de AstroLoom.
* **📑 Exportar PSD Multicapa:** Genera un archivo `.psd` multicapa a 16 bits donde:
  * La capa base contiene la toma de referencia, el cielo rotado al instante elegido o el cielo apilado maestro.
  * Cada meteoro se exporta en una **capa independiente** configurada en modo de fusión *Aclarar*, recortada estrictamente a su recuadro de delimitación (*bounding box*) para optimizar el peso del archivo a unos pocos cientos de megabytes. Esto te permite ajustar la opacidad, borrar imperfecciones o aplicar máscaras individuales en editores compatibles con PSD.
* **💾 Guardar / Cargar Sesión (`.meteorloom`):** Guarda en un único archivo contenedor ZIP autocontenido la serie de tomas, exclusiones, referencia, parámetros, candidatos detectados, homografías, astrometría `SO(3)`, instante elegido (`target_time_ts`), radiante y todas las máscaras PNG de 8 bits (referencia y por frame) para reanudar o re-exportar en cualquier momento (reconstruyendo automáticamente la astrometría desde homografías y EXIF en sesiones antiguas cuando están disponibles).

---

## 8. Módulo 7: Panorámicas (Mosaicos)

Permite ensamblar mosaicos gigantes del cielo nocturno (por ejemplo, el arco completo de la Vía Láctea de horizonte a horizonte de 180° o 360°), integrando apilado por ráfagas y cosido de alta fidelidad astronómica.

* **Modo Ráfaga / Apilado Previo por Tesela (Burst Stacking):**
  * Reduce drásticamente el ruido de cada panel antes del cosido final. Puedes definir un número fijo de tomas por tesela (2 a 10) o utilizar la detección automática por tiempo entre capturas.
  * *Soporte de Montura:*
    * **Trípode Fijo:** Alineación traslacional para promediar y limpiar ruido sin deformar el horizonte terrestre.
    * **Star Tracker:** Seguimiento sidéreo que compensa el movimiento aparente de la esfera celeste.
  * *Separación Cielo/Suelo con Auto-Máscara IA:* Desacopla automáticamente el terreno del firmamento y realiza una fusión con anti-ghosting para evitar desenfoques en vegetación u horizontes.
* **Registro Guiado por Estrellas (Star Triangle Matching):**
  * Utiliza un buscador astronómico basado en asterismos de 4 estrellas y triángulos invariantes con árbol k-d 4D nativo en Rust (`build_star_asterisms_rs`, `match_star_asterisms_rs`) resolviendo correspondencias en < 2 ms por panel ($50\times$ más rápido que SciPy), encontrando puntos de coincidencia precisos incluso en campos oscuros profundos donde algoritmos diurnos estándar (ORB/SIFT) no detectan suficiente contraste.
* **Proyección y Geometría:**
  * *Esférica:* Recomendada para grandes campos con distorsión angular acentuada y arcos de horizonte amplio.
  * *Cilíndrica:* Recomendada para panorámicas lineales con horizonte plano.
  * *Corrección de Ondulación (Wave Correction):* Nivela automáticamente la línea del horizonte.
  * *Curvatura de Arco Zero-Mesh (Arch Curvature, Novedad v0.17.2):* Algoritmo analítico nativo en Rust Rayon que deforma armónicamente el arco galáctico o el horizonte de manera continua y sin mallas poligonales, evitando artefactos angulares.
* **Fotometría y Fusión:**
  * *Ajuste Fotométrico Conjunto RGB y Viñeteado Radial (`Auto (Medir)`):* Estima en `float32` sobre los solapamientos entre paneles tanto el modelo radial compartido de viñeteo ($\log V(r) = a r^2 + b r^4$) como las ganancias independientes por panel y canal RGB mediante IRLS robusto (descartando paralaje, nubes o trazas), homogeneizando brillo y balance de color en mosaicos grandes con gradiente atmosférico. Si se desmarca **Auto (Medir)**, aplica la fuerza manual del deslizador junto a las ganancias RGB; si hay un perfil de lente con corrección de viñeteo activa, evita duplicar el viñeteo y nivela únicamente las ganancias RGB.
  * *Fusión Multibanda Robusta en Rust y Límite Dinámico de RAM (v0.19.4):* Descomposición Laplaciana multinivel acelerada en Rust (`MultiBandBlenderRs`), composición cielo/suelo *in-place* (`compose_sky_ground_sdf_inplace_rs`) y selector de megapíxeles máximos del lienzo (`Auto` según la RAM disponible a ~75 MB/MP pico, topes fijos o `Sin límite`).
  * *Previsualización Rápida Borrador (Fast Draft Preview al 25%, Novedad v0.17.2):* Generación interactiva a cuarto de escala para inspeccionar el mosaico completo, validar costuras y calibrar la curvatura en pocos segundos antes de iniciar el cosido final de gigapíxeles.
  * *Recorte Automático Acelerado en Rust:* Encuentra y extrae el rectángulo máximo inscrito completamente cubierto de datos mediante un algoritmo nativo de programación dinámica sobre histogramas $O(H \times W)$ en menos de 2 ms, garantizando un recorte limpio y sin marcos negros en panorámicas gigapíxel.
* **Gestión de Sesiones (`.astropano`):**
  * Guarda y restaura todas las teselas cargadas, casillas de inclusión, disposición de cuadrícula y parámetros de procesado para retomar proyectos en cualquier momento.

---

## 9. Visor de Inspección Rápida y Descarte (Blink Viewer, Novedades v0.17.0 / v0.18.0)

AstroLoom incorpora un visor de inspección secuencial (*Blink Viewer*) diseñado para examinar y cribar a gran velocidad series temporales de capturas astronómicas (tomas RAW/TIFF para apilado, circumpolares, meteoros o eclipses):
* **Reproducción Cíclica en Bucle (Blink Loop, Novedad v0.18.0):** Reproduce la secuencia de tomas hacia delante o en ciclo continuo con velocidad seleccionable (`1`, `3`, `5` o `10 fps`, `1 fps` por defecto) y precarga asíncrona en memoria (hasta 120 fotogramas proxy) para evitar bloqueos al cambiar de foto o mover el ratón, permitiendo detectar de un vistazo nubes en movimiento, variaciones de transparencia atmosférica, trazas de satélites o saltos de montura. La casilla **Auto-Estirado (LUT)** arranca desactivada por defecto y puede activarse al inspeccionar tomas lineales oscuras.
* **Navegación Manual Ágil y Cribado con Teclado:** Utiliza las flechas de dirección (`←` / `→`) para avanzar o retroceder fotograma a fotograma, y pulsa la tecla `Espacio` para descartar o re-incluir la toma activa al instante.
* **Cronograma de Sesión y Tabla con Miniaturas (`SessionTimelineWidget` y `SeriesFilesTableWidget`, Novedad v0.18.0):** Barra de tiempo interactiva integrada que agrupa las tomas por sesiones horarias, permitiendo acotar intervalos temporales y cribar fotogramas desde la tabla con miniaturas generadas en segundo plano.
* **Métricas Estelares y Calidad en Tiempo Real (Novedad v0.18.0):** Análisis fotométrico instantáneo de cada toma mostrando en la barra lateral el valor medio de FWHM (anchura a media altura estelar), la excentricidad/redondez de estrellas, el número total de estrellas detectadas y la puntuación de calidad de fondo de cielo.
* **Inspección de Zoom y Pan Sincronizados:** Examina detalles a escala 1:1 o cualquier factor de zoom; la posición se mantiene idéntica al conmutar entre fotogramas para verificar la puntualidad y el foco de las estrellas.
* **Histograma y Estadísticas Dinámicas:** Representación gráfica en tiempo real de los canales RGB con percentiles de clipping para detectar subexposición o saturación excesiva.

---

## 10. Atajos de Teclado y Consejos de Productividad

| Atajo | Acción |
| :--- | :--- |
| `Ctrl + S` | Guardar proyecto actual del Revelador (`.devloom`). |
| `Ctrl + Shift + S` | Guardar proyecto como... con nuevo nombre (`.devloom`). |
| `Ctrl + O` | Abrir proyecto `.devloom` o imagen base en el Revelador. |
| `Ctrl + Z` | Deshacer el último cambio de parámetros o pincel. |
| `Ctrl + Y` / `Ctrl + Shift + Z` | Rehacer la acción deshecha. |
| `Ctrl + Alt + Shift + E` | Estampar visible: fusiona la pila actual en una nueva capa ráster superior. |
| `Alt + I` | Abre el inspector flotante de metadatos FITS / EXIF / `.devloom` (`I` dentro del Visor Blink). |
| `Espacio` | Conmutar inclusión / descarte del fotograma activo en el visor Blink Viewer. |
| `←` / `→` | Fotograma anterior / siguiente en el visor Blink Viewer. |
| `J` | Alternar advertencia de recorte (Clipping: sombras azules, luces rojas). |
| `Y` / `\` | Activar / Desactivar el comparador Antes / Después (Split-View). |
| `Shift + Y` | Conmutar orientación del comparador Antes / Después (Vertical ↔ Horizontal). |
| `W` | Activar pipeta interactiva de Balance de Blancos en el lienzo. |
| `Z` | Activar / Desactivar lupa de inspección flotante con zoom dinámico. |
| `C` / `Ctrl + 1` / `Ctrl + 0` | Conmutar Zoom 1:1 nativo / Activar Zoom 1:1 / Ajustar a pantalla (Fit). |
| `M` | Conmutar modo de máscara y trazado de suelo. |
| `Espacio + Arrastre` | Moverse por la imagen (*pan*) en cualquier nivel de zoom. |
| `Ctrl + Arrastre` *(en Recorte)* | Trazar línea guía de nivelación horizontal o vertical (Regla). |
| `Rueda del Ratón` | Zoom continuo interactivo centrado en el cursor. |
| `Doble Clic en Etiqueta` | Resetea cualquier control deslizante a su valor por defecto. |
| `Shift + Arrastre` *(en deslizador)* | Ajuste de alta precisión (1/10 de la sensibilidad normal). |
| `Doble Clic en Tirador de Capas` | Restaura la altura óptima automática de la lista de capas. |
| `Clic Derecho en Canvas` | Alterna Zoom 1:1 nativo / Ajustar a pantalla (Fit). |
| `Ctrl + Clic Derecho en Canvas` | Menú de lecturas RGB/L ancladas (añadir, quitar, cambiar modo). |
| `[ / ]` | Disminuir / Aumentar el tamaño del pincel de máscara. |
| `Shift + Pincel` | Conmuta temporalmente al modo goma de borrar de la máscara. |

---

> [!TIP]
> **Consejo de Oro para Revelado:** No intentes estirar la imagen al máximo en un solo paso. Realiza primero un estirado moderado con GHS (Sección 3), mitiga la luz del horizonte (Sección 2), desacopla las estrellas con StarNet++ (Sección 5), y luego dale el volumen final al polvo galáctico mediante el Glow Orton y la Claridad.

## 11. Fundamentos Científicos, Algoritmos y Agradecimientos

AstroLoom integra una base de cálculo numérico rigurosa que combina algoritmos clásicos de astrofotografía, modelos de visión por computador, redes neuronales y formulaciones científicas punteras procedentes de misiones espaciales y literatura astrofísica revisada por pares. A continuación se desglosan los fundamentos matemáticos de los módulos principales y el catálogo bibliográfico de referencia.

---

### 11.1 Módulo 1: Apilador (Stacker)

* **Detección y Emparejamiento de Asterismos (Star Triangle Matching):**
  * Localiza centroides estelares mediante ajuste gaussiano bidimensional subpíxel. Para la correspondencia entre tomas, construye polígonos invariantes a rotación, escala y traslación basados en triángulos de estrellas con indexación espacial mediante árbol k-d 4D acelerado en Rust (`build_star_asterisms_rs`), resolviendo emparejamientos en menos de 2 ms incluso con estrellas deformadas por seeing.
* **Alineación No Rígida por Splines de Placa Delgada (Thin Plate Splines - TPS):**
  * Corrige la distorsión periférica causada por rotación de campo en tomas gran angular o desalineación polar del tracker. Ajusta una función de deformación elástica biparalela interpolada con kernel Lanczos de 4 lóbulos (`cv2.INTER_LANCZOS4`), eliminando aberraciones marginales en las esquinas.
* **Normalización Fotométrica Previa (Linear Fit):**
  * Para compensar variaciones de transparencia atmosférica, pasos de nubes tenues o viñeteo diferencial, se aplica un ajuste por regresión lineal en cada canal:
    $$I'_k(x, y) = a_k \cdot I_k(x, y) + b_k$$
    donde la pendiente $a_k$ iguala la dispersión fotométrica y el pedestal $b_k$ unifica el nivel de fondo respecto a la toma de referencia.
* **Integración Kappa-Sigma Adaptativa Ponderada por Calidad:**
  * Cada píxel se evalúa a lo largo del eje temporal. Se calculan la mediana y la dispersión absoluta de la mediana ($\text{MAD}$):
    $$\sigma = 1.4826 \cdot \text{MAD}$$
    Los valores que caen fuera de $[\text{mediana} - \kappa \cdot \sigma, \, \text{mediana} + \kappa \cdot \sigma]$ se rechazan (eliminando trazas de satélites y rayos cósmicos). Los píxeles supervivientes se promedian ponderando cada fotograma en proporción inversa a su dispersión estelar ($w_i = 1 / \text{FWHM}_i^2$), maximizando la nitidez y la relación señal/ruido final.
* **Fusión de Suelo Anti-Ghosting y Transición SDF:**
  * Para escenas nocturnas con paisaje terrestre, el suelo se combina mediante percentil mínimo ($P_{10}$) para suprimir elementos móviles (ramas mecidas por viento, personas). La unión con el cielo estrellado se modela mediante campos de distancia con signo (*Signed Distance Fields*, SDF), produciendo una transición continua de 5 px sin halos oscuros ni bordes dobles.

---

### 11.2 Módulo 2: Revelador (Developer)

* **Modelado y Extracción de Gradientes por Muestreo RBF 2D:**
  * Modela la contaminación lumínica caótica mediante Funciones de Base Radial multiescala evaluadas en paralelo en Rust (`fit_and_eval_rbf_proxy`). A diferencia de polinomios de bajo orden que divergen en los bordes, el RBF interpola suavemente la radiometría del cielo excluyendo estrellas y suelo con complejidad de memoria acotada.
* **Estirado Analítico MTF Invertible y GHS:**
  * **Midtone Transfer Function (MTF):** Curva de transferencia de tonos medios analítica dada por:
    $$MTF(x, m) = \frac{(m - 1) \cdot x}{(2m - 1) \cdot x - m}$$
    AstroLoom implementa su inversa matemática estricta para garantizar que la compresión y descompresión de datos lineales en etapas neuronales no altere la escala fotométrica original.
  * **Generalised Hyperbolic Stretch (GHS):** Estiramiento hiperbólico local que expande el contraste en torno a un punto de simetría $S$ con factor de estirado $D$ y protección de luces altas $b$, permitiendo levantar nebulosas tenues sin quemar los centros galácticos ni engrosar núcleos estelares.
* **Calibración Fotométrica del Color (PCC contra Gaia DR3):**
  * Realiza fotometría de apertura circular sobre las estrellas del campo y cruza los flujos observados con los colores $(BP - RP)$ del catálogo estelar espacial **Gaia DR3** de la ESA. La recta de regresión de calibración de ganancia cromática ($k_r, k_b$) se ajusta mediante el estimador no paramétrico robusto **Theil-Sen** en Rust ($O(N^2)$), insensible hasta un 29% de outliers producidos por estrellas saturadas o nebulosidad local.
* **Deconvolución Óptica Richardson-Lucy:**
  * Restauración bayesiana iterativa que des-convoluciona la función de dispersión de punto (PSF) estelar estimada, incorporando amortiguación en altas frecuencias para evitar la formación de anillos de artefacto (*ringing*).
* **Ondículas Multiescala À Trous (B3-Spline Wavelets):**
  * Descompone la imagen en escalas diádicas mediante el kernel cúbico $B_3 = \frac{1}{16}[1, 4, 6, 4, 1]$, permitiendo realzar o atenuar de forma selectiva estructuras de gas y polvo galáctico sin amplificar el grano de alta frecuencia.
* **Reducción de Ruido Neuronal NAFNet:**
  * Arquitectura sin funciones de activación no lineales (*Nonlinear Activation Free Network*) ejecutada sobre ONNX Runtime. Opera en un pipeline desacoplado que filtra el croma en espacio $YCrCb$ y preserva las altas frecuencias de luminancia ($>2.5\sigma$) para conservar la microtextura astrofísica.

---

### 11.3 Módulo 3: Eclipses (Filtros Coronales y HDR)

Durante un eclipse total de Sol, el brillo superficial de la corona decae más de seis órdenes de magnitud desde el limbo solar ($1.0 \, R_\odot$) hasta el límite del campo ($>5.0 \, R_\odot$). AstroLoom incorpora un conjunto especializado de filtros matemáticos diseñados específicamente para resolver esta enorme dinámica:

* **Centrado Subpíxel y Delimitación ROI:**
  * Localización ultrarrápida del centro del disco solar mediante momentos geométricos espaciales calculados en Rust (`center_solar_disc_rs`), delimitando una región de interés circular/elíptica que optimiza el cálculo polar.
* **Fusión HDR Coronal con Traspaso Suave (Anti-Anillos):**
  * Combina la serie de exposiciones (desde $1/4000\text{ s}$ hasta varias decenas de segundos). Para evitar saltos en la varianza del ruido en el límite de saturación de cada fotograma (que se traducen en falsos anillos concéntricos al aplicar filtros de microcontraste), la ponderación modula progresivamente la transición entre tomas adyacentes según el cociente de exposiciones $t_i / t_{i-1}$.
* **Filtros Coronales Implementados:**
  1. **Filtro Direccionable Steerable G2 (Freeman & Adelson 1991 / Weickert 1999):**
     * Evalúa el tensor de estructura local de la imagen mediante segundas derivadas gaussianas direccionables. En lugar de proyectar diferencias en ángulos fijos, orienta analíticamente la respuesta del filtro a lo largo de las líneas de inducción magnética del plasma coronal, reduciendo más de un 50% del grano aleatorio frente a filtros tangenciales convencionales.
  2. **Gradiente Rotacional de Larson–Sekanina (Larson & Sekanina 1984):**
     * Calcula la segunda derivada angular en coordenadas polares en torno al centro del Sol:
       $$\text{LS}(r, \theta) = 2\ell(r, \theta) - \ell(r, \theta + \Delta\theta) - \ell(r, \theta - \Delta\theta)$$
       con $\ell = \ln L$. El muestreo subpíxel rotado se realiza con convolución cúbica de Keys ($a = -0.5$). Incorpora un detector automático de protuberancias solares ($R/G > 1.12 \times \text{mediana}$ cromosférica) que las excluye del cálculo para impedir la generación de sombras fantasma a $\pm\Delta\theta$.
  3. **Filtro SWAP (Misión PROBA2 / ESA, Seaton et al. 2023):**
     * Normaliza la imagen dividiéndola por un fondo de mediana móvil polar a lo largo de un sector angular de $\pm 15^\circ$: $I / (F + t_0)^{c_0}$ (con $c_0 = 0.75$). Aplica compresión por raíz cuarta en el rango $[0.5, 2.0]$, generando una imagen de contraste equilibrado lista para visualización directa que desvela tanto la corona interna como las eyecciones lejanas.
  4. **WOW Edge-Aware Guiado (Auchère et al. 2023):**
     * Descomposición por blanqueamiento optimizado de ondículas (*Wavelet-Optimised Whitening*). Utiliza pesos de rango obtenidos a partir de una guía sin componente bilateral para evitar la inversión de signo fotométrico en filamentos tenues y suprimir halos espurios en el limbo lunar.
  5. **NAFE - Noise Adaptive Fuzzy Equalization (Druckmüller 2013):**
     * Ecualización difusa no lineal calculada mediante convoluciones FFT en un vecindario extendido de 129 px (suma de 12 funciones gaussianas). La comparación de intensidades está regulada por una compuerta de ruido gaussiana de $12\sigma$ calibrada sobre el ruido residual de la corona exterior ($>4 \, R_\odot$).
  6. **NRGF Continuo y Robusto sin Sesgo de Perfil (Morgan, Habbal & Woo 2006 / Hermite-PCHIP):**
     * Normalización radial del gradiente en anillos de 2 px centrados en su radio medio exacto mediante spline cúbico monótono de Hermite (`PCHIP`) con desesgo de curvatura interna para $\mu(r)$ y dispersión robusta ($1.4826 \cdot \text{MAD}$) sobre los residuos respecto al perfil continuo ajustada con PCHIP en $\log \sigma$. Implementa encadenamiento angular (`partial_annuli='chain'`) para mantener la coherencia fotométrica cuando el limbo de la Luna o el sensor cortan parcialmente los anillos.

#### Exportación por Lotes (CLI Headless) y *Overwrite if changed*
AstroLoom incluye un modo de línea de comandos sin interfaz gráfica (`core/headless_cli.py`, sin inicializar `PySide6`) útil para re-exportar proyectos `.devloom` o aplicar presets `.json` a lotes completos (timelapses, series multi-noche):
```bash
python run_app.py export sesiones/*.devloom -o exportaciones/ --format tiff16 --overwrite-if-changed
python run_app.py export tomas/*.tif --preset presets/mi_preset.json -o salida/ --format jpg --quality 92 --overwrite-if-changed
```
* **`--overwrite-if-changed`:** guarda firmas `blake2b` en `.astroloom_export_cache.json` para omitir por completo el render de archivos sin cambios y compara el hash antes de reemplazar el archivo destino, preservando fechas de modificación intactas.
* **En la UI:** en **9. Configuración / Ajustes** puedes activar la casilla **«Exportación: sobrescribir solo si cambia el archivo (Overwrite if changed)»** para aplicar esta misma comprobación atómica de hash en las exportaciones del Revelador.
  7. **MGN Multiescala Invariante (Morgan & Druckmüller 2014):**
     * Normalización gaussiana multiescala en 6 bandas de frecuencia espacial, con adaptación automática a la escala del rango dinámico del flujo de entrada flotante.

---

### 11.4 Agradecimientos y Reconocimientos

El desarrollo de los módulos científicos de AstroLoom ha sido posible gracias al trabajo pionero de investigadores, astrofotógrafos y desarrolladores de código abierto de la comunidad astronómica internacional:

* **Pere Guerra Serra:**
  * Reconocimiento y agradecimiento especial a **Pere Guerra Serra**, creador y autor de la librería **Agentic Eclipse Library (AEL)** y autor del estudio y paper *"A Faithful Corona"* sobre el eclipse total de Sol del 12 de agosto de 2026. Sus investigaciones sobre la física de la corona, sus formulaciones analíticas en coordenadas polares, las recetas operativas de calibración de capas y sus métodos de preservación de la señal fotométrica real frente a la invención de contraste han servido de pilar conceptual y matemático para los módulos de eclipses solares de AstroLoom.
* **Raúl Hussein (@rahusga):**
  * Por el desarrollo de los skills de integración, automatización y protocolos de verificación operativa del ecosistema AEL.
* **Miloslav Druckmüller (Brno University of Technology):**
  * Pionero mundial indiscutible en el procesado matemático de la corona solar y eclipses totales, por sus algoritmos fundamentales NAFE, MGN y ACHF.
* **Chris Gilly (NorthWest Research Associates / University of Colorado Boulder):**
  * Por sus investigaciones en normalización radial armónica e histogramas polares locales (filtro RHEF) y sus revisiones sobre las matemáticas de filtrado coronal.
* **Martin Broser:**
  * Por el diseño del algoritmo *StarPolygonMatcher* (coincidencia de constelaciones por polígonos estelares y trigonometría esférica en OpenCV), referencia clave para el desarrollo del módulo de mosaicos y panorámicas astronómicas nocturnas.
* **Nikita Misiura:**
  * Creador de la red neuronal **StarNet / StarNet++**, herramienta de referencia para la desestelarización de astrofotografías.
* **Misiones Espaciales Hipparcos, Tycho-2 y Gaia (Agencia Espacial Europea - ESA):**
  * Por el acceso público a los catálogos astrométricos y fotométricos **Hipparcos**, **Tycho-2** y **Gaia DR3**, que sirven de base tanto para la calibración fotométrica estelar (PCC) como para los índices binarios offline (*Lite*, *Standard* y *Deep*) del motor de *Plate Solving* de AstroLoom.
* **Unión Astronómica Internacional (IAU) y Catálogo HYG (David Nash):**
  * Por la estandarización de las 88 constelaciones oficiales, la nomenclatura estelar y las compilaciones de cielo profundo que permiten proyectar y etiquetar el cielo sobre imágenes y panorámicas resueltas.
* **Equipo de Investigación de Megvii:**
  * Por la arquitectura abierta de restauración de imagen **NAFNet** (*Simple Baselines for Image Restoration*).
* **Proyecto Lensfun ([lensfun.github.io](https://lensfun.github.io/)):**
  * A la comunidad y mantenedores de **Lensfun** por su base de datos abierta de perfiles ópticos XML (licencia CC-BY-SA / LGPL) y modelos matemáticos de distorsión y aberración cromática (`ptlens`, `poly3`), integrados como respaldo y descarga directa en AstroLoom.

---

### 11.5 Referencias Bibliográficas (Papers y Publicaciones)

1. **Morgan, H., Habbal, S. R., & Woo, R. (2006).** *The Expanding Search for the Solar Corona: Normalizing Radial Gradient Filter.* Solar Physics, 236(2), 263–283.
2. **Morgan, H., & Druckmüller, M. (2014).** *Multi-scale Gaussian Normalization for Solar Image Processing.* Solar Physics, 289(8), 2945–2955.
3. **Druckmüller, M. (2013).** *A Noise Adaptive Fuzzy Equalization Method for Processing Extreme Ultraviolet Solar Images.* The Astrophysical Journal Supplement Series (ApJS), 207(2), 25.
4. **Druckmüller, M., Rušin, V., & Minarovjech, M. (2006).** *Adaptive Contrast High-pass Filter.* Contributions of the Astronomical Observatory Skalnaté Pleso, 36, 131–148.
5. **Gilly, C., & Cranmer, S. R. (2025).** *Radial Harmonic and Histogram Equalization Filter for Solar Coronal Imaging.*
6. **Auchère, F., Soubrié, É., Pelouze, C., & Buchlin, É. (2023).** *Image enhancement with wavelet-optimized whitening (WOW).* Astronomy & Astrophysics (A&A), 670, A66.
7. **Larson, S. M., & Sekanina, Z. (1984).** *Coma morphology and dust-emission pattern of periodic Comet Halley. I - High-resolution images taken at Mount Wilson in 1910.* The Astronomical Journal (AJ), 89, 571–578.
8. **Seaton, D. B., Berghmans, D., West, M. S., et al. (2023).** *The SWAP EUV Imaging Telescope on PROBA2: Image Processing and Calibration Algorithms.* Solar Physics, 298, 92.
9. **Freeman, W. T., & Adelson, E. H. (1991).** *The Design and Use of Steerable Filters.* IEEE Transactions on Pattern Analysis and Machine Intelligence (PAMI), 13(9), 891–906.
10. **Weickert, J. (1999).** *Coherence-Enhancing Diffusion of Colour Images.* Image and Vision Computing, 17(3-4), 201–212.
11. **Chen, L., Chu, X., Zhang, X., & Sun, J. (2022).** *Simple Baselines for Image Restoration.* In European Conference on Computer Vision (ECCV), pp. 17–33. Springer.
12. **He, K., Sun, J., & Tang, X. (2013).** *Guided Image Filtering.* IEEE Transactions on Pattern Analysis and Machine Intelligence, 35(6), 1397–1409.
13. **Bookstein, F. L. (1989).** *Principal Warps: Thin-Plate Splines and the Decomposition of Deformations.* IEEE Transactions on Pattern Analysis and Machine Intelligence, 11(6), 567–585.
14. **Starck, J.-L., & Murtagh, F. (2002).** *Astronomical Image and Data Analysis.* Springer-Verlag.
15. **Gaia Collaboration (Brown, A. G. A., et al.) (2023).** *Gaia Data Release 3: Summary of the content and survey properties.* Astronomy & Astrophysics, 674, A1.

---

¡Disfruta capturando y revelando el cosmos con **AstroLoom**! 🌌🔭
