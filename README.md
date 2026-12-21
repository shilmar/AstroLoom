<div align="center">

# AstroLoom

**Suite integral de posprocesado para astrofotografía de paisaje, cielo profundo y eventos astronómicos**

[![Version](https://img.shields.io/badge/version-v0.23.0-blue.svg)](https://github.com/shilmar/AstroLoom/releases)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/rust-2021%20edition-orange.svg)](https://www.rust-lang.org/)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Descargar Releases](https://github.com/shilmar/AstroLoom/releases) · [Manual de Usuario](MANUAL_DE_USUARIO.md) · [Registro de Cambios](CHANGELOG.md) · [Contribuir](CONTRIBUTING.md)

<br>

<img src="assets/astroloom_demo.webp" alt="AstroLoom: Apilador Dual, Revelador 32-bit, Eclipses HDR, Panorámicas 2D y Startrails" width="840">

</div>

---

## Qué es AstroLoom

**AstroLoom** es una suite de posprocesado astronómico no destructivo diseñada para fotógrafos nocturnos, astrofotógrafos de paisaje (*nightscapes*), cazadores de eclipses y autores de circumpolares y panorámicas de gran campo.

Su arquitectura híbrida combina una interfaz reactiva en **Python (`PySide6`)** con un motor de cómputo nativo en **Rust (`astroloom_rs`)**, ofreciendo procesado en coma flotante de 32 bits, aceleración GPU en el viewport y un consumo contenido de memoria RAM incluso en mosaicos y sesiones de alta resolución.

---

## Arquitectura y capacidades clave

- **Motor nativo en Rust (`astroloom_rs`)**: Kernels multihilo con Rayon y SIMD para apilado Kappa-Sigma, interpolación elástica TPS (`nalgebra`), deconvolución FFT 2D (`realfft`/`rustfft`), modos de fusión, lectura/escritura FITS, exportación PSD multicapa de 16 bits y codec `.devloom` en streaming.
- **Viewport GPU OpenGL (`GLSL 330`)**: Renderizado acelerado para LUT STF de 16 bits, alertas de recorte, comparador Antes/Después y rotación, con conmutación automática a CPU en entornos sin soporte OpenGL.
- **Interfaz bilingüe (ES/EN), modo portable y modo offline**: Cambio de idioma en caliente entre español e inglés, ejecución autocontenida mediante `portable.flag` (ajustes, logs, modelos y presets en rutas relativas), soporte de proxy HTTP/HTTPS para descargas, preparación offline en un clic y comprobador discreto de nuevas versiones en la barra superior.
- **Corrección óptica integrada**: Soporte nativo para perfiles `.lcp` y base de datos **Lensfun** con detección EXIF, remapeo Lanczos-3 en Rust, corrección de distorsión, viñeteo y aberración cromática transversal (TCA) en toda la suite.
- **Astrometría y calibración offline**: *Plate Solving* local mediante catálogos Hipparcos, Tycho-2 y Gaia DR3, calibración fotométrica de color (PCC) y generación de capas de anotaciones con las 88 constelaciones IAU, estrellas nombradas y objetos Messier/NGC.
- **Inferencia de IA acelerada**: Desacoplo de estrellas con **StarNet++ v2**, reducción de ruido con **NAFNet** y segmentación de horizonte con **U²-Net** sobre ONNX Runtime (DirectML en Windows; CPU/CUDA/ROCm en Linux), ejecutados de forma asíncrona sin bloquear la interfaz.

---

## Módulos especializados

| Módulo | Capacidades principales |
| :--- | :--- |
| **Apilador** | Apilado dual cielo/suelo, *Focus Stack* de primer plano (pirámide Laplaciana en Rust sobre `1 - sky_mask` con alineación ECC) y 3.ª región opcional para reflejos en agua con alineación estelar subpíxel, TPS y rechazo Kappa-Sigma. |
| **Revelador** | Edición no destructiva de 32 bits: Estirado Hiperbólico (GHS), capas y máscaras algorítmicas, supresión de contaminación lumínica (RBF 2D / elíptica), balance fotométrico Gaia (PCC), paletas Dual-Band OSC y presets adaptativos. |
| **Eclipses HDR** | Fusión HDR de series de bracketing solar y lunar con transición gradual anti-anillos, filtros coronales (Steerable G2, Larson-Sekanina, SWAP, WOW Bilateral, NAFE, NRGF, MGN) y exportación PSD multicapa de 16 bits. |
| **Eclipses Collage** | Composición cronológica automatizada de fases sobre paisajes con trayectorias geométricas (diagonal, arco, romboide), espaciado regular y fusión transparente. |
| **Startrails** | Circumpolares continuas o efecto cometa en streaming *O*(1), supresión de satélites y aviones, relleno de pausas (*gap filling*), recuperación cromática estelar y exportación de vídeo 4K. |
| **Lluvias de Meteoros** | Detección algorítmica de bólidos, corrección óptica `.lcp`/Lensfun, cribado en galería interactiva, filtrado anti-tráfico aéreo y alineación astrométrica en 3 niveles con reproyección al radiante celeste. |
| **Panorámicas** | Cosido 2D multifila con alineación por asterismos en Rust, ajuste radial conjunto, nivelación en SO(3), fusión multibanda *Dual-Zone* y auto-recorte rectangular. |
| **Visor** | Visor rápido multi-formato y `.devloom` (acabado final), tabla filtrable de metadatos (EXIF, FITS, XISF, TIFF), estirado STF en GPU, zoom continuo y comparador A/B sincronizado. |

---

## Novedades de la versión v0.23.0

- **Auto-nivelación de horizonte y regla interactiva en el Recorte**: Nuevo botón `Auto-nivelar` (ajuste RANSAC sobre máscara de cielo o detección Hough de líneas) y herramienta `Regla` (`Ctrl + arrastrar`) con detección automática de eje `H`/`V` para nivelar en uno o varios trazos.
- **Salto de rendimiento en el Revelador Multicapa**: Compositor CPU fusionado en Rust (`compose_layers_fused_rs`, `3,84×` más rápido), composición GPU en un único envío con caché VRAM (`6,24×`), deconvolución Richardson-Lucy separable SIMD y optimización de filtros/cachés (scrub en Zoom `1:1` de `98,3` a `33,5 ms`).
- **Panel de Historial Visual y salto multi-paso**: Sección colapsable `Historial` encima del histograma con etiquetas legibles por operación, fusión de ajustes consecutivos y salto directo atrás o adelante (`Deshacer / Rehacer N pasos hasta aquí`).
- **Focus Stack de Suelo en el Apilador**: Apilado de enfoque para primer plano en `Trípode Fijo` usando las tomas marcadas (`Usar`) de la pestaña **Suelo**, con compensación de *focus breathing* mediante ECC en `1 - sky_mask` y fusión piramidal Laplaciana en Rust.
- **Alineación de reflejos en agua (3.ª región en el Apilador)**: Registro y apilado opcional de estrellas reflejadas en lagos o mar mediante prior especular, asterismos en Rust, deformación TPS local y máscara independiente cian/magenta.
- **Deslizador `Instante Cielo` en Lluvias de Meteoros**: Selección continua del momento de la noche en `Trípode Fijo` por interpolación `SO(3)`, con previsualización proxy *O*(1) en tiempo real sobre paisaje estático, corrección óptica `.lcp`/Lensfun integrada y fusión nativa `1:1`.
- **Máscaras de recorte en capas de ajuste y borde de horizonte**: Máscara secundaria independiente en capas de Gradiente Radial/Lineal, Luminancia y Color HSV (doble miniatura `+ M`), limitador Cielo/Suelo extendido a todas las capas, deslizador `Suavizado Frontera` y botón `Inspeccionar Borde 1:1`.
- **Exportación comparativa y binning exacto en `WebExportDialog`**: Salida en **imagen partida 50/50** o **carrusel de 2 imágenes** (*Foto limpia vs Anotaciones*, *Sin revelar vs Revelado* o toma externa), además de reducción `50%` (`2×2`) y `25%` (`4×4`) sin interpolación ni halos en estrellas.
- **Mejoras Eclipse HDR**: Igualación fotométrica entre exposiciones, límite interno automático para proteger limbo y protuberancias H-alfa, MGN de orden 2 sin halos, rechazo temporal de píxeles calientes y centrado subpíxel más estable.
- **Exportación PSB v2 en streaming y sesiones ZIP autocontenidas**: Escritura PSD directa a disco con promoción automática a **PSB v2** (>1,95 GB o 30 000 px) y capas proyectadas en Panorámicas; formatos `.meteorloom` y `.stackloom` unificados en un único ZIP (con retrocompatibilidad).
- **Traducción ES ↔ EN en caliente, portable más ligero y actualizaciones**: Cambio de idioma sin reiniciar, modo portable autocontenido ~65 MB más ligero en `_internal`, lector EXIF rápido compartido, proxy HTTP/HTTPS para descargas, preparación offline en un clic y comprobador discreto de nuevas versiones.

Para ver el historial completo de cambios, consulta [CHANGELOG.md](CHANGELOG.md).

---

## Instalación y puesta en marcha

### Opción 1: Descargar binarios (recomendado)

En la página de [Releases](https://github.com/shilmar/AstroLoom/releases) tienes paquetes listos para usar sin instalar Python ni Rust:

- **Windows (Instalador)**: `AstroLoom-Setup-x64.exe` (instalación por usuario, sin permisos de administrador; guarda `logs/` en la carpeta de la aplicación con respaldo en `%LOCALAPPDATA%\AstroLoom\logs` si es de solo lectura).
- **Windows (Portable)**: `AstroLoom-windows-x64-portable.zip` (descomprimir y ejecutar `AstroLoom.exe`; incluye `portable.flag` para conservar `config.json`, `logs/`, `models/`, `presets/` y sesiones dentro de su propia carpeta, admite apertura directa vía línea de comandos / *«Abrir con...»* y migración de ajustes/presets desde `9. Configuración`).
- **Linux (`x86_64`)**: `AstroLoom-linux-x86_64.tar.gz` (extraer y ejecutar `./AstroLoom`).

### Opción 2: Ejecutar desde el código fuente

Para arranque rápido tras clonar el repositorio, usa `astroloom.bat` en Windows o `./astroloom.sh` en Linux/macOS. Si prefieres configurar el entorno paso a paso:

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/shilmar/AstroLoom.git
   cd AstroLoom
   ```

2. **Instalar dependencias de Python:**
   ```bash
   pip install -r requirements.txt -c constraints.txt
   ```

3. **Compilar el motor nativo en Rust (`astroloom_rs`, obligatorio):**
   ```bash
   pip install maturin
   cd astroloom_rs
   maturin develop --release
   cd ..
   ```
   > La aceleración GPU (`wgpu` sobre Vulkan/DX12/Metal) viene integrada en `astroloom_rs` y no requiere instalar CUDA ni CuPy.

4. **Iniciar la aplicación:**
   ```bash
   python run_app.py
   ```

---

## Flujo de trabajo recomendado

```mermaid
flowchart LR
    A["1. Captura RAW"] --> B["2. Apilador (Cielo/Suelo)"]
    B --> C["3. Revelador (GHS + StarNet AI)"]
    C --> D["4. Capas y Curvas Tonales"]
    D --> E["5. Exportar (TIFF 16/32-bit o PSD)"]
```

Para una guía detallada de cada módulo, parámetros y atajos de teclado, consulta el [Manual de Usuario](MANUAL_DE_USUARIO.md).

---

## Estructura del proyecto

```text
AstroLoom/
├── astroloom_rs/            # Motor nativo de alto rendimiento en Rust (PyO3 + Rayon + SIMD)
│   ├── src/                 # Kernels de apilado, GPU (wgpu), filtros espaciales, eclipse, FITS, PSD...
│   └── Cargo.toml           # Manifiesto y dependencias del paquete Rust
├── core/                    # Lógica astronómica en Python (calibración, IA, máscaras/capas, eclipse, PCC...)
├── gui/                     # Interfaz gráfica en PySide6 (Qt)
│   ├── canvas/              # Lienzo interactivo GPU/CPU, herramientas de recorte, pincel y overlays
│   ├── developer/           # Pipeline asíncrono, teselas, herramientas de lienzo y estado del revelador
│   ├── eclipse/             # Paneles, bracketing y procesado coronal de Eclipses
│   ├── stacker/             # Paneles, cribado de series, máscaras y ejecución del Apilador
│   ├── widgets/             # Gestor de capas, curvas, histograma, visores auxiliares...
│   └── tab_*.py             # Pestañas: Apilador, Revelador, Eclipses, Startrails, Panorámicas...
├── locales/                 # Traducciones (es.json, en.json)
├── packaging/               # Instalador Inno Setup y recursos de distribución
├── tests/                   # Suite de pruebas automatizadas (pytest)
├── MANUAL_DE_USUARIO.md     # Guía completa para usuarios
├── CHANGELOG.md             # Historial de versiones
└── run_app.py               # Punto de entrada de la aplicación
```

---

## Contribución y código de conducta

Las contribuciones son bienvenidas:

1. Revisa la [Guía de Contribución](CONTRIBUTING.md).
2. Respeta el [Código de Conducta](CODE_OF_CONDUCT.md).
3. Asegúrate de que la suite de pruebas pasa antes de abrir un PR:
   ```bash
   pytest
   ```

---

## Reconocimientos

AstroLoom integra algoritmos, catálogos y modelos inspirados en proyectos referentes de la comunidad astrofotográfica y científica:

- **[Agentic-Eclipse-Library](https://github.com/PeterWar/Agentic-Eclipse-Library)** (Pere Guerra / PeterWar): Algoritmos de fusión coronal HDR, normalización y filtrado de eclipses solares.
- **[StarNet++](https://www.starnetastro.com/)** (Nikita Misiura): Red neuronal para separación de estrellas.
- **Miloslav Druckmüller**: Fundamentos matemáticos de filtrado multiescala (MGN) y ecualización adaptativa difusa (NAFE).
- **ESA — Hipparcos, Tycho-2 y Gaia DR3**: Catálogos astrométricos y fotométricos para PCC y *Plate Solving* offline.
- **IAU y Catálogo HYG**: Datos oficiales de las 88 constelaciones, estrellas nombradas y objetos Messier/NGC.
- **[Lensfun](https://lensfun.github.io/)**: Base de datos abierta de perfiles ópticos XML y modelos de distorsión/TCA.

---

## Licencia

Distribuido bajo la licencia **MIT**. Consulta [LICENSE](LICENSE) para más detalles.
