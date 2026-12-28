<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img alt="AstroLoom — Suite integral de posprocesado para astrofotografía" src="assets/banner-dark.svg" width="100%">
</picture>

<br>

**Suite integral de posprocesado para astrofotografía de paisaje, cielo profundo y eventos astronómicos**

[![Version](https://img.shields.io/badge/version-v0.24.0-blue.svg)](https://github.com/shilmar/AstroLoom/releases)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/rust-2021%20edition-orange.svg)](https://www.rust-lang.org/)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

🇪🇸 **Español** · [🇬🇧 English](README.en.md)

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

| | |
| :--- | :--- |
| **Apilador**<br>Apilado dual cielo/suelo, *Focus Stack* de primer plano (pirámide Laplaciana en Rust), 3.ª región para reflejos en agua, alineación subpíxel, TPS y Kappa-Sigma. | **Revelador**<br>Edición no destructiva de 32 bits: Estirado Hiperbólico (GHS), capas en orden inferior→superior (`v2`), supresión de contaminación lumínica (RBF 2D), Gaia PCC y Dual-Band OSC. |
| **Eclipses HDR**<br>Fusión HDR de bracketing solar y lunar anti-anillos, filtros coronales (Steerable G2, Larson-Sekanina, SWAP, WOW, NAFE, NRGF, MGN) y PSD/PSB de 16 bits. | **Eclipses Collage**<br>Composición cronológica automatizada de fases sobre paisajes con trayectorias geométricas (diagonal, arco, romboide) y fusión transparente. |
| **Startrails**<br>Circumpolares continuas, efecto cometa y modos creativos (*Fade*/*Flash*) en streaming *O*(1), supresión de satélites/aviones, relleno de pausas, color estelar y vídeo 4K. | **Lluvias de Meteoros**<br>Detección de bólidos, corrección `.lcp`/Lensfun, cribado interactivo con brillo individual por traza, `Instante Cielo` por `SO(3)`, anti-tráfico aéreo y reproyección al radiante. |
| **Panorámicas**<br>Cosido 2D multifila con asterismos en Rust, ajuste radial conjunto, nivelación `SO(3)`, fusión *Dual-Zone* y auto-recorte rectangular. | **Visor**<br>Visor rápido multi-formato y `.devloom`, inspector de metadatos (EXIF, FITS, XISF, TIFF), estirado STF en GPU, zoom continuo y comparador A/B. |

> [!TIP]
> Puedes alternar **`Auto-STF`** (solo pantalla, sin alterar deslizadores ni exportación) en el Revelador para inspeccionar tomas FITS/RAW lineales antes de estirarlas, e inspeccionar cabeceras en cualquier momento con **`Alt+I`** (`Info / FITS` en Apilador y tecla **`I`** en Blink).

---

## Galería de resultados

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/gallery/mojacar_50.webp" alt="Comparativa 50/50 en Mojácar: toma única vs apilado y revelado 32-bit en AstroLoom" width="100%">
      <br><sub><b>Antes / Después (50/50)</b> · Apilado dual y revelado 32-bit en Mojácar</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/gallery/eclipse_hdr.webp" alt="Eclipse solar total fusionado en HDR y filtros coronales en AstroLoom" width="100%">
      <br><sub><b>Eclipse HDR</b> · Fusión multibanda y detalle coronal</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/gallery/startrail_castillo.webp" alt="Startrails circumpolar sobre castillo medieval procesado en AstroLoom" width="100%">
      <br><sub><b>Startrails</b> · Circumpolar con supresión de satélites</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/gallery/via_lactea_shilmar.webp" alt="Vía Láctea revelada en coma flotante de 32 bits en AstroLoom" width="100%">
      <br><sub><b>Vía Láctea 32-bit</b> · Estirado GHS y capas separadas</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="assets/gallery/astroloom_panorama.webp" alt="Panorámica nocturna 2D de la Vía Láctea cosida en AstroLoom" width="100%">
      <br><sub><b>Panorámica 2D</b> · Cosido multifila, alineación por asterismos y fusión <i>Dual-Zone</i></sub>
    </td>
  </tr>
</table>

<p align="center">
  <sub>Fotografías de muestra © 2026 Oscar Muñoz — Todos los derechos reservados. Excluidas de la licencia MIT del código fuente (<a href="assets/gallery/NOTICE.md">NOTICE</a>).</sub>
</p>

---

## Rendimiento en cifras (v0.24.0)

| `~144 FPS` | `107–115 FPS` | `4,1×` más rápido | `50%` menos RAM/I/O |
| :---: | :---: | :---: | :---: |
| Fit GHS + WGPU + viewport GPU (`~6,95 ms`, readback `u8`) | *Scrub* capa TOP en Preview y Zoom `1:1` (`8,7–9,3 ms`) | `Texture Clarity` (`7,3 ms`) y `Refinar bordes` (`10,5 ms`) | Calibración CFA `uint16` + tiling L1 en Rust |

---

## Novedades de la versión v0.24.0

- **Motor GPU `WgpuSessionRs` avanzado y salto de fluidez (`~144 FPS`)**: PCC residente en GPU, especialización de shaders WGSL (`// #if`), división por bandas `row_offset` anti-TDR (`GpuPacer` + transferencias de 16 MB en doble búfer), readback `u8` en vista Fit, onda progresiva al entrar en Zoom `1:1` y recuperación automática ante `OutOfMemory` (`Reintentar GPU`).
- **Scopes en vivo, Focus Peaking, Óptica Física e Inpainting libre**: Modos `Waveform`, `RGB Parade` y `Vectorscopio` ponderables por `Máscara`, lecturas RGB/L ancladas (`Ctrl + Clic Derecho`), `Focus Peaking` (`Foco` / `Shift+F`), nueva sección **Óptica Física** (*Bloom / Halación / Difusión* con selector de ámbito) y **Pincel Trazas** + **Nuevo Donante** (`Alt+Clic`).
- **CLI Headless, *Overwrite if changed* y Linux AppImage**: Exportación por lotes desde terminal sin `PySide6` (`python run_app.py export ...`), caché `blake2b` + escritura atómica que preserva `mtime` si la salida no cambia (también activable en `9. Configuración`) y paquete portable **AppImage** para Linux.
- **Optimización integral de Apilador, Startrails y Meteoros (Olas 1–4)**: Kernels nativos Rust con tiling L1 y calibración CFA `uint16`, desbloqueo asíncrono de UI con cancelación cooperativa y `WorkGate`, brillo individual por meteoro (`0.25x`–`3.00x`) con fusión cancelable, y modos creativos *Fade In/Out* y *Flash In/Out* en Startrails.
- **Gradientes/LP renovados, Panorámicas fotométricas RGB y NRGF sin sesgo**: Revisión integral de ABE/DBE (*Thin-Plate Spline*), extracción polinómica y cúpula 2D; ajuste fotométrico conjunto RGB + viñeteado radial (`Auto (Medir)`) en Panorámicas; y filtro coronal NRGF continuo con spline `Hermite`/`PCHIP` libre de anillos.

<details>
<summary>Ver más mejoras y correcciones de v0.24.0</summary>

- **Ergonomía del Revelador**: Deslizadores con zona muerta de 4 px y ajuste fino `1/10` manteniendo `Shift`, consolidación de arrastres largos en un único paso de historial, *hover preview* de máscaras y presets, histograma de entrada pre-curva en `CurveWidget` y notificaciones *toast* por ranura.
- **Robustez IA y gestión de memoria extrema**: Validación de finitud `fp16` anti-`NaN` en NAFNet, relleno local de horizonte sin halos en StarNet++/NAFNet (con solape opcional de 128 px), deduplicación `blake2b` al guardar `.devloom`, *spill* LZ4 de snapshots antiguos en `undo_stack`, `MemoryCoordinator` por prioridades, reloj global de interacción e hilo `"dropper"`.
- **Auditoría del Apilador y arquitectura modular**: Corrección de hallazgos críticos, altos y medios en el Apilador, alineación de claves EXIF rápidas en Rust, log estructurado por etapa (`AstroLoom.Pipeline`), migración de `DeveloperTab` a composición pura y división de los monolitos de `core` en subpaquetes.

</details>

Para ver el historial completo de cambios, consulta [CHANGELOG.md](CHANGELOG.md).

---

## Instalación y puesta en marcha

### Opción 1: Descargar binarios (recomendado)

En la página de [Releases](https://github.com/shilmar/AstroLoom/releases) tienes paquetes listos para usar sin instalar Python ni Rust:

- **Windows (Instalador)**: `AstroLoom-Setup-x64.exe` (instalación por usuario, sin permisos de administrador; guarda `logs/` en la carpeta de la aplicación con respaldo en `%LOCALAPPDATA%\AstroLoom\logs` si es de solo lectura).
- **Windows (Portable)**: `AstroLoom-windows-x64-portable.zip` (descomprimir y ejecutar `AstroLoom.exe`; incluye `portable.flag` para conservar `config.json`, `logs/`, `models/`, `presets/` y sesiones dentro de su propia carpeta, admite apertura directa vía línea de comandos / *«Abrir con...»* y migración de ajustes/presets desde `9. Configuración`).
- **Linux (`x86_64`)**: `AstroLoom-linux-x86_64.AppImage` (ejecutable portable directo) o `AstroLoom-linux-x86_64.tar.gz` (extraer y ejecutar `./AstroLoom`).

> [!NOTE]
> El paquete **portable** incluye `portable.flag` y guarda configuración, logs, modelos, presets y sesiones dentro de su propia carpeta. La aceleración GPU (`wgpu` sobre Vulkan/DX12/Metal) viene integrada en `astroloom_rs` y **no requiere CUDA ni CuPy**.

<details>
<summary><b>Opción 2: Ejecutar desde el código fuente</b></summary>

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

4. **Iniciar la aplicación:**
   ```bash
   python run_app.py
   ```

</details>

---

## Flujo de trabajo recomendado

```mermaid
flowchart LR
    RAW["Captura RAW / FITS"]

    subgraph MOD["Módulos de entrada y fusión"]
        STK["Apilador Dual / Focus / Agua"]
        ECL["Eclipses HDR / Collage"]
        MET["Lluvias de Meteoros"]
        STR["Startrails"]
        PAN["Panorámicas 2D"]
    end

    DEV["Revelador 32-bit (GHS, capas v2, PCC)"]
    AI["IA ONNX (StarNet++, NAFNet, U2-Net)"]
    VIS["Visor / Blink (STF, A/B, Metadatos)"]
    EXP["Exportación (TIFF 16/32, PSD/PSB, Web)"]

    RAW --> STK & ECL & MET & STR & PAN
    STK & ECL & MET & STR & PAN --> DEV
    AI -.-> DEV
    DEV --> VIS & EXP

    classDef input fill:#1a1a1e,stroke:#3f3f46,color:#e4e4e7,stroke-width:1.5px
    classDef module fill:#222226,stroke:#2e2e35,color:#e4e4e7,stroke-width:1px
    classDef core fill:#1f6feb,stroke:#2f81f7,color:#ffffff,stroke-width:2px
    classDef ai fill:#6d28d9,stroke:#8b5cf6,color:#ffffff,stroke-width:1.5px
    classDef output fill:#1a1a1e,stroke:#2f81f7,color:#e4e4e7,stroke-width:1.5px

    class RAW input
    class STK,ECL,MET,STR,PAN module
    class DEV core
    class AI ai
    class VIS,EXP output
    style MOD fill:#121214,stroke:#2e2e35,color:#a1a1aa
```

Para una guía detallada de cada módulo, parámetros y atajos de teclado, consulta el [Manual de Usuario](MANUAL_DE_USUARIO.md).

---

## Estructura del proyecto

<details>
<summary>Ver árbol de carpetas</summary>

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

</details>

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

El código fuente de AstroLoom se distribuye bajo la licencia **MIT** (consulta [LICENSE](LICENSE)).

Las fotografías de muestra en `assets/gallery/` y la animación `assets/astroloom_demo.webp` son **© 2026 Oscar Muñoz (todos los derechos reservados)** y quedan expresamente **excluidas de la licencia MIT** (consulta [assets/gallery/NOTICE.md](assets/gallery/NOTICE.md)).
