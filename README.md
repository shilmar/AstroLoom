<div align="center">

# AstroLoom

**Suite integral de posprocesado para astrofotografía de paisaje, cielo profundo y eventos astronómicos**

[![Version](https://img.shields.io/badge/version-v0.21.1-blue.svg)](https://github.com/shilmar/AstroLoom/releases)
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
- **Corrección óptica integrada**: Soporte nativo para perfiles `.lcp` y base de datos **Lensfun** con detección EXIF, remapeo Lanczos-3 en Rust, corrección de distorsión, viñeteo y aberración cromática transversal (TCA) en toda la suite.
- **Astrometría y calibración offline**: *Plate Solving* local mediante catálogos Hipparcos, Tycho-2 y Gaia DR3, calibración fotométrica de color (PCC) y generación de capas de anotaciones con las 88 constelaciones IAU, estrellas nombradas y objetos Messier/NGC.
- **Inferencia de IA acelerada**: Desacoplo de estrellas con **StarNet++ v2**, reducción de ruido con **NAFNet** y segmentación de horizonte con **U²-Net** sobre ONNX Runtime (DirectML en Windows; CPU/CUDA/ROCm en Linux), ejecutados de forma asíncrona sin bloquear la interfaz.

---

## Módulos especializados

| Módulo | Capacidades principales |
| :--- | :--- |
| **Apilador** | Apilado dual cielo/suelo con alineación estelar subpíxel, corrección elástica TPS para gran angular, máscara de horizonte por IA y rechazo Kappa-Sigma con relleno reflectivo. |
| **Revelador** | Edición no destructiva de 32 bits: Estirado Hiperbólico (GHS), capas y máscaras algorítmicas, supresión de contaminación lumínica (RBF 2D / elíptica), balance fotométrico Gaia (PCC), paletas Dual-Band OSC y presets adaptativos. |
| **Eclipses HDR** | Fusión HDR de series de bracketing solar y lunar con transición gradual anti-anillos, filtros coronales (Steerable G2, Larson-Sekanina, SWAP, WOW Bilateral, NAFE, NRGF, MGN) y exportación PSD multicapa de 16 bits. |
| **Eclipses Collage** | Composición cronológica automatizada de fases sobre paisajes con trayectorias geométricas (diagonal, arco, romboide), espaciado regular y fusión transparente. |
| **Startrails** | Circumpolares continuas o efecto cometa en streaming *O*(1), supresión de satélites y aviones, relleno de pausas (*gap filling*), recuperación cromática estelar y exportación de vídeo 4K. |
| **Lluvias de Meteoros** | Detección algorítmica de bólidos, cribado en galería interactiva, filtrado anti-tráfico aéreo y alineación astrométrica en 3 niveles con reproyección al radiante celeste. |
| **Panorámicas** | Cosido 2D multifila con alineación por asterismos en Rust, ajuste radial conjunto, nivelación en SO(3), fusión multibanda *Dual-Zone* y auto-recorte rectangular. |

---

## Novedades de la versión v0.21.1

- **Revelador 32-bit float completo y GPU `wgpu` paginado (65+ MP)**: Curvas RGB de 4096 muestras `f32` sin *banding*, pool `scratch::Buf` (`-65%` *page faults*), cálculo de estadísticas de Zoom 1:1 en segundo plano, cadena residente `WgpuSessionRs` con *Prefix Reuse* en VRAM (`2.0×` más rápida en *scrubbing*), exportación paginada `Rgba32Float` para sensores de 65+ MP (`~58 MP/s`), compositor de capas + *Blend If* en WGSL y teselas Zoom 1:1 en GPU (`~4×` más rápidas).
- **Claridad Guiada (Sin Halos), Textura Fina y *Blend If***: Descomposición multi-escala $\log_2(Y)$ en 4 bandas guiadas (`Claridad (Sin Halos)`) y 6 sigmas (`Textura Fina`) en CPU Rust y GPU WGSL, fusión condicional *Blend If* (`Gris / R / G / B`) en capas y ajustes condicionales de capa visibles también en la capa *Starless*.
- **Inpainting No-Local + Poisson 32-bit y Rank Filter Fenwick**: Nuevo motor en Rust (`nonlocal.rs` y `rank.rs`) para eliminar motas de polvo y trazas preservando el grano natural del cielo (`~93–101%` del grano real frente a Telea 8-bit) y filtro de orden estadístico $O(r\log B)$ en vecindarios `disc`/`square`/`diamond`.
- **Caché Zoom 1:1 estable con capas de pincel**: Corrección de la clave de subcompuesto para reutilizar la caché de teselas al reentrar en zonas 1:1 sin invalidaciones espurias.

Para ver el historial completo de cambios, consulta [CHANGELOG.md](CHANGELOG.md).

---

## Instalación y puesta en marcha

### Opción 1: Descargar binarios (recomendado)

En la página de [Releases](https://github.com/shilmar/AstroLoom/releases) tienes paquetes listos para usar sin instalar Python ni Rust:

- **Windows (Instalador)**: `AstroLoom-Setup-x64.exe` (instalación por usuario, sin permisos de administrador).
- **Windows (Portable)**: `AstroLoom-windows-x64-portable.zip` (descomprimir y ejecutar `AstroLoom.exe`).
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
   pip install -r requirements.txt
   ```

3. **Compilar el motor nativo en Rust (recomendado):**
   ```bash
   pip install maturin
   cd astroloom_rs
   maturin develop --release
   cd ..
   ```
   > Si no se compila `astroloom_rs`, AstroLoom activa automáticamente su respaldo en Python/NumPy para mantener la compatibilidad.

4. **Aceleración adicional con NVIDIA CUDA (opcional):**
   ```bash
   pip install cupy-cuda12x
   ```

5. **Iniciar la aplicación:**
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
│   ├── src/                 # Kernels de apilado, RBF, deconvolución, lentes, FITS, PSD...
│   └── Cargo.toml           # Manifiesto y dependencias del paquete Rust
├── core/                    # Lógica astronómica en Python (calibración, IA, máscaras, PCC...)
├── gui/                     # Interfaz gráfica en PySide6 (Qt)
│   ├── developer/           # Pipeline asíncrono, teselas y estado del revelador
│   ├── widgets/             # Lienzo GPU/CPU, gestor de capas, curvas, histograma...
│   └── tab_*.py             # Módulos: Apilador, Revelador, Eclipses, Startrails, Panos...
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
