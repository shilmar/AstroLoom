<div align="center">

# AstroLoom

**Suite integral de posprocesado para astrofotografía de paisaje, cielo profundo y eventos astronómicos**

[![Version](https://img.shields.io/badge/version-v0.22.1-blue.svg)](https://github.com/shilmar/AstroLoom/releases)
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

## Novedades de la versión v0.22.1

- **Panel de Historial Visual y salto multi-paso en el Revelador**: Sección colapsable `Historial` encima del histograma en vivo con descripción legible de cada operación, fusión de ajustes consecutivos del mismo parámetro y salto directo de varios pasos atrás o adelante (`Deshacer / Rehacer N pasos hasta aquí`).
- **Alineación de reflejos en agua (3.ª región en el Apilador)**: Soporte opcional en `Trípode Fijo` para registrar y apilar reflejos estelares en lagos/mar mediante prior especular, asterismos en Rust y deformación TPS local, con máscara independiente cian/magenta integrada en `.stackloom`.
- **Focus Stack de Suelo en el Apilador**: Apilado de enfoque para primer plano en `Trípode Fijo` usando las tomas seleccionadas (`Usar`) de la pestaña **Suelo**, con compensación de *focus breathing* por ECC en `1 - sky_mask` y fusión piramidal Laplaciana acelerada en Rust (`MultiBandBlenderRs`).
- **Exportación comparativa en `WebExportDialog`**: Exportación directa en **imagen partida 50/50** (vertical/horizontal) o **carrusel de 2 imágenes** para comparar *Foto limpia vs Anotaciones (Plate Solver)*, *Sin revelar vs Revelado* o una toma única externa.
- **Deslizador `Instante Cielo` en Lluvias de Meteoros**: Selección continua del momento de la noche en `Trípode Fijo` mediante interpolación `SO(3)`, preview proxy *O*(1) en tiempo real con capa ampliada de meteoros y paisaje estático, fusión nativa 1:1 sobre el fotograma ancla más cercano y persistencia en `.meteorloom`.
- **Star Tracker y máscara dinámica en Lluvias de Meteoros**: Selector de montura (`Trípode Fijo` / `Star Tracker`) que omite la compensación de rotación terrestre cuando la cámara realiza seguimiento, junto con cálculo dinámico de máscara IA de horizonte (`Fija`, `Cada 4 frames` o `Cada frame`) y caché automática entre escaneos.
- **Sesiones `.meteorloom` y `.stackloom` autocontenidas**: Guarda y restaura en un único archivo contenedor ZIP (sin máscaras ni `_masks.zip` sueltos) la serie de tomas, referencia, parámetros, detecciones, homografías y máscaras integradas, manteniendo compatibilidad de lectura con sesiones previas.

## Novedades de la versión v0.22.0

- **Nuevo módulo Visor (`8. Visor`)**: Visor rápido multi-formato (JPG, PNG, TIFF, RAW, FITS, XISF) y de proyectos `.devloom` mostrando directamente el acabado final sin interfaz de capas, con paso automático a resolución nativa al hacer zoom `1:1`.
- **Comparador A/B sincronizado**: Compara dos archivos lado a lado con cortina vertical/horizontal, zoom y paneo sincronizados, intercambio rápido `A ↔ B` (`Espacio`) y salida en un clic (`Solo 1 imagen`).
- **Metadatos completos y STF en GPU**: Tabla filtrable de cabeceras FITS, EXIF, tags TIFF, XISF y resumen `.devloom`, junto a estirado en pantalla STF de 16 bits en tiempo real y modo **Max. Visor (`F11`)**.
- **Zoom continuo en `MaskCanvas`**: `Ctrl + Rueda` permite hacer zoom fluido respetando los atajos de rueda de pinceles, lupa y Blink.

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
