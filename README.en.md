<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img alt="AstroLoom — All-in-one astrophotography post-processing suite" src="assets/banner-dark.svg" width="100%">
</picture>

<br>

**All-in-one post-processing suite for landscape astrophotography, deep sky, and astronomical events**

[![Version](https://img.shields.io/badge/version-v0.23.0-blue.svg)](https://github.com/shilmar/AstroLoom/releases)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/rust-2021%20edition-orange.svg)](https://www.rust-lang.org/)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[🇪🇸 Español](README.md) · 🇬🇧 **English**

[Download Releases](https://github.com/shilmar/AstroLoom/releases) · [User Manual (ES)](MANUAL_DE_USUARIO.md) · [Changelog (ES)](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

<br>

<img src="assets/astroloom_demo.webp" alt="AstroLoom: Dual Stacker, 32-bit Developer, HDR Eclipses, 2D Panoramas, and Startrails" width="840">

</div>

---

## What is AstroLoom

**AstroLoom** is a non-destructive astronomical post-processing suite designed for night photographers, landscape astrophotographers (*nightscapes*), eclipse chasers, and creators of star trails and wide-field panoramas.

Its hybrid architecture pairs a responsive **Python (`PySide6`)** interface with a native **Rust (`astroloom_rs`)** compute engine, delivering 32-bit floating-point processing, GPU-accelerated viewport rendering, and restrained RAM usage even on high-resolution mosaics and stacking sessions.

---

## Architecture and key capabilities

- **Native Rust engine (`astroloom_rs`)**: Multithreaded Rayon and SIMD kernels for Kappa-Sigma stacking, TPS elastic warping (`nalgebra`), 2D FFT deconvolution (`realfft`/`rustfft`), blend modes, FITS I/O, 16-bit layered PSD/PSB export, and streaming `.devloom` codec.
- **OpenGL GPU viewport (`GLSL 330`)**: Hardware-accelerated 16-bit STF LUT, clipping alerts, Before/After split comparator, and rotation, with automatic CPU fallback when OpenGL is unavailable.
- **Bilingual UI (ES/EN), portable and offline modes**: Hot-swappable Spanish/English interface, self-contained execution via `portable.flag` (relative paths for settings, logs, models, and presets), HTTP/HTTPS download proxy support, one-click offline setup, and a subtle update checker in the top bar.
- **Built-in optical correction**: Native `.lcp` profile and **Lensfun** database support with EXIF detection, Rust Lanczos-3 remapping, distortion, vignetting, and transverse chromatic aberration (TCA) correction across the suite.
- **Offline astrometry and calibration**: Local *Plate Solving* with Hipparcos, Tycho-2, and Gaia DR3 catalogs, photometric color calibration (PCC), and annotation layers covering all 88 IAU constellations, named stars, and Messier/NGC objects.
- **Accelerated AI inference**: Star removal with **StarNet++ v2**, denoising with **NAFNet**, and horizon segmentation with **U²-Net** via ONNX Runtime (DirectML on Windows; CPU/CUDA/ROCm on Linux), executed asynchronously without blocking the UI.

---

## Specialized modules

| | |
| :--- | :--- |
| **Stacker**<br>Dual sky/ground stacking, foreground *Focus Stack* (Rust Laplacian pyramid), optional 3rd region for water reflections, subpixel alignment, TPS, and Kappa-Sigma rejection. | **Developer**<br>Non-destructive 32-bit editing: Generalized Hyperbolic Stretch (GHS), bottom-up layers (`v2`), light-pollution removal (RBF 2D), Gaia PCC, and Dual-Band OSC palettes. |
| **HDR Eclipses**<br>Anti-ringing HDR fusion for solar and lunar bracketing, coronal filters (Steerable G2, Larson-Sekanina, SWAP, WOW, NAFE, NRGF, MGN), and 16-bit PSD/PSB export. | **Eclipse Collage**<br>Automated chronological phase composition over landscapes with geometric trajectories (diagonal, arc, diamond) and seamless blending. |
| **Startrails**<br>Continuous or comet-effect star trails in *O*(1) streaming, satellite/aircraft removal, gap filling, star color recovery, and 4K video export. | **Meteor Showers**<br>Bolide detection, `.lcp`/Lensfun correction, interactive culling, `Sky Instant` `SO(3)` slider, aircraft filtering, and radiant reprojection. |
| **Panoramas**<br>Multi-row 2D stitching with Rust asterism alignment, joint radial fitting, `SO(3)` leveling, *Dual-Zone* multiband blending, and rectangular auto-crop. | **Viewer**<br>Fast multi-format and `.devloom` viewer, metadata inspector (EXIF, FITS, XISF, TIFF), GPU STF stretch, smooth zoom, and A/B comparator. |

> [!TIP]
> Toggle **`Auto-STF`** (display-only, leaving sliders and exports untouched) in the Developer to inspect linear FITS/RAW frames before stretching, and open metadata headers anytime with **`Alt+I`** (`Info / FITS` in Stacker and **`I`** in Blink).

---

## Results gallery

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/gallery/mojacar_50.webp" alt="50/50 split comparison in Mojácar: single frame vs dual-stacked 32-bit develop in AstroLoom" width="100%">
      <br><sub><b>Before / After (50/50)</b> · Dual stacking &amp; 32-bit develop in Mojácar</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/gallery/eclipse_hdr.webp" alt="Total solar eclipse HDR fusion and coronal filtering in AstroLoom" width="100%">
      <br><sub><b>HDR Eclipse</b> · Multiband fusion &amp; coronal detail</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/gallery/startrail_castillo.webp" alt="Circumpolar star trails over a medieval castle processed in AstroLoom" width="100%">
      <br><sub><b>Startrails</b> · Circumpolar stack with satellite rejection</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/gallery/via_lactea_shilmar.webp" alt="Milky Way developed in 32-bit floating point in AstroLoom" width="100%">
      <br><sub><b>32-bit Milky Way</b> · GHS stretch &amp; separated layers</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="assets/gallery/astroloom_panorama.webp" alt="2D nightscape Milky Way panorama stitched in AstroLoom" width="100%">
      <br><sub><b>2D Panorama</b> · Multi-row stitching, asterism alignment &amp; <i>Dual-Zone</i> blending</sub>
    </td>
  </tr>
</table>

<p align="center">
  <sub>Sample photographs © 2026 Oscar Muñoz — All rights reserved. Excluded from the MIT source code license (<a href="assets/gallery/NOTICE.md">NOTICE</a>).</sub>
</p>

---

## Performance highlights (v0.23.0)

| `3.84×` faster | `6.24×` faster | `98.3 → 33.5 ms` | `~65 MB` smaller |
| :---: | :---: | :---: | :---: |
| Fused Rust CPU layer composer (`67.2 → 17.5 ms`) | GPU composition with VRAM cache (`10.8 ms`) | Interactive `1:1` Zoom scrubbing | `_internal` in Windows portable (`411.7 → 346.9 MB`) |

---

## What's new in v0.23.0

- **Floating FITS / EXIF / `.devloom` metadata inspector**: Non-modal read-only window (`Info` / `Alt+I` in Developer, `Info / FITS` in Stacker, and `I` in Blink) with a summary strip (`EXPTIME`, `GAIN`, `ISO`, `CCD-TEMP`, filter, `RA`/`DEC`), live search, TSV copy, and FITS `HIERARCH`/`CONTINUE` support.
- **Non-destructive Auto-STF, *Stamp Visible*, and new adaptive presets**: Display-only `Auto-STF` toggle (compatible with Fit, `1:1`, and Split View), `Stamp Visible` (`Ctrl+Alt+Shift+E`) to flatten the stack into a full-res raster layer, and 3 built-in v1.2 presets (*Núcleo Sagitario Dorado*, *Paisaje Nocturno Equilibrado* without StarNet++, and *Vía Láctea Invernal / Cygnus*).
- **Unified bottom-up layer order (`Developer v2`) and locked base**: New projects evaluate layers bottom-to-top (matching the UI list and PSD export) with a locked base layer; legacy `.devloom` projects keep their original order and offer reversible migration via `Ctrl+Z`.
- **Horizon auto-leveling and interactive Crop ruler**: New `Auto-level` button (RANSAC fit on sky mask or Hough line detection) and `Ruler` tool (`Ctrl + drag`) with automatic `H`/`V` axis detection for single or multi-stroke leveling.
- **Major multi-layer Developer speedup**: Fused Rust CPU composer (`compose_layers_fused_rs`, `3.84×` faster), single-submit GPU composition with VRAM caching (`6.24×`), separable SIMD Richardson-Lucy deconvolution, and filter/cache optimizations (`1:1` Zoom scrub from `98.3` to `33.5 ms`).

<details>
<summary>Show the other 10 v0.23.0 improvements</summary>

- **Smoother async Blink viewer**: Pre-decoded proxy frames with a 4096-entry LUT, non-blocking playback with expanded prefetch (`+8 / -2`), cached timeline background, `1 / 3 / 5 / 10 fps` selector (`1 fps` default), and Auto-Stretch off by default.
- **Visual History panel and multi-step jump**: Collapsible `History` section above the histogram with readable per-operation labels, consecutive adjustment coalescing, and direct backward/forward jumping (`Undo / Redo N steps to here`).
- **Ground Focus Stack in Stacker**: Foreground focus stacking in `Fixed Tripod` mode using frames checked (`Use`) in the **Ground** tab, with ECC *focus breathing* compensation on `1 - sky_mask` and Rust Laplacian pyramid blending.
- **Water reflection alignment (3rd region in Stacker)**: Optional registration and stacking of stars reflected in lakes or sea using a specular prior, Rust asterisms, local TPS warping, and an independent cyan/magenta mask.
- **`Sky Instant` slider in Meteor Showers**: Continuous time selection in `Fixed Tripod` mode via `SO(3)` interpolation, real-time *O*(1) proxy preview over the static ground, built-in `.lcp`/Lensfun correction, and native `1:1` fusion.
- **Adjustment layer clipping masks and horizon edge tools**: Independent secondary mask on Radial/Linear Gradient, Luminance, and HSV Color layers (dual `+ M` thumbnail), Sky/Ground limiter on all layers, `Edge Feather` slider, and `Inspect Edge 1:1` button.
- **Comparison export and exact binning in `WebExportDialog`**: Output as a **50/50 split image** or a **2-image carousel** (*Clean vs Annotated*, *Unstretched vs Developed*, or external frame), plus halo-free `50%` (`2×2`) and `25%` (`4×4`) integer binning.
- **HDR Eclipse improvements**: Photometric gain matching across exposures, automatic inner limit protecting limb and H-alpha prominences, unbiased 2nd-order MGN, temporal hot-pixel rejection, and steadier subpixel centering.
- **Streaming PSB v2 export and single-ZIP sessions**: Direct-to-disk PSD writing with automatic **PSB v2** promotion (>1.95 GB or 30,000 px) and projected layers in Panoramas; `.meteorloom` and `.stackloom` unified into a single ZIP container (backward compatible).
- **Live ES ↔ EN translation, lighter portable, and updates**: Restart-free language switching, self-contained portable ~65 MB lighter in `_internal`, shared fast EXIF reader, HTTP/HTTPS download proxy, one-click offline prep, and discreet update checker.

</details>

For the full history of changes, see [CHANGELOG.md](CHANGELOG.md) (Spanish).

---

## Installation and getting started

### Option 1: Download binaries (recommended)

Ready-to-run packages without installing Python or Rust are available on [Releases](https://github.com/shilmar/AstroLoom/releases):

- **Windows (Installer)**: `AstroLoom-Setup-x64.exe` (per-user install, no admin rights required; stores `logs/` inside the app folder with fallback to `%LOCALAPPDATA%\AstroLoom\logs` if read-only).
- **Windows (Portable)**: `AstroLoom-windows-x64-portable.zip` (unzip and run `AstroLoom.exe`; includes `portable.flag` to keep `config.json`, `logs/`, `models/`, `presets/`, and sessions self-contained, supports CLI / *Open with...* launching, and migration from `9. Settings`).
- **Linux (`x86_64`)**: `AstroLoom-linux-x86_64.tar.gz` (extract and run `./AstroLoom`).

> [!NOTE]
> The **portable** build ships with `portable.flag` and keeps settings, logs, models, presets, and sessions inside its own folder. GPU acceleration (`wgpu` over Vulkan/DX12/Metal) is built into `astroloom_rs` and **does not require CUDA or CuPy**.

<details>
<summary><b>Option 2: Run from source</b></summary>

For a quick start after cloning, use `astroloom.bat` on Windows or `./astroloom.sh` on Linux/macOS. For manual setup:

1. **Clone the repository:**
   ```bash
   git clone https://github.com/shilmar/AstroLoom.git
   cd AstroLoom
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt -c constraints.txt
   ```

3. **Build the native Rust engine (`astroloom_rs`, required):**
   ```bash
   pip install maturin
   cd astroloom_rs
   maturin develop --release
   cd ..
   ```

4. **Launch the application:**
   ```bash
   python run_app.py
   ```

</details>

---

## Recommended workflow

```mermaid
flowchart LR
    RAW["RAW / FITS Capture"]

    subgraph MOD["Input & Fusion Modules"]
        STK["Stacker (Dual / Focus / Water)"]
        ECL["HDR Eclipses / Collage"]
        MET["Meteor Showers"]
        STR["Startrails"]
        PAN["2D Panoramas"]
    end

    DEV["32-bit Developer (GHS, layers v2, PCC)"]
    AI["ONNX AI (StarNet++, NAFNet, U2-Net)"]
    VIS["Viewer / Blink (STF, A/B, Metadata)"]
    EXP["Export (TIFF 16/32, PSD/PSB, Web)"]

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

For a detailed guide to every module, parameter, and keyboard shortcut, see [MANUAL_DE_USUARIO.md](MANUAL_DE_USUARIO.md) (Spanish).

---

## Project structure

<details>
<summary>Show folder tree</summary>

```text
AstroLoom/
├── astroloom_rs/            # High-performance native Rust engine (PyO3 + Rayon + SIMD)
│   ├── src/                 # Stacking kernels, GPU (wgpu), spatial filters, eclipse, FITS, PSD...
│   └── Cargo.toml           # Rust crate manifest and dependencies
├── core/                    # Python astronomical logic (calibration, AI, masks/layers, eclipse, PCC...)
├── gui/                     # PySide6 (Qt) graphical interface
│   ├── canvas/              # Interactive GPU/CPU canvas, crop, brush, and overlay tools
│   ├── developer/           # Async pipeline, tile engine, canvas tools, and developer state
│   ├── eclipse/             # Eclipse panels, bracketing, and coronal processing
│   ├── stacker/             # Stacker panels, frame culling, masks, and execution
│   ├── widgets/             # Layer manager, curves, histogram, auxiliary viewers...
│   └── tab_*.py             # Tabs: Stacker, Developer, Eclipses, Startrails, Panoramas...
├── locales/                 # Translations (es.json, en.json)
├── packaging/               # Inno Setup installer and distribution assets
├── tests/                   # Automated test suite (pytest)
├── MANUAL_DE_USUARIO.md     # Full user manual (Spanish)
├── CHANGELOG.md             # Version history (Spanish)
└── run_app.py               # Application entry point
```

</details>

---

## Contributing and code of conduct

Contributions are welcome:

1. Read the [Contributing Guide](CONTRIBUTING.md).
2. Follow the [Code of Conduct](CODE_OF_CONDUCT.md).
3. Make sure the test suite passes before opening a PR:
   ```bash
   pytest
   ```

---

## Acknowledgements

AstroLoom builds on algorithms, catalogs, and models inspired by leading open-source and scientific astronomy projects:

- **[Agentic-Eclipse-Library](https://github.com/PeterWar/Agentic-Eclipse-Library)** (Pere Guerra / PeterWar): Coronal HDR fusion, normalization, and solar eclipse filtering algorithms.
- **[StarNet++](https://www.starnetastro.com/)** (Nikita Misiura): Neural network for star removal.
- **Miloslav Druckmüller**: Mathematical foundations for multiscale filtering (MGN) and adaptive fuzzy equalization (NAFE).
- **ESA — Hipparcos, Tycho-2, and Gaia DR3**: Astrometric and photometric catalogs for PCC and offline *Plate Solving*.
- **IAU and HYG Catalog**: Official data for the 88 constellations, named stars, and Messier/NGC objects.
- **[Lensfun](https://lensfun.github.io/)**: Open XML optical profile database and distortion/TCA models.

---

## License

AstroLoom's source code is distributed under the **MIT** License (see [LICENSE](LICENSE)).

Sample photographs in `assets/gallery/` and the demo animation `assets/astroloom_demo.webp` are **© 2026 Oscar Muñoz (all rights reserved)** and are explicitly **excluded from the MIT License** (see [assets/gallery/NOTICE.md](assets/gallery/NOTICE.md)).
