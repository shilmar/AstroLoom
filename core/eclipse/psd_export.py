"""Exportación multicapa coronal a PSD de 16 bits."""
import os
from typing import Any, Dict, Optional, Tuple

import astroloom_rs
import cv2
import numpy as np

HAS_RUST = True
from core.eclipse.coronal_filters import (
    apply_fnrgf,
    apply_larson_sekanina,
    apply_mgn,
    apply_nafe,
    apply_nrgf,
    apply_steerable_g2,
    apply_swap_filter,
    apply_wow_edge_aware,
)
from core.eclipse.dark_structures import apply_dark_structure_enhancement


def export_coronal_layers_psd(
    filepath: str,
    base_image: np.ndarray,
    center_x: float,
    center_y: float,
    radius_min: float,
    layers_data: Optional[Dict[str, np.ndarray]] = None,
    depth: int = 16,
    log_fn: Optional[Any] = None
) -> Tuple[bool, str, int]:
    """
    Exporta una composición coronal completa en archivo PSD nativo multicapa (16-bit)
    con capas y modos de fusión estandarizados de la literatura astronómica:
    - 00 - Revelado Final (Referencia AstroLoom) [Normal, oculta por defecto]
    - 01 - NRGF [Overlay, 55%]
    - 02 - WOW Bilateral Guiado [Overlay, 50%]
    - 03 - MGN Multiescala (Morgan & Druckmüller) [Overlay, 50%]
    - 09 - NAFE Difuso [Overlay, 79%, oculta]
    - 11 - Steerable G2 [Overlay, 50%]
    - 15 - Larson-Sekanina [Overlay, 20%, oculta]
    - 16 - Filtro SWAP PROBA2 [Normal, 100%, oculta]
    - Fondo HDR Base [Normal, 100%, visible]
    """
    def _log(msg: str):
        if log_fn:
            log_fn(msg)

    if base_image is None or base_image.size == 0:
        return False, "La imagen base está vacía.", 0

    base_rgb = np.clip(base_image, 0.0, 1.0).astype(np.float32)
    if base_rgb.ndim == 2:
        base_rgb = np.repeat(base_rgb[..., None], 3, axis=2)

    h, w = base_rgb.shape[:2]
    _log(f"[PSD CORONAL] Generando capas estandarizadas ({w}x{h} px, {depth}-bit)...")

    data = layers_data.copy() if layers_data is not None else {}

    # 1. Obtener o calcular capas estándar
    if "nrgf" not in data:
        _log("[PSD CORONAL] Procesando capa 01 - NRGF...")
        data["nrgf"] = apply_nrgf(base_rgb, center_x, center_y, radius_min=radius_min, blend_ratio=0.55)

    if "fnrgf" not in data:
        _log("[PSD CORONAL] Procesando capa 01b - FNRGF Azimutal de Fourier...")
        data["fnrgf"] = apply_fnrgf(base_rgb, center_x, center_y, radius_min=radius_min, blend_ratio=0.55)

    if "wow" not in data:
        _log("[PSD CORONAL] Procesando capa 02 - WOW Bilateral Guiado...")
        data["wow"] = apply_wow_edge_aware(base_rgb, center_x, center_y, radius_min=radius_min, blend_ratio=0.50)

    if "mgn" not in data:
        _log("[PSD CORONAL] Procesando capa 03 - MGN Multiescala...")
        lunar_mask = (center_x, center_y, radius_min) if radius_min > 5 else None
        data["mgn"] = apply_mgn(
            base_rgb,
            sigmas=(1.5, 3.0, 6.0, 12.0, 24.0, 48.0),
            k=0.70,
            gamma=2.8,
            blend_ratio=0.50,
            chroma_denoise_sigma=16.0,
            lunar_mask_params=lunar_mask
        )

    if "nafe" not in data:
        _log("[PSD CORONAL] Procesando capa 09 - NAFE Difuso...")
        data["nafe"] = apply_nafe(base_rgb, center_x, center_y, radius_min=radius_min, blend_ratio=0.79)

    if "steerable_g2" not in data:
        _log("[PSD CORONAL] Procesando capa 11 - Steerable G2...")
        data["steerable_g2"] = apply_steerable_g2(base_rgb, center_x, center_y, radius_min=radius_min, blend_ratio=0.50)

    if "larson_sekanina" not in data:
        _log("[PSD CORONAL] Procesando capa 15 - Larson-Sekanina...")
        data["larson_sekanina"] = apply_larson_sekanina(base_rgb, center_x, center_y, radius_min=radius_min, blend_ratio=0.20)

    if "swap" not in data:
        _log("[PSD CORONAL] Procesando capa 16 - Filtro SWAP PROBA2...")
        data["swap"] = apply_swap_filter(base_rgb, center_x, center_y, radius_min=radius_min, blend_ratio=1.0)

    if "dark_structure" in data and data["dark_structure"] is None:
        _log("[PSD CORONAL] Procesando capa 08b - Estructuras Oscuras (Cavidades)...")
        data["dark_structure"] = apply_dark_structure_enhancement(
            base_rgb, center_x=center_x, center_y=center_y, radius_mask=radius_min, amount=0.40
        )

    def _prep_rgb(arr: np.ndarray) -> np.ndarray:
        clipped = np.clip(arr, 0.0, 1.0).astype(np.float32)
        if clipped.ndim == 2:
            clipped = np.repeat(clipped[..., None], 3, axis=2)
        if clipped.shape[:2] != (h, w):
            clipped = cv2.resize(clipped, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(clipped, dtype=np.float32)

    # Construcción de la pila de capas PSD (de abajo a arriba)
    layer_records = []

    # Fondo HDR Base
    layer_records.append({
        "name": "Fondo HDR Base",
        "top": 0, "left": 0, "bottom": h, "right": w,
        "blend_mode": "norm",
        "opacity": 255,
        "visible": True,
        "rgb": _prep_rgb(base_rgb)
    })

    # 16. Filtro SWAP
    layer_records.append({
        "name": "16 - Filtro SWAP PROBA2",
        "top": 0, "left": 0, "bottom": h, "right": w,
        "blend_mode": "norm",
        "opacity": 255,
        "visible": False,
        "rgb": _prep_rgb(data["swap"])
    })

    # 15. Larson-Sekanina
    layer_records.append({
        "name": "15 - Larson-Sekanina",
        "top": 0, "left": 0, "bottom": h, "right": w,
        "blend_mode": "over",
        "opacity": 51,  # ~20%
        "visible": False,
        "rgb": _prep_rgb(data["larson_sekanina"])
    })

    # 11. Steerable G2
    layer_records.append({
        "name": "11 - Steerable G2 (Freeman & Adelson)",
        "top": 0, "left": 0, "bottom": h, "right": w,
        "blend_mode": "over",
        "opacity": 128,  # 50%
        "visible": True,
        "rgb": _prep_rgb(data["steerable_g2"])
    })

    # 09. NAFE Difuso
    layer_records.append({
        "name": "09 - NAFE Difuso (Druckmüller 2013)",
        "top": 0, "left": 0, "bottom": h, "right": w,
        "blend_mode": "over",
        "opacity": 201,  # ~79%
        "visible": False,
        "rgb": _prep_rgb(data["nafe"])
    })

    # 08b. Estructuras Oscuras (Cavidades)
    if "dark_structure" in data and data["dark_structure"] is not None:
        layer_records.append({
            "name": "08b - Estructuras Oscuras (Cavidades)",
            "top": 0, "left": 0, "bottom": h, "right": w,
            "blend_mode": "mul ",
            "opacity": 102,  # 40%
            "visible": False,
            "rgb": _prep_rgb(data["dark_structure"])
        })

    # 03. MGN Multiescala
    layer_records.append({
        "name": "03 - MGN Multiescala (Morgan & Druckmüller)",
        "top": 0, "left": 0, "bottom": h, "right": w,
        "blend_mode": "over",
        "opacity": 128,  # 50%
        "visible": True,
        "rgb": _prep_rgb(data["mgn"])
    })

    # 02. WOW Bilateral Guiado
    layer_records.append({
        "name": "02 - WOW Bilateral Guiado",
        "top": 0, "left": 0, "bottom": h, "right": w,
        "blend_mode": "over",
        "opacity": 128,  # 50%
        "visible": True,
        "rgb": _prep_rgb(data["wow"])
    })

    # 01. NRGF
    layer_records.append({
        "name": "01 - NRGF",
        "top": 0, "left": 0, "bottom": h, "right": w,
        "blend_mode": "over",
        "opacity": 140,  # ~55%
        "visible": True,
        "rgb": _prep_rgb(data["nrgf"])
    })

    # 01b. FNRGF
    layer_records.append({
        "name": "01b - FNRGF Azimutal de Fourier",
        "top": 0, "left": 0, "bottom": h, "right": w,
        "blend_mode": "over",
        "opacity": 140,  # ~55%
        "visible": False,
        "rgb": _prep_rgb(data["fnrgf"])
    })

    # 00. Capa Cúspide de Referencia (Revelado Final)
    comp_img = data.get("composite", data["steerable_g2"])
    layer_records.append({
        "name": "00 - Revelado Final (Referencia AstroLoom)",
        "top": 0, "left": 0, "bottom": h, "right": w,
        "blend_mode": "norm",
        "opacity": 255,
        "visible": False,
        "rgb": _prep_rgb(comp_img)
    })

    _log(f"[PSD CORONAL] Guardando {len(layer_records)} capas en disco...")
    from core.psd_export import write_psd_layers
    comp_contiguous = _prep_rgb(comp_img)
    saved_path = write_psd_layers(
        filepath,
        w,
        h,
        depth,
        comp_contiguous,
        layer_records,
        icc_profile_bytes=None,
    )

    file_size_mb = os.path.getsize(saved_path) / (1024.0 * 1024.0)
    fmt_tag = "PSB" if saved_path.lower().endswith(".psb") else "PSD"
    extra = f" -> {os.path.basename(saved_path)}" if saved_path != filepath else ""
    desc = f"{fmt_tag} Multicapa ({len(layer_records)} capas coronales, {depth}-bit, {file_size_mb:.1f} MB{extra})"
    _log(f"[{fmt_tag} CORONAL FINALIZADO] {os.path.basename(saved_path)} ({desc})")

    return True, desc, len(layer_records)
