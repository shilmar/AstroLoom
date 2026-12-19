# core/psd_export.py
"""
core/psd_export.py - Exportador de archivos PSD nativos multicapa de 16 y 8 bits.
Permite exportar composiciones astrofotográficas con separación nativa no destructiva de:
- 00 - Revelado Final AstroLoom (Compuesto de Referencia, oculto por defecto para inspección interactiva)
- 04 - Suelo / Paisaje (con Máscara de Capa nativa vinculada, blanco=suelo, negro=cielo)
- 03 - Estrellas desacopladas (con modo Linear Dodge / Add para recomposición matemática perfecta)
- 02 - Fondo Starless / Nebuloso (estirado y contrastado con máscara de cielo nativa)
- 01 - Imagen Base Revelada (fondo de seguridad con revelado completo)
- Capas de ajuste locales con sus respectivas máscaras de pincel como Máscaras de Capa vinculadas

Acelerado por Rust (astroloom_rs) con procesamiento SIMD multihilo Rayon.
Motor nativo sin dependencias externas de exportación PSD.
"""
import os
from typing import Optional, List, Any, Callable, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import numpy as np

try:
    import astroloom_rs
    HAS_PSD_ENGINE = hasattr(astroloom_rs, "write_psd_file")
except Exception:
    HAS_PSD_ENGINE = False

# Alias de compatibilidad interna para módulos que consultaban este indicador
HAS_PYTOSHOP = HAS_PSD_ENGINE

_PSD_BLEND_MODE_MAP = {
    "norm": "norm", "normal": "norm",
    "mul ": "mul ", "mul": "mul ", "multiply": "mul ",
    "scrn": "scrn", "screen": "scrn",
    "over": "over", "overlay": "over",
    "sLit": "sLit", "slit": "sLit", "sftl": "sLit", "sftL": "sLit", "soft_light": "sLit", "softlight": "sLit",
    "hLit": "hLit", "hlit": "hLit", "hard_light": "hLit", "hardlight": "hLit",
    "lite": "lite", "lighten": "lite",
    "dark": "dark", "darken": "dark",
    "lddg": "lddg", "add": "lddg", "linear_dodge": "lddg",
    "div ": "div ", "div": "div ", "color_dodge": "div ",
    "idiv": "idiv", "color_burn": "idiv",
    "diff": "diff", "difference": "diff",
    "lum ": "lum ", "lum": "lum ", "luminosity": "lum ",
    "colr": "colr", "color": "colr",
}


def normalize_psd_blend_mode(mode: Optional[str]) -> str:
    """Normaliza un modo de fusión al código 4CC estándar de Adobe PSD (siempre 4 bytes)."""
    if not mode:
        return "norm"
    if mode in _PSD_BLEND_MODE_MAP:
        return _PSD_BLEND_MODE_MAP[mode]
    low = mode.strip().lower()
    if low in _PSD_BLEND_MODE_MAP:
        return _PSD_BLEND_MODE_MAP[low]
    return "norm"


def write_psd_layers(
    filepath: str,
    width: int,
    height: int,
    depth: int,
    composite_rgb: np.ndarray,
    layers: List[dict],
    icc_profile_bytes: Optional[bytes] = None,
) -> str:
    """
    Punto único de escritura PSD/PSB en disco vía `astroloom_rs.write_psd_file`.
    Normaliza modos de fusión 4CC, contiguidad float32 y promueve automáticamente a `.psb`
    (Photoshop Large Document Format v2) cuando el archivo supera 1.95 GB o 30 000 px.
    Devuelve la ruta final escrita en disco.
    """
    bpc = 2 if int(depth) == 16 else 1
    est_bytes = int(width) * int(height) * 3 * bpc
    norm_layers: List[dict] = []
    for lyr in layers:
        entry = dict(lyr)
        entry["blend_mode"] = normalize_psd_blend_mode(entry.get("blend_mode", "norm"))
        if entry.get("rgb") is not None:
            rgb_c = np.ascontiguousarray(entry["rgb"], dtype=np.float32)
            entry["rgb"] = rgb_c
            est_bytes += int(rgb_c.shape[0]) * int(rgb_c.shape[1]) * 3 * bpc
        if entry.get("alpha") is not None:
            a_c = np.ascontiguousarray(entry["alpha"], dtype=np.float32)
            entry["alpha"] = a_c
            est_bytes += int(a_c.shape[0]) * int(a_c.shape[1]) * bpc
        if entry.get("mask") is not None:
            m_c = np.ascontiguousarray(entry["mask"], dtype=np.float32)
            entry["mask"] = m_c
            est_bytes += int(m_c.shape[0]) * int(m_c.shape[1]) * bpc
        norm_layers.append(entry)

    out_path = filepath
    if (
        (est_bytes > 1_950_000_000 or int(width) > 30_000 or int(height) > 30_000)
        and out_path.lower().endswith(".psd")
    ):
        out_path = out_path[:-4] + ".psb"

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    comp_c = np.ascontiguousarray(np.clip(composite_rgb, 0.0, 1.0), dtype=np.float32)
    astroloom_rs.write_psd_file(
        out_path,
        int(width),
        int(height),
        int(depth),
        comp_c,
        norm_layers,
        icc_profile_bytes,
    )
    return out_path


def export_developer_psd(
    filepath: str,
    composite_image: np.ndarray,
    base_image: Optional[np.ndarray] = None,
    starless_image: Optional[np.ndarray] = None,
    stars_image: Optional[np.ndarray] = None,
    sky_mask: Optional[np.ndarray] = None,
    ground_image: Optional[np.ndarray] = None,
    adjustment_layers: Optional[List[Any]] = None,
    depth: int = 16,
    icc_profile_bytes: Optional[bytes] = None,
    log_fn: Optional[Callable[[str], None]] = None,
    progress_fn: Optional[Callable[[int, str], None]] = None
) -> Tuple[bool, str, int]:
    """
    Exporta el revelado completo a un archivo PSD nativo por capas con máscaras nativas.

    :param filepath: Ruta absoluta de destino (.psd).
    :param composite_image: Imagen procesada final (Float32 RGB [0.0, 1.0]).
    :param base_image: Imagen base estirada/desarrollada completa.
    :param starless_image: Fondo sin estrellas estirado (StarNet), opcional.
    :param stars_image: Imagen de estrellas puras estiradas (StarNet), opcional.
    :param sky_mask: Máscara 2D de cielo (1.0 = cielo, 0.0 = suelo), opcional.
    :param ground_image: Imagen desarrollada con ajustes específicos para el suelo, opcional.
    :param adjustment_layers: Lista opcional de MaskLayer con máscaras locales.
    :param depth: Profundidad de color por canal (16 para uint16, 8 para uint8).
    :param icc_profile_bytes: Bytes del perfil ICC para incrustar en el PSD.
    :param log_fn: Callback opcional para registrar mensajes informativos.
    :param progress_fn: Callback opcional (pct, texto) para notificar el avance del guardado.
    :return: (éxito: bool, mensaje_descriptivo: str, total_capas: int)
    """
    def _log(msg: str):
        if log_fn:
            log_fn(msg)

    def _progress(pct: int, msg: str):
        if progress_fn:
            progress_fn(pct, msg)

    if not HAS_PSD_ENGINE:
        err = "El motor nativo de exportación PSD no está disponible."
        _log(f"[ERROR PSD] {err}")
        return False, err, 0

    if composite_image is None or composite_image.size == 0:
        return False, "La imagen compuesta está vacía.", 0

    h, w = composite_image.shape[:2]
    if depth not in (8, 16):
        depth = 16

    _log(f"[PSD] Creando estructura PSD multicapa ({w}x{h} px, {depth}-bit) con motor Rust...")
    _progress(70, "Estructurando capas PSD...")

    # Preparar máscara de horizonte limpia si existe
    clean_mask = None
    if sky_mask is not None:
        clean_mask = np.squeeze(sky_mask)
        if clean_mask.ndim > 2:
            clean_mask = clean_mask[..., 0]
        clean_mask = clean_mask.astype(np.float32)
        if clean_mask.shape[:2] != (h, w):
            clean_mask = cv2.resize(clean_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        clean_mask = np.clip(clean_mask, 0.0, 1.0)

    def _format_rgb(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 2:
            arr = np.repeat(arr[..., np.newaxis], 3, axis=2)
        if arr.shape[:2] != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)

    def _format_mask(m: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if m is None:
            return None
        if m.ndim > 2:
            m = m[..., 0]
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(np.clip(m, 0.0, 1.0), dtype=np.float32)

    layer_records = []

    # 1. Capa Base / Fondo Revelado (Fondo de la pila PSD)
    source_base = base_image if base_image is not None else composite_image
    base_rgb = _format_rgb(source_base)
    base_name = "01 - Imagen Base Revelada" if (starless_image is not None or clean_mask is not None) else "01 - Imagen Revelada"
    layer_records.append({
        "name": base_name,
        "top": 0, "left": 0, "bottom": h, "right": w,
        "blend_mode": "norm",
        "opacity": 255,
        "visible": True,
        "rgb": base_rgb
    })

    _SYSTEM_IMG_TYPES = {"image_base", "image_starless", "image_stars", "image_ground"}
    has_system_img_layers = bool(
        adjustment_layers and any(getattr(l, "mask_type", None) in _SYSTEM_IMG_TYPES for l in adjustment_layers)
    )

    running_canvas = base_rgb.copy()
    ones_mask = np.ones((h, w), dtype=np.float32)

    if not has_system_img_layers:
        # Modo legado/sin capas de sistema en la pila: bloque base fijo 02..04 + capas de usuario encima
        if starless_image is not None:
            sl_rgb = _format_rgb(starless_image)
            sl_mask = _format_mask(clean_mask)
            layer_records.append({
                "name": "02 - Fondo Starless",
                "top": 0, "left": 0, "bottom": h, "right": w,
                "blend_mode": "norm",
                "opacity": 255,
                "visible": True,
                "rgb": sl_rgb,
                "mask": sl_mask
            })
            if sl_mask is not None:
                m3 = sl_mask[..., np.newaxis]
                running_canvas = sl_rgb * m3 + running_canvas * (1.0 - m3)
            else:
                running_canvas = sl_rgb.copy()

        if stars_image is not None:
            st_rgb = _format_rgb(stars_image)
            st_mask = _format_mask(clean_mask)
            layer_records.append({
                "name": "03 - Estrellas (Trama / Screen)",
                "top": 0, "left": 0, "bottom": h, "right": w,
                "blend_mode": "scrn",
                "opacity": 255,
                "visible": True,
                "rgb": st_rgb,
                "mask": st_mask
            })
            st_eff = st_rgb * st_mask[..., np.newaxis] if st_mask is not None else st_rgb
            running_canvas = 1.0 - (1.0 - running_canvas) * (1.0 - st_eff)

        if clean_mask is not None:
            ground_source = ground_image if ground_image is not None else source_base
            gnd_rgb = _format_rgb(ground_source)
            gnd_layer_name = "04 - Suelo / Paisaje" if starless_image is not None else "02 - Suelo / Paisaje"
            ground_mask = _format_mask(np.clip(1.0 - clean_mask, 0.0, 1.0))
            layer_records.append({
                "name": gnd_layer_name,
                "top": 0, "left": 0, "bottom": h, "right": w,
                "blend_mode": "norm",
                "opacity": 255,
                "visible": True,
                "rgb": gnd_rgb,
                "mask": ground_mask
            })
            if ground_mask is not None:
                gm3 = ground_mask[..., np.newaxis]
                running_canvas = gnd_rgb * gm3 + running_canvas * (1.0 - gm3)

    # 5. Capas en orden real de pila (UI top-to-bottom -> PSD bottom-to-top)
    if adjustment_layers:
        stack_layers = (
            list(reversed(adjustment_layers))
            if has_system_img_layers
            else [l for l in reversed(adjustment_layers) if not getattr(l, 'is_system_layer', False)]
        )
        n_stack = len(stack_layers)

        def _has_local_adj(layer_obj: Any) -> bool:
            return (
                abs(float(getattr(layer_obj, 'temp', 0.0))) > 1e-4
                or abs(float(getattr(layer_obj, 'tint', 0.0))) > 1e-4
                or abs(float(getattr(layer_obj, 'exposure', 0.0))) > 1e-3
                or abs(float(getattr(layer_obj, 'contrast', 0.0))) > 1e-3
                or abs(float(getattr(layer_obj, 'saturation', 1.0)) - 1.0) > 1e-3
                or abs(float(getattr(layer_obj, 'shadows', 0.0))) > 1e-3
                or abs(float(getattr(layer_obj, 'highlights', 0.0))) > 1e-3
                or bool(getattr(layer_obj, 'has_curve', lambda: False)())
            )

        for finished_idx, adj in enumerate(stack_layers, start=1):
            mtype = getattr(adj, 'mask_type', None)
            enabled = bool(getattr(adj, 'enabled', True))
            opacity = float(np.clip(getattr(adj, 'opacity', 1.0), 0.0, 1.0))
            op_u8 = int(opacity * 255)
            layer_name = getattr(adj, 'name', f'Capa {finished_idx}')
            pct = 72 + int(15 * (finished_idx / max(1, n_stack)))
            _progress(pct, f"Ajuste {finished_idx}/{n_stack}: {layer_name[:12]}")

            if mtype == 'image_base':
                continue
            elif mtype == 'image_starless':
                if starless_image is None:
                    continue
                sl_rgb = _format_rgb(starless_image)
                if _has_local_adj(adj):
                    try:
                        from core.mask_layers import apply_local_adjustments_to_image
                        sl_rgb = _format_rgb(apply_local_adjustments_to_image(sl_rgb, ones_mask, adj))
                    except Exception:
                        pass
                sl_mask = _format_mask(clean_mask)
                layer_records.append({
                    "name": "02 - Fondo Starless",
                    "top": 0, "left": 0, "bottom": h, "right": w,
                    "blend_mode": "norm",
                    "opacity": op_u8,
                    "visible": enabled,
                    "rgb": sl_rgb,
                    "mask": sl_mask
                })
                if enabled and opacity > 1e-4:
                    eff = (sl_mask * opacity)[..., np.newaxis] if sl_mask is not None else opacity
                    running_canvas = sl_rgb * eff + running_canvas * (1.0 - eff)
                continue
            elif mtype == 'image_stars':
                if stars_image is None:
                    continue
                st_rgb = _format_rgb(stars_image)
                st_mask = _format_mask(clean_mask)
                bmask = getattr(adj, 'brush_mask', None)
                if bmask is None:
                    bmask = getattr(adj, 'custom_mask', None)
                st_layer_mask = _format_mask(bmask)
                if bool(getattr(adj, 'inverted', False)):
                    st_layer_mask = (
                        np.clip(1.0 - st_layer_mask, 0.0, 1.0)
                        if st_layer_mask is not None
                        else np.zeros((h, w), dtype=np.float32)
                    )
                if st_mask is not None and st_layer_mask is not None:
                    st_mask = np.clip(st_mask * st_layer_mask, 0.0, 1.0)
                elif st_layer_mask is not None:
                    st_mask = st_layer_mask
                layer_records.append({
                    "name": "03 - Estrellas (Trama / Screen)",
                    "top": 0, "left": 0, "bottom": h, "right": w,
                    "blend_mode": "scrn",
                    "opacity": op_u8,
                    "visible": enabled,
                    "rgb": st_rgb,
                    "mask": st_mask
                })
                if enabled and opacity > 1e-4:
                    st_eff = st_rgb * (st_mask * opacity)[..., np.newaxis] if st_mask is not None else (st_rgb * opacity)
                    running_canvas = 1.0 - (1.0 - running_canvas) * (1.0 - np.clip(st_eff, 0.0, 1.0))
                continue
            elif mtype == 'image_ground':
                if clean_mask is None:
                    continue
                ground_source = ground_image if ground_image is not None else source_base
                gnd_rgb = _format_rgb(ground_source)
                if _has_local_adj(adj):
                    try:
                        from core.mask_layers import apply_local_adjustments_to_image
                        gnd_rgb = _format_rgb(apply_local_adjustments_to_image(gnd_rgb, ones_mask, adj))
                    except Exception:
                        pass
                ground_mask = _format_mask(np.clip(1.0 - clean_mask, 0.0, 1.0))
                layer_records.append({
                    "name": "04 - Suelo / Paisaje",
                    "top": 0, "left": 0, "bottom": h, "right": w,
                    "blend_mode": "norm",
                    "opacity": op_u8,
                    "visible": enabled,
                    "rgb": gnd_rgb,
                    "mask": ground_mask
                })
                if enabled and opacity > 1e-4 and ground_mask is not None:
                    gm3 = (ground_mask * opacity)[..., np.newaxis]
                    running_canvas = gnd_rgb * gm3 + running_canvas * (1.0 - gm3)
                continue

            is_raster = mtype == 'image_raster' or getattr(adj, 'layer_kind', None) == 'image'
            bmask = getattr(adj, 'brush_mask', None)
            if bmask is None:
                bmask = getattr(adj, 'custom_mask', None)

            if is_raster and getattr(adj, 'image_data', None) is not None:
                raw_img = getattr(adj, 'image_data')
                if raw_img.ndim == 2:
                    raw_img = np.repeat(raw_img[..., np.newaxis], 3, axis=-1)
                elif raw_img.ndim == 3 and raw_img.shape[2] == 1:
                    raw_img = np.repeat(raw_img, 3, axis=-1)
                if raw_img.shape[:2] != (h, w):
                    raw_img = cv2.resize(raw_img, (w, h), interpolation=cv2.INTER_AREA)

                if not getattr(adj, 'is_transform_identity', lambda: True)():
                    scale_x = max(0.01, float(getattr(adj, 'scale_x', getattr(adj, 'scale', 1.0))))
                    scale_y = max(0.01, float(getattr(adj, 'scale_y', getattr(adj, 'scale', 1.0))))
                    angle_val = float(getattr(adj, 'angle', 0.0))
                    h_r, w_r = raw_img.shape[:2]
                    theta = np.deg2rad(angle_val)
                    cos_t, sin_t = np.cos(theta), np.sin(theta)
                    a = scale_x * cos_t
                    b = -scale_y * sin_t
                    c = scale_x * sin_t
                    d = scale_y * cos_t
                    cx, cy = w / 2.0, h / 2.0
                    tx = float(getattr(adj, 'offset_x', 0.0)) * w
                    ty = float(getattr(adj, 'offset_y', 0.0)) * h
                    M = np.array([
                        [a * (w / float(w_r)), b * (h / float(h_r)), cx - a * cx - b * cy + tx],
                        [c * (w / float(w_r)), d * (h / float(h_r)), cy - c * cx - d * cy + ty]
                    ], dtype=np.float32)
                    raw_img = cv2.warpAffine(
                        raw_img, M, (w, h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(0.0, 0.0, 0.0)
                    )
                    pts = np.array([[0.0, 0.0], [float(w_r), 0.0], [float(w_r), float(h_r)], [0.0, float(h_r)]], dtype=np.float32)
                    pts_dst = cv2.transform(pts.reshape(1, -1, 2), M).reshape(-1, 2)
                    valid_alpha = np.zeros((h, w), dtype=np.float32)
                    cv2.fillConvexPoly(valid_alpha, np.int32(np.round(pts_dst)), 1.0)
                    bmask = bmask * valid_alpha if bmask is not None else valid_alpha

                b_mode = getattr(adj, 'blend_mode', 'normal')
                psd_mode = {
                    "normal": "norm",
                    "screen": "scrn",
                    "luminosity": "lum ",
                    "soft_light": "sLit",
                    "overlay": "over",
                    "multiply": "mul "
                }.get(b_mode, "norm")

                r_rgb = _format_rgb(raw_img)
                r_mask = _format_mask(bmask) if bmask is not None else None
                layer_records.append({
                    "name": f"Ráster - {layer_name}",
                    "top": 0, "left": 0, "bottom": h, "right": w,
                    "blend_mode": psd_mode,
                    "opacity": op_u8,
                    "visible": enabled,
                    "rgb": r_rgb,
                    "mask": r_mask
                })
                if enabled and opacity > 1e-4:
                    from core.mask_layers.blending import apply_blend_mode
                    eff = (r_mask * opacity) if r_mask is not None else opacity
                    running_canvas = apply_blend_mode(
                        running_canvas,
                        r_rgb,
                        b_mode,
                        eff,
                        blend_if=adj.blend_if_tuple() if hasattr(adj, "blend_if_tuple") else None,
                    )
            elif not is_raster:
                try:
                    from core.mask_layers import compute_effective_layer_mask
                    bmask = compute_effective_layer_mask(
                        adj,
                        running_canvas,
                        master_sky_mask=clean_mask,
                        starless_image=starless_image,
                        stars_image=stars_image,
                    )
                except Exception:
                    bmask = None
                if bmask is None:
                    continue
                try:
                    from core.mask_layers import apply_local_adjustments_to_image
                    adj_rgb = apply_local_adjustments_to_image(running_canvas, ones_mask, adj)
                except Exception:
                    adj_rgb = running_canvas

                adj_rgb_fmt = _format_rgb(adj_rgb)
                adj_mask_fmt = _format_mask(bmask)
                layer_records.append({
                    "name": f"Ajuste - {layer_name}",
                    "top": 0, "left": 0, "bottom": h, "right": w,
                    "blend_mode": "norm",
                    "opacity": op_u8,
                    "visible": enabled,
                    "rgb": adj_rgb_fmt,
                    "mask": adj_mask_fmt
                })
                if enabled and opacity > 1e-4 and adj_mask_fmt is not None:
                    am3 = (adj_mask_fmt * opacity)[..., np.newaxis]
                    running_canvas = adj_rgb_fmt * am3 + running_canvas * (1.0 - am3)

    # 6. Capa Cúspide de Referencia: Resultado Revelado Final AstroLoom (Compuesto)
    # Por defecto 'visible=False' para no alterar el revelado interactivo por capas
    layer_records.append({
        "name": "00 - Revelado Final (Referencia AstroLoom)",
        "top": 0, "left": 0, "bottom": h, "right": w,
        "blend_mode": "norm",
        "opacity": 255,
        "visible": False,
        "rgb": _format_rgb(composite_image)
    })

    total_layers = len(layer_records)
    _log(f"[PSD] Escribiendo archivo en disco ({total_layers} capas generadas con máscaras nativas)...")
    _progress(88, f"Escribiendo {total_layers} capas...")

    comp_contiguous = _format_rgb(composite_image)
    saved_path = write_psd_layers(
        filepath,
        w,
        h,
        depth,
        comp_contiguous,
        layer_records,
        icc_profile_bytes=icc_profile_bytes,
    )

    file_size_mb = os.path.getsize(saved_path) / (1024.0 * 1024.0)
    fmt_tag = "PSB" if saved_path.lower().endswith(".psb") else "PSD"
    desc = f"{fmt_tag} multicapa ({total_layers} capas, {depth}-bit, {file_size_mb:.1f} MB)"
    _log(f"[{fmt_tag} FINALIZADO] Guardado con éxito: {os.path.basename(saved_path)} ({desc})")
    _progress(100, "PSD guardado con éxito")

    return True, desc, total_layers


def export_panorama_layered_psd(
    filepath: str,
    result: Any,
    cropped: bool = False,
    depth: int = 16,
    icc_profile_bytes: Optional[bytes] = None,
) -> Tuple[bool, str, int]:
    """Exporta una panorámica a PSD multicapa con un recorte+máscara por panel cosido (sin duplicar la imagen)."""
    if not HAS_PSD_ENGINE:
        return False, "Motor PSD nativo (astroloom_rs) no disponible.", 0

    use_crop = bool(cropped and getattr(result, "cropped_image", None) is not None and getattr(result, "crop_rect", None) is not None)
    comp = result.cropped_image if use_crop else result.image
    if comp is None:
        return False, "No hay imagen panorámica disponible para exportar.", 0

    comp_f32 = np.ascontiguousarray(np.clip(comp, 0.0, 1.0), dtype=np.float32)
    h, w = comp_f32.shape[:2]
    ox, oy = (int(result.crop_rect[0]), int(result.crop_rect[1])) if use_crop else (0, 0)

    layers: List[dict] = []
    panel_entries = list(getattr(result, "panel_layers", None) or [])
    can_use_panels = bool(panel_entries) and abs(float(getattr(result, "arch_curvature", 0.0))) <= 1e-4

    if can_use_panels:
        for entry in panel_entries:
            rgb_path = entry.get("rgb_path")
            mask_path = entry.get("mask_path")
            if not rgb_path or not mask_path or not os.path.isfile(rgb_path) or not os.path.isfile(mask_path):
                continue

            l = int(entry["left"]) - ox
            t = int(entry["top"]) - oy
            r = int(entry["right"]) - ox
            b = int(entry["bottom"]) - oy

            cl = max(0, l)
            ct = max(0, t)
            cr = min(w, r)
            cb = min(h, b)
            if cr <= cl or cb <= ct:
                continue

            rgb_u16 = np.load(rgb_path)
            mask_u8 = np.load(mask_path)
            sy0, sy1 = ct - t, cb - t
            sx0, sx1 = cl - l, cr - l

            p_rgb = np.ascontiguousarray(rgb_u16[sy0:sy1, sx0:sx1].astype(np.float32) * (1.0 / 65535.0))
            p_mask = mask_u8[sy0:sy1, sx0:sx1].astype(np.float32) * (1.0 / 255.0)
            # Suavizado ligero de costura acotado a los píxeles válidos del panel
            valid = np.any(p_rgb > 1e-6, axis=2)
            if min(p_mask.shape[:2]) >= 16:
                p_mask = cv2.GaussianBlur(p_mask, (0, 0), sigmaX=6.0)
                p_mask[~valid] = 0.0
            p_mask = np.ascontiguousarray(np.clip(p_mask, 0.0, 1.0), dtype=np.float32)

            layers.append({
                "name": str(entry.get("name", "Panel")),
                "top": ct,
                "left": cl,
                "bottom": cb,
                "right": cr,
                "blend_mode": "norm",
                "opacity": 255,
                "visible": True,
                "rgb": p_rgb,
                "mask": p_mask,
            })

    # Fallback limpio de 1 sola capa si no hay paneles en disco o se aplicó deformación de arco
    if not layers:
        layers.append({
            "name": "01 - Panorámica",
            "top": 0,
            "left": 0,
            "bottom": h,
            "right": w,
            "blend_mode": "norm",
            "opacity": 255,
            "visible": True,
            "rgb": comp_f32,
        })

    # Capa opcional de anotaciones del Plate Solver
    ann_rgba = getattr(result, "annotation_rgba", None)
    if ann_rgba is not None:
        ann_slice = ann_rgba[oy:oy + h, ox:ox + w] if use_crop else ann_rgba
        if ann_slice.shape[:2] == (h, w) and ann_slice.ndim == 3 and ann_slice.shape[2] == 4:
            layers.append({
                "name": "Anotaciones (Plate Solver)",
                "top": 0,
                "left": 0,
                "bottom": h,
                "right": w,
                "blend_mode": "norm",
                "opacity": 230,
                "visible": True,
                "rgb": np.ascontiguousarray(ann_slice[..., :3].astype(np.float32) * (1.0 / 255.0)),
                "alpha": np.ascontiguousarray(ann_slice[..., 3].astype(np.float32) * (1.0 / 255.0)),
            })

    saved_path = write_psd_layers(
        filepath,
        w,
        h,
        depth,
        comp_f32,
        layers,
        icc_profile_bytes=icc_profile_bytes,
    )

    file_size_mb = os.path.getsize(saved_path) / (1024.0 * 1024.0)
    fmt_tag = "PSB" if saved_path.lower().endswith(".psb") else "PSD"
    extra = f" -> {os.path.basename(saved_path)}" if saved_path != filepath else ""
    desc = f"{fmt_tag} {depth}-bit ({len(layers)} capas, {file_size_mb:.1f} MB{extra})"
    return True, desc, len(layers)
