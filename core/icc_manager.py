"""
core/icc_manager.py - Gestor integral de perfiles de color ICC para Asrtoloom.
Permite incrustar etiquetas estándar ICC (Tag 34675 / InterColorProfile) en archivos TIFF,
garantizando compatibilidad colorimétrica total.
"""

import os
import struct
import tifffile
import numpy as np
import rawpy

# Aceleración nativa en Rust vía PyO3 / Rayon
try:
    import astroloom_rs
    HAS_RUST = True
except ImportError:
    HAS_RUST = False

ICC_PROFILES_DIR = os.path.join(os.path.dirname(__file__), "icc_profiles")

PROFILE_MAP = {
    "srgb": "sRGB.icc",
    "adobe": "AdobeRGB1998.icc",
    "prophoto": "ProPhotoRGB.icc"
}

RAWPY_COLORSPACE_MAP = {
    "srgb": rawpy.ColorSpace.sRGB,
    "adobe": rawpy.ColorSpace.Adobe,
    "prophoto": rawpy.ColorSpace.ProPhoto
}


def get_rawpy_colorspace(color_space: str = "srgb") -> rawpy.ColorSpace:
    """Devuelve el espacio de color correspondiente para la decodificación de LibRaw."""
    if not color_space:
        return rawpy.ColorSpace.sRGB
    key = str(color_space).lower().strip()
    return RAWPY_COLORSPACE_MAP.get(key, rawpy.ColorSpace.sRGB)


def get_icc_profile_bytes(color_space: str = "srgb") -> bytes:
    """
    Obtiene los bytes en crudo del perfil de color ICC especificado ('srgb', 'adobe', 'prophoto').
    """
    key = str(color_space).lower().strip() if color_space else "srgb"
    filename = PROFILE_MAP.get(key, "sRGB.icc")
    profile_path = os.path.join(ICC_PROFILES_DIR, filename)

    if not os.path.exists(profile_path):
        raise FileNotFoundError(
            f"Perfil ICC requerido no encontrado: {profile_path} (color_space={key!r})"
        )
    with open(profile_path, "rb") as f:
        return f.read()


def extract_icc_profile(filepath: str) -> bytes | None:
    """
    Extrae el perfil ICC incrustado en una toma de entrada (formato TIFF / Tag 34675) si existe.
    Permite preservar el espacio de color de origen del usuario al procesar ráfagas precalibradas.
    """
    if not filepath or not os.path.exists(filepath):
        return None
    
    ext = os.path.splitext(filepath)[1].lower()
    if ext in ['.tif', '.tiff']:
        try:
            with tifffile.TiffFile(filepath) as tif:
                tag = tif.pages[0].tags.get(34675)  # Tag 34675: InterColorProfile
                if tag is not None and tag.value:
                    return bytes(tag.value)
        except Exception:
            pass
            
    return None


def normalize_colorspace_name(color_space: str | None) -> str:
    """Normaliza el identificador del espacio de color a una clave canónica ('srgb', 'adobe', 'prophoto')."""
    if not color_space:
        return "srgb"
    key = str(color_space).lower().strip()
    if "prophoto" in key or "romm" in key:
        return "prophoto"
    if "adobe" in key:
        return "adobe"
    return "srgb"


def _decode_icc_desc_tag(payload: bytes) -> str | None:
    if len(payload) < 12:
        return None
    type_sig = payload[:4]
    if type_sig == b"desc":
        (ascii_len,) = struct.unpack_from(">I", payload, 8)
        raw = payload[12 : 12 + min(ascii_len, len(payload) - 12)]
        return raw.split(b"\x00", 1)[0].decode("latin-1", errors="replace").strip()
    if type_sig == b"mluc" and len(payload) >= 16:
        num_rec, rec_size = struct.unpack_from(">II", payload, 8)
        if rec_size < 12 or num_rec == 0:
            return None
        max_rec = min(num_rec, (len(payload) - 16) // rec_size)
        chosen: tuple[int, int] | None = None
        for idx in range(max_rec):
            base = 16 + idx * rec_size
            lang = payload[base : base + 2]
            str_len, str_off = struct.unpack_from(">II", payload, base + 4)
            if str_off + str_len <= len(payload):
                if chosen is None or lang == b"en":
                    chosen = (str_off, str_len)
                if lang == b"en":
                    break
        if chosen is not None:
            off, ln = chosen
            return payload[off : off + ln].decode("utf-16-be", errors="replace").strip("\x00").strip()
        return None
    if type_sig == b"text":
        return payload[8:].split(b"\x00", 1)[0].decode("latin-1", errors="replace").strip()
    return None


def get_profile_description(icc_bytes: bytes) -> str:
    """Devuelve la descripción legible del perfil ICC leyendo su tabla binaria (ICC v2/v4)."""
    if not icc_bytes:
        return "Sin perfil incrustado"
    buf = bytes(icc_bytes)
    if len(buf) < 132 or buf[36:40] != b"acsp":
        return "Perfil ICC Binario"
    (tag_count,) = struct.unpack_from(">I", buf, 128)
    if tag_count > (len(buf) - 132) // 12:
        return "Perfil ICC Binario"
    for i in range(tag_count):
        sig, offset, size = struct.unpack_from(">4sII", buf, 132 + i * 12)
        if sig in (b"desc", b"dscm"):
            if offset < 128 or offset + size > len(buf):
                return "Perfil ICC Binario"
            text = _decode_icc_desc_tag(buf[offset : offset + size])
            if text is None:
                return "Perfil ICC Binario"
            return text or "Perfil ICC Personalizado"
    return "Perfil ICC Personalizado"


def identify_colorspace_from_icc(icc_bytes: bytes) -> str:
    """Identifica el espacio canónico ('srgb', 'adobe', 'prophoto') a partir de los bytes ICC."""
    if not icc_bytes:
        return "srgb"
    desc = get_profile_description(icc_bytes)
    return normalize_colorspace_name(desc)


# =============================================================================
# ÁLGEBRA LINEAL Y MATRICES DE TRANSFORMACIÓN DE COLOR (CIE D65 / D50)
# =============================================================================

# Matriz sRGB lineal (D65) <-> Adobe RGB (1998, D65)
M_sRGB_to_Adobe = np.array([
    [0.7151626, 0.2848374, 0.0000000],
    [0.0000000, 1.0000000, 0.0000000],
    [0.0000000, 0.0411705, 0.9588295]
], dtype=np.float32)
M_sRGB_to_Adobe /= M_sRGB_to_Adobe.sum(axis=1, keepdims=True)
M_Adobe_to_sRGB = np.linalg.inv(M_sRGB_to_Adobe).astype(np.float32)

# Matriz sRGB lineal (D65) <-> ProPhoto RGB (D50, adaptación cromática Bradford)
M_sRGB_to_ProPhoto = np.array([
    [0.5293459, 0.3300728, 0.1405812],
    [0.0983744, 0.8734611, 0.0281647],
    [0.0168832, 0.1176725, 0.8654443]
], dtype=np.float32)
M_sRGB_to_ProPhoto /= M_sRGB_to_ProPhoto.sum(axis=1, keepdims=True)
M_ProPhoto_to_sRGB = np.linalg.inv(M_sRGB_to_ProPhoto).astype(np.float32)

# Matriz Adobe RGB (D65) <-> ProPhoto RGB (D50)
M_Adobe_to_ProPhoto = (M_sRGB_to_ProPhoto @ M_Adobe_to_sRGB).astype(np.float32)
M_Adobe_to_ProPhoto /= M_Adobe_to_ProPhoto.sum(axis=1, keepdims=True)
M_ProPhoto_to_Adobe = np.linalg.inv(M_Adobe_to_ProPhoto).astype(np.float32)


COLOR_MATRICES = {
    ("srgb", "adobe"): M_sRGB_to_Adobe,
    ("adobe", "srgb"): M_Adobe_to_sRGB,
    ("srgb", "prophoto"): M_sRGB_to_ProPhoto,
    ("prophoto", "srgb"): M_ProPhoto_to_sRGB,
    ("adobe", "prophoto"): M_Adobe_to_ProPhoto,
    ("prophoto", "adobe"): M_ProPhoto_to_Adobe,
}


def convert_colorspace(
    img_data: np.ndarray,
    src_space: str = "srgb",
    dst_space: str = "srgb"
) -> np.ndarray:
    """
    Convierte una imagen (float32, uint16 o uint8) entre espacios de color
    (sRGB, Adobe RGB 1998, ProPhoto RGB) preservando el rango dinámico y el tipo de dato.
    Acelerado en Rust mediante LUTs (16-bit / 8-bit) y álgebra matricial Bradford.
    """
    if img_data is None or img_data.size == 0:
        return img_data

    src_k = normalize_colorspace_name(src_space)
    dst_k = normalize_colorspace_name(dst_space)

    if src_k == dst_k:
        return img_data

    pair = (src_k, dst_k)
    if pair not in COLOR_MATRICES:
        return img_data

    mat = COLOR_MATRICES[pair]
    orig_dtype = img_data.dtype
    mat_f32 = np.ascontiguousarray(mat, dtype=np.float32)

    if orig_dtype == np.uint16:
        return astroloom_rs.convert_colorspace_u16_bradford_rs(
            np.ascontiguousarray(img_data, dtype=np.uint16),
            src_space=src_k,
            dst_space=dst_k,
            matrix=mat_f32,
        )
    if orig_dtype == np.uint8:
        return astroloom_rs.convert_colorspace_u8_bradford_rs(
            np.ascontiguousarray(img_data, dtype=np.uint8),
            src_space=src_k,
            dst_space=dst_k,
            matrix=mat_f32,
        )
    if np.issubdtype(orig_dtype, np.floating):
        res_conv = astroloom_rs.convert_colorspace_bradford_rs(
            np.ascontiguousarray(img_data, dtype=np.float32),
            src_space=src_k,
            dst_space=dst_k,
            matrix=mat_f32,
        )
        return res_conv.astype(orig_dtype) if orig_dtype != np.float32 else res_conv

    raise TypeError(f"Tipo de dato no soportado para convert_colorspace: {orig_dtype}")


def save_tiff_with_icc(
    output_path: str,
    img_data: np.ndarray,
    color_space: str = None,
    icc_bytes: bytes = None,
    compression: str = "zlib",
    photometric: str = "rgb",
    source_color_space: str = "srgb",
    convert_color: bool = True,
    profile_name: str = None,
) -> None:
    """
    Guarda una imagen en formato TIFF (flotante de 32 bits o entero de 16 bits)
    convirtiendo de forma precisa el espacio de color (p. ej. sRGB -> ProPhoto/AdobeRGB)
    e incrustando atómicamente el perfil ICC correspondiente (Tag 34675).
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # 1. Determinar el perfil de destino canónico
    if color_space is None and profile_name is not None:
        color_space = profile_name

    if color_space is None:
        if icc_bytes is not None and len(icc_bytes) > 0:
            target_space = identify_colorspace_from_icc(icc_bytes)
        else:
            from core.config_manager import get_config_val
            color_space = get_config_val("icc_profile", "srgb")
            target_space = normalize_colorspace_name(color_space)
    else:
        target_space = normalize_colorspace_name(color_space)

    # 2. Determinar los bytes ICC finales a incrustar
    final_icc = icc_bytes
    if final_icc is None or len(final_icc) == 0:
        final_icc = get_icc_profile_bytes(target_space)

    # 3. Conversión de coordenadas de color si el espacio origen difiere del destino
    clean_data = img_data
    src_space = normalize_colorspace_name(source_color_space)
    if convert_color and src_space != target_space:
        clean_data = convert_colorspace(clean_data, src_space=src_space, dst_space=target_space)

    # 4. Sanitización contra NaNs e Infs y acondicionamiento de tipo
    if np.issubdtype(clean_data.dtype, np.floating):
        clean_data = np.ascontiguousarray(clean_data, dtype=np.float32)
        if np.isnan(clean_data).any() or np.isinf(clean_data).any():
            clean_data = np.nan_to_num(clean_data, nan=0.0, posinf=1.0, neginf=0.0)
        clean_data = np.clip(clean_data, 0.0, 1.0)
    elif clean_data.dtype == np.uint16:
        clean_data = np.ascontiguousarray(np.clip(clean_data, 0, 65535), dtype=np.uint16)
    elif clean_data.dtype == np.uint8:
        clean_data = np.ascontiguousarray(np.clip(clean_data, 0, 255), dtype=np.uint8)

    # 5. Eliminar archivo previo si existe para evitar bloqueos
    if os.path.exists(output_path):
        try:
            os.remove(output_path)
        except Exception:
            pass

    # 6. Escritura en disco con etiqueta ICC Profile
    if final_icc and len(final_icc) > 0:
        tifffile.imwrite(
            output_path,
            clean_data,
            compression=compression,
            photometric=photometric,
            iccprofile=final_icc
        )
    else:
        tifffile.imwrite(
            output_path,
            clean_data,
            compression=compression,
            photometric=photometric
        )
