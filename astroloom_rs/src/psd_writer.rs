use numpy::ndarray::ArrayView3;
use numpy::{PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};

// ============================================================================
// ESCRITOR NATIVO DE ARCHIVOS PSD MULTICAPA (core/psd_export.py, meteors, eclipse)
// Escritor nativo ultrarrápido de archivos PSD multicapa en Rust.
// ============================================================================

struct PsdChannel {
    id: i16,
    data: Vec<u8>,
}

struct PsdLayer {
    name: String,
    top: i32,
    left: i32,
    bottom: i32,
    right: i32,
    blend_mode: [u8; 4],
    opacity: u8,
    visible: bool,
    has_mask: bool,
    mask_top: i32,
    mask_left: i32,
    mask_bottom: i32,
    mask_right: i32,
    channels: Vec<PsdChannel>,
}

fn f32_to_bytes(slice: &[f32], depth: u16) -> Vec<u8> {
    if depth == 16 {
        let mut buf = vec![0u8; slice.len() * 2];
        buf.par_chunks_exact_mut(2)
            .zip(slice.par_iter())
            .for_each(|(b, &val)| {
                let v = (val.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                let be = v.to_be_bytes();
                b[0] = be[0];
                b[1] = be[1];
            });
        buf
    } else {
        let mut buf = vec![0u8; slice.len()];
        buf.par_iter_mut()
            .zip(slice.par_iter())
            .for_each(|(b, &val)| {
                *b = (val.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            });
        buf
    }
}

fn u16_to_bytes(slice: &[u16], depth: u16) -> Vec<u8> {
    if depth == 16 {
        let mut buf = vec![0u8; slice.len() * 2];
        buf.par_chunks_exact_mut(2)
            .zip(slice.par_iter())
            .for_each(|(b, &val)| {
                let be = val.to_be_bytes();
                b[0] = be[0];
                b[1] = be[1];
            });
        buf
    } else {
        let mut buf = vec![0u8; slice.len()];
        buf.par_iter_mut()
            .zip(slice.par_iter())
            .for_each(|(b, &val)| {
                *b = (val >> 8) as u8;
            });
        buf
    }
}

fn u8_to_bytes(slice: &[u8], depth: u16) -> Vec<u8> {
    if depth == 16 {
        let mut buf = vec![0u8; slice.len() * 2];
        buf.par_chunks_exact_mut(2)
            .zip(slice.par_iter())
            .for_each(|(b, &val)| {
                let v = ((val as u16) << 8) | (val as u16);
                let be = v.to_be_bytes();
                b[0] = be[0];
                b[1] = be[1];
            });
        buf
    } else {
        slice.to_vec()
    }
}

fn extract_2d_channel(py: Python<'_>, obj: &Bound<'_, PyAny>, depth: u16) -> PyResult<Vec<u8>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<f32>>() {
        let slice = arr.as_slice()?;
        Ok(py.allow_threads(|| f32_to_bytes(slice, depth)))
    } else if let Ok(arr) = obj.extract::<PyReadonlyArray2<u16>>() {
        let slice = arr.as_slice()?;
        Ok(py.allow_threads(|| u16_to_bytes(slice, depth)))
    } else if let Ok(arr) = obj.extract::<PyReadonlyArray2<u8>>() {
        let slice = arr.as_slice()?;
        Ok(py.allow_threads(|| u8_to_bytes(slice, depth)))
    } else {
        Err(PyValueError::new_err("El canal debe ser un array 2D de NumPy (f32, u16 o u8)"))
    }
}

fn extract_rgb3_channels(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    depth: u16,
) -> PyResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<f32>>() {
        let view = arr.as_array();
        let (h, w, c) = view.dim();
        if c < 3 {
            return Err(PyValueError::new_err("El array RGB debe tener al menos 3 canales"));
        }
        let total = h * w;
        Ok(py.allow_threads(|| {
            let r = extract_f32_plane(&view, 0, total, depth);
            let g = extract_f32_plane(&view, 1, total, depth);
            let b = extract_f32_plane(&view, 2, total, depth);
            (r, g, b)
        }))
    } else if let Ok(arr) = obj.extract::<PyReadonlyArray3<u16>>() {
        let view = arr.as_array();
        let (h, w, c) = view.dim();
        if c < 3 {
            return Err(PyValueError::new_err("El array RGB debe tener al menos 3 canales"));
        }
        let total = h * w;
        Ok(py.allow_threads(|| {
            let r = extract_u16_plane(&view, 0, total, depth);
            let g = extract_u16_plane(&view, 1, total, depth);
            let b = extract_u16_plane(&view, 2, total, depth);
            (r, g, b)
        }))
    } else if let Ok(arr) = obj.extract::<PyReadonlyArray3<u8>>() {
        let view = arr.as_array();
        let (h, w, c) = view.dim();
        if c < 3 {
            return Err(PyValueError::new_err("El array RGB debe tener al menos 3 canales"));
        }
        let total = h * w;
        Ok(py.allow_threads(|| {
            let r = extract_u8_plane(&view, 0, total, depth);
            let g = extract_u8_plane(&view, 1, total, depth);
            let b = extract_u8_plane(&view, 2, total, depth);
            (r, g, b)
        }))
    } else {
        Err(PyValueError::new_err("El array RGB compuesto debe ser 3D (f32, u16 o u8)"))
    }
}

fn extract_f32_plane(view: &ArrayView3<f32>, ch_idx: usize, total: usize, depth: u16) -> Vec<u8> {
    let (_h, w, _) = view.dim();
    if depth == 16 {
        let mut buf = vec![0u8; total * 2];
        buf.par_chunks_exact_mut(w * 2)
            .enumerate()
            .for_each(|(y, row_bytes)| {
                for x in 0..w {
                    let val = view[[y, x, ch_idx]];
                    let v = (val.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    let be = v.to_be_bytes();
                    row_bytes[x * 2] = be[0];
                    row_bytes[x * 2 + 1] = be[1];
                }
            });
        buf
    } else {
        let mut buf = vec![0u8; total];
        buf.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row_bytes)| {
                for x in 0..w {
                    let val = view[[y, x, ch_idx]];
                    row_bytes[x] = (val.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            });
        buf
    }
}

fn extract_u16_plane(view: &ArrayView3<u16>, ch_idx: usize, total: usize, depth: u16) -> Vec<u8> {
    let (_h, w, _) = view.dim();
    if depth == 16 {
        let mut buf = vec![0u8; total * 2];
        buf.par_chunks_exact_mut(w * 2)
            .enumerate()
            .for_each(|(y, row_bytes)| {
                for x in 0..w {
                    let val = view[[y, x, ch_idx]];
                    let be = val.to_be_bytes();
                    row_bytes[x * 2] = be[0];
                    row_bytes[x * 2 + 1] = be[1];
                }
            });
        buf
    } else {
        let mut buf = vec![0u8; total];
        buf.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row_bytes)| {
                for x in 0..w {
                    let val = view[[y, x, ch_idx]];
                    row_bytes[x] = (val >> 8) as u8;
                }
            });
        buf
    }
}

fn extract_u8_plane(view: &ArrayView3<u8>, ch_idx: usize, total: usize, depth: u16) -> Vec<u8> {
    let (_h, w, _) = view.dim();
    if depth == 16 {
        let mut buf = vec![0u8; total * 2];
        buf.par_chunks_exact_mut(w * 2)
            .enumerate()
            .for_each(|(y, row_bytes)| {
                for x in 0..w {
                    let val = view[[y, x, ch_idx]];
                    let v = ((val as u16) << 8) | (val as u16);
                    let be = v.to_be_bytes();
                    row_bytes[x * 2] = be[0];
                    row_bytes[x * 2 + 1] = be[1];
                }
            });
        buf
    } else {
        let mut buf = vec![0u8; total];
        buf.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row_bytes)| {
                for x in 0..w {
                    row_bytes[x] = view[[y, x, ch_idx]];
                }
            });
        buf
    }
}

fn parse_blend_mode(mode: &str) -> [u8; 4] {
    match mode.trim().to_lowercase().as_str() {
        "scrn" | "screen" => *b"scrn",
        "lite" | "lighten" => *b"lite",
        "mul" | "multiply" => *b"mul ",
        "over" | "overlay" => *b"over",
        "add" | "linear_dodge" | "lddg" => *b"lddg",
        "lum" | "luminosity" => *b"lum ",
        "slit" | "sftl" | "soft_light" | "softlight" => *b"sLit",
        _ => *b"norm",
    }
}

#[pyfunction]
#[pyo3(signature = (filepath, width, height, depth, composite_rgb, layers, icc_profile = None))]
pub fn write_psd_file(
    py: Python<'_>,
    filepath: String,
    width: u32,
    height: u32,
    depth: u16,
    composite_rgb: Bound<'_, PyAny>,
    layers: Bound<'_, PyList>,
    icc_profile: Option<&[u8]>,
) -> PyResult<bool> {
    if depth != 8 && depth != 16 {
        return Err(PyValueError::new_err("La profundidad del PSD debe ser 8 o 16 bits"));
    }

    // 1. Extraer planos RGB compuestos para vista previa de fondo
    let (comp_r, comp_g, comp_b) = extract_rgb3_channels(py, &composite_rgb, depth)?;

    // 2. Extraer capas individuales
    let mut parsed_layers: Vec<PsdLayer> = Vec::with_capacity(layers.len());

    for item in layers.iter() {
        let dict = item.downcast::<PyDict>()?;

        let name = dict
            .get_item("name")?
            .and_then(|v| v.extract::<String>().ok())
            .unwrap_or_else(|| "Capa".to_string());

        let top = dict
            .get_item("top")?
            .and_then(|v| v.extract::<i32>().ok())
            .unwrap_or(0);
        let left = dict
            .get_item("left")?
            .and_then(|v| v.extract::<i32>().ok())
            .unwrap_or(0);
        let bottom = dict
            .get_item("bottom")?
            .and_then(|v| v.extract::<i32>().ok())
            .unwrap_or(height as i32);
        let right = dict
            .get_item("right")?
            .and_then(|v| v.extract::<i32>().ok())
            .unwrap_or(width as i32);

        let blend_str = dict
            .get_item("blend_mode")?
            .and_then(|v| v.extract::<String>().ok())
            .unwrap_or_else(|| "norm".to_string());
        let blend_mode = parse_blend_mode(&blend_str);

        let opacity = dict
            .get_item("opacity")?
            .and_then(|v| v.extract::<u8>().ok())
            .unwrap_or(255);
        let visible = dict
            .get_item("visible")?
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(true);

        // Canales RGB de la capa
        let (ch_r, ch_g, ch_b) = if let Some(rgb_obj) = dict.get_item("rgb")? {
            extract_rgb3_channels(py, &rgb_obj, depth)?
        } else {
            let r_obj = dict.get_item("r")?.ok_or_else(|| PyValueError::new_err("Falta canal R o RGB"))?;
            let g_obj = dict.get_item("g")?.ok_or_else(|| PyValueError::new_err("Falta canal G"))?;
            let b_obj = dict.get_item("b")?.ok_or_else(|| PyValueError::new_err("Falta canal B"))?;
            (
                extract_2d_channel(py, &r_obj, depth)?,
                extract_2d_channel(py, &g_obj, depth)?,
                extract_2d_channel(py, &b_obj, depth)?,
            )
        };

        let mut channels = Vec::new();

        // Canal de máscara de usuario (channel ID: -2)
        let mut has_mask = false;
        let mut m_top = 0;
        let mut m_left = 0;
        let mut m_bottom = height as i32;
        let mut m_right = width as i32;

        if let Some(mask_obj) = dict.get_item("mask")? {
            if !mask_obj.is_none() {
                let mask_bytes = extract_2d_channel(py, &mask_obj, depth)?;
                has_mask = true;
                m_top = dict
                    .get_item("mask_top")?
                    .and_then(|v| v.extract::<i32>().ok())
                    .unwrap_or(top);
                m_left = dict
                    .get_item("mask_left")?
                    .and_then(|v| v.extract::<i32>().ok())
                    .unwrap_or(left);
                m_bottom = dict
                    .get_item("mask_bottom")?
                    .and_then(|v| v.extract::<i32>().ok())
                    .unwrap_or(bottom);
                m_right = dict
                    .get_item("mask_right")?
                    .and_then(|v| v.extract::<i32>().ok())
                    .unwrap_or(right);

                channels.push(PsdChannel {
                    id: -2,
                    data: mask_bytes,
                });
            }
        }

        // Canal alfa / transparencia (channel ID: -1)
        if let Some(alpha_obj) = dict.get_item("alpha")? {
            if !alpha_obj.is_none() {
                let alpha_bytes = extract_2d_channel(py, &alpha_obj, depth)?;
                channels.push(PsdChannel {
                    id: -1,
                    data: alpha_bytes,
                });
            }
        }

        // Canales de color ordenados: 0=R, 1=G, 2=B
        channels.push(PsdChannel { id: 0, data: ch_r });
        channels.push(PsdChannel { id: 1, data: ch_g });
        channels.push(PsdChannel { id: 2, data: ch_b });

        // Ordenar canales de menor a mayor (-2, -1, 0, 1, 2) según especificación PSD
        channels.sort_by_key(|c| c.id);

        parsed_layers.push(PsdLayer {
            name,
            top,
            left,
            bottom,
            right,
            blend_mode,
            opacity,
            visible,
            has_mask,
            mask_top: m_top,
            mask_left: m_left,
            mask_bottom: m_bottom,
            mask_right: m_right,
            channels,
        });
    }

    // Clonar buffers o transferir a hilo sin GIL para escritura continua a disco
    let icc_bytes = icc_profile.map(|s| s.to_vec());
    let path_clone = filepath.clone();

    py.allow_threads(move || -> std::io::Result<()> {
        // Calcular tamaño total estimado para decidir PSD v1 vs PSB v2 (límite PSD v1 = 2 GiB / 30 000 px)
        let channels_bytes: u64 = parsed_layers
            .iter()
            .flat_map(|l| l.channels.iter())
            .map(|c| 2u64 + c.data.len() as u64)
            .sum();
        let composite_bytes: u64 =
            2u64 + comp_r.len() as u64 + comp_g.len() as u64 + comp_b.len() as u64;
        let is_psb = path_clone.to_ascii_lowercase().ends_with(".psb")
            || width > 30_000
            || height > 30_000
            || (channels_bytes + composite_bytes) > 1_950_000_000;

        // 4.1 Construir únicamente los registros de cabecera de capa (~KB, sin duplicar canales en RAM)
        let mut records_buf: Vec<u8> = Vec::with_capacity(parsed_layers.len() * 256);
        let layer_count = parsed_layers.len() as i16;
        records_buf.write_all(&layer_count.to_be_bytes())?;

        for layer in &parsed_layers {
            records_buf.write_all(&layer.top.to_be_bytes())?;
            records_buf.write_all(&layer.left.to_be_bytes())?;
            records_buf.write_all(&layer.bottom.to_be_bytes())?;
            records_buf.write_all(&layer.right.to_be_bytes())?;
            records_buf.write_all(&(layer.channels.len() as u16).to_be_bytes())?;

            for ch in &layer.channels {
                records_buf.write_all(&ch.id.to_be_bytes())?;
                let data_len = 2u64 + ch.data.len() as u64; // 2 bytes de compresión + datos
                if is_psb {
                    records_buf.write_all(&data_len.to_be_bytes())?;
                } else {
                    records_buf.write_all(&(data_len as u32).to_be_bytes())?;
                }
            }

            records_buf.write_all(b"8BIM")?;
            records_buf.write_all(&layer.blend_mode)?;
            records_buf.write_all(&[layer.opacity])?;
            records_buf.write_all(&[0u8])?; // clipping = base

            let flags: u8 = if layer.visible { 0x08 } else { 0x0A }; // bit 1: invisible, bit 3: 1
            records_buf.write_all(&[flags])?;
            records_buf.write_all(&[0u8])?; // filler

            // Extra data
            let mut extra = Vec::new();

            // Máscara de capa (20 bytes cuando hay máscara, 0 bytes si no)
            if layer.has_mask {
                extra.write_all(&20u32.to_be_bytes())?;
                extra.write_all(&layer.mask_top.to_be_bytes())?;
                extra.write_all(&layer.mask_left.to_be_bytes())?;
                extra.write_all(&layer.mask_bottom.to_be_bytes())?;
                extra.write_all(&layer.mask_right.to_be_bytes())?;
                extra.write_all(&[0u8])?; // default_color (negro fuera del rect)
                extra.write_all(&[0u8])?; // flags
                extra.write_all(&[0u8, 0u8])?; // padding a 20 bytes
            } else {
                extra.write_all(&0u32.to_be_bytes())?;
            }

            // Blending ranges (0 bytes)
            extra.write_all(&0u32.to_be_bytes())?;

            // Pascal string de nombre (alineado a múltiplos de 4 bytes)
            let name_bytes = layer.name.as_bytes();
            let name_len = name_bytes.len().min(255) as u8;
            extra.write_all(&[name_len])?;
            extra.write_all(&name_bytes[..name_len as usize])?;
            let total_pascal = 1 + name_len as usize;
            let pad_pascal = (4 - (total_pascal % 4)) % 4;
            for _ in 0..pad_pascal {
                extra.write_all(&[0u8])?;
            }

            // Tagged block para Unicode Layer Name ('luni', alineado a múltiplo de 4 bytes)
            let utf16: Vec<u16> = layer.name.encode_utf16().collect();
            let raw_luni_len = 4 + (utf16.len() + 1) * 2;
            let pad_luni = (4 - (raw_luni_len % 4)) % 4;
            let block_data_len = raw_luni_len + pad_luni;
            extra.write_all(b"8BIMluni")?;
            extra.write_all(&(block_data_len as u32).to_be_bytes())?;
            extra.write_all(&((utf16.len() + 1) as u32).to_be_bytes())?;
            for ch_code in &utf16 {
                extra.write_all(&ch_code.to_be_bytes())?;
            }
            extra.write_all(&0u16.to_be_bytes())?; // null-terminator
            for _ in 0..pad_luni {
                extra.write_all(&[0u8])?;
            }

            records_buf.write_all(&(extra.len() as u32).to_be_bytes())?;
            records_buf.write_all(&extra)?;
        }

        let raw_layer_info_len: u64 = records_buf.len() as u64 + channels_bytes;
        let align = if is_psb { 4u64 } else { 2u64 };
        let layer_info_pad = (align - (raw_layer_info_len % align)) % align;
        let layer_info_len: u64 = raw_layer_info_len + layer_info_pad;
        let len_field_bytes: u64 = if is_psb { 8 } else { 4 };
        // Layer Info (len_field + data) + Global Layer Mask Info (4 bytes = 0)
        let section_len: u64 = len_field_bytes + layer_info_len + 4;

        let file = File::create(&path_clone)?;
        let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, file);

        // 1. FILE HEADER (26 bytes)
        writer.write_all(b"8BPS")?;
        let version: u16 = if is_psb { 2 } else { 1 };
        writer.write_all(&version.to_be_bytes())?;
        writer.write_all(&[0u8; 6])?; // reservado
        writer.write_all(&3u16.to_be_bytes())?; // canales = 3
        writer.write_all(&height.to_be_bytes())?;
        writer.write_all(&width.to_be_bytes())?;
        writer.write_all(&depth.to_be_bytes())?;
        writer.write_all(&3u16.to_be_bytes())?; // ColorMode = 3 (RGB)

        // 2. COLOR MODE DATA (4 bytes de longitud = 0)
        writer.write_all(&0u32.to_be_bytes())?;

        // 3. IMAGE RESOURCES
        if let Some(ref icc) = icc_bytes {
            let res_block_len = 4 + 2 + 2 + 4 + icc.len() + (icc.len() % 2);
            writer.write_all(&(res_block_len as u32).to_be_bytes())?;

            writer.write_all(b"8BIM")?;
            writer.write_all(&1039u16.to_be_bytes())?; // ID 1039 = Perfil ICC
            writer.write_all(&[0u8, 0u8])?; // Pascal string vacío + padding par
            writer.write_all(&(icc.len() as u32).to_be_bytes())?;
            writer.write_all(icc)?;
            if icc.len() % 2 != 0 {
                writer.write_all(&[0u8])?;
            }
        } else {
            writer.write_all(&0u32.to_be_bytes())?;
        }

        // 4. LAYER AND MASK INFORMATION (streaming directo a disco sin duplicar RAM)
        if is_psb {
            writer.write_all(&section_len.to_be_bytes())?;
            writer.write_all(&layer_info_len.to_be_bytes())?;
        } else {
            writer.write_all(&(section_len as u32).to_be_bytes())?;
            writer.write_all(&(layer_info_len as u32).to_be_bytes())?;
        }
        writer.write_all(&records_buf)?;
        for layer in &parsed_layers {
            for ch in &layer.channels {
                writer.write_all(&0u16.to_be_bytes())?; // compresión = 0 (raw)
                writer.write_all(&ch.data)?;
            }
        }
        for _ in 0..layer_info_pad {
            writer.write_all(&[0u8])?;
        }
        // Global Layer Mask Info (longitud = 0)
        writer.write_all(&0u32.to_be_bytes())?;

        // 5. MERGED COMPOSITE IMAGE DATA (Vista previa)
        writer.write_all(&0u16.to_be_bytes())?; // compresión = 0 (raw)
        writer.write_all(&comp_r)?;
        writer.write_all(&comp_g)?;
        writer.write_all(&comp_b)?;

        writer.flush()?;
        Ok(())
    })
    .map_err(|e| PyValueError::new_err(format!("Error escribiendo archivo PSD '{}': {}", filepath, e)))?;

    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_and_u16_to_bytes_encode_big_endian_and_clamp() {
        let src = [-0.5f32, 0.0, 0.5, 1.5];
        let b8 = f32_to_bytes(&src, 8);
        assert_eq!(b8, vec![0, 0, 128, 255]);

        let b16 = f32_to_bytes(&src, 16);
        assert_eq!(b16, vec![0, 0, 0, 0, 0x80, 0x00, 0xFF, 0xFF]);

        let u_src = [0u16, 0x1234, 0xFFFF];
        assert_eq!(u16_to_bytes(&u_src, 16), vec![0x00, 0x00, 0x12, 0x34, 0xFF, 0xFF]);
        assert_eq!(u16_to_bytes(&u_src, 8), vec![0x00, 0x12, 0xFF]);
    }
}
