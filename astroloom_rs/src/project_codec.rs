// astroloom_rs/src/project_codec.rs
/*
Módulo de serialización y deserialización paralela de proyectos .devloom (Fase 14).
Permite empaquetar y desempaquetar el manifiesto JSON, máscaras 16-bit y capas
StarNet / Base en paralelo utilizando todos los núcleos del procesador con Rayon,
PNG 16-bit nativo y contenedor ZIP estándar.
*/
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Write};

use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use png::{BitDepth, ColorType, Decoder, Encoder};

/// Estructura intermedia que almacena los datos decodificados de una imagen.
pub struct DecodedImage {
    pub name: String,
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<f32>,
}

/// Codifica un slice de float32 normalizado [0.0, 1.0] a formato PNG de 16 bits en memoria.
pub fn encode_png_16bit(
    data: &[f32],
    width: u32,
    height: u32,
    channels: usize,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut encoder = Encoder::new(&mut out, width, height);
    match channels {
        1 => {
            encoder.set_color(ColorType::Grayscale);
        }
        3 => {
            encoder.set_color(ColorType::Rgb);
        }
        4 => {
            encoder.set_color(ColorType::Rgba);
        }
        _ => return Err(format!("Número de canales no soportado para PNG: {}", channels)),
    }
    encoder.set_depth(BitDepth::Sixteen);
    // Compresión rápida optimizada para interfaz interactiva
    encoder.set_compression(png::Compression::Fast);

    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("Error en cabecera PNG: {}", e))?;

    let num_samples = width as usize * height as usize * channels;
    if data.len() < num_samples {
        return Err(format!(
            "Búfer de datos insuficiente: esperados {}, obtenidos {}",
            num_samples,
            data.len()
        ));
    }

    // Streaming por bloques de filas para evitar reservar ~137 MB contiguos por imagen en 24 MP
    let samples_per_row = width as usize * channels;
    let chunk_rows = 64usize.min(height as usize).max(1);
    let mut chunk_bytes = vec![0u8; chunk_rows * samples_per_row * 2];
    let mut stream = writer
        .stream_writer()
        .map_err(|e| format!("Error abriendo stream PNG: {}", e))?;

    for row_start in (0..height as usize).step_by(chunk_rows) {
        let rows = (height as usize - row_start).min(chunk_rows);
        let sample_start = row_start * samples_per_row;
        let sample_count = rows * samples_per_row;
        let byte_len = sample_count * 2;
        for (i, &val) in data[sample_start..sample_start + sample_count].iter().enumerate() {
            let u = (val.clamp(0.0, 1.0) * 65535.0).round() as u16;
            let be = u.to_be_bytes();
            chunk_bytes[i * 2] = be[0];
            chunk_bytes[i * 2 + 1] = be[1];
        }
        stream
            .write_all(&chunk_bytes[..byte_len])
            .map_err(|e| format!("Error escribiendo datos PNG: {}", e))?;
    }
    stream
        .finish()
        .map_err(|e| format!("Error finalizando stream PNG: {}", e))?;
    drop(writer);
    Ok(out)
}

/// Decodifica un flujo binario PNG a float32 normalizado en [0.0, 1.0].
pub fn decode_png_to_f32(raw_png: &[u8]) -> Result<(usize, usize, usize, Vec<f32>), String> {
    let decoder = Decoder::new(Cursor::new(raw_png));
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("Error leyendo información de PNG: {}", e))?;

    let (width, height, bit_depth, color_type) = {
        let info = reader.info();
        (info.width as usize, info.height as usize, info.bit_depth, info.color_type)
    };

    let channels = match color_type {
        ColorType::Grayscale => 1,
        ColorType::GrayscaleAlpha => 2,
        ColorType::Rgb => 3,
        ColorType::Rgba => 4,
        ColorType::Indexed => return Err("PNG indexado no soportado".to_string()),
    };

    match bit_depth {
        BitDepth::Sixteen | BitDepth::Eight => {}
        _ => return Err(format!("Profundidad de bits no soportada: {:?}", bit_depth)),
    }

    let total_samples = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(channels))
        .ok_or_else(|| "Overflow en dimensiones de PNG".to_string())?;
    const MAX_DEVLOOM_IMAGE_SAMPLES: usize = 512 * 1024 * 1024;
    if total_samples > MAX_DEVLOOM_IMAGE_SAMPLES {
        return Err(format!(
            "PNG excede el límite seguro de muestras ({} > {})",
            total_samples, MAX_DEVLOOM_IMAGE_SAMPLES
        ));
    }
    let mut f32_out = Vec::with_capacity(total_samples);

    // Decodificar fila a fila para no duplicar en memoria todo el frame u16 descomprimido
    while let Some(row) = reader
        .next_row()
        .map_err(|e| format!("Error decodificando fila PNG: {}", e))?
    {
        let row_bytes = row.data();
        match bit_depth {
            BitDepth::Sixteen => {
                for chunk in row_bytes.chunks_exact(2) {
                    let sample = u16::from_be_bytes([chunk[0], chunk[1]]);
                    f32_out.push(sample as f32 / 65535.0);
                }
            }
            BitDepth::Eight => {
                for &b in row_bytes {
                    f32_out.push(b as f32 / 255.0);
                }
            }
            _ => unreachable!(),
        }
    }

    if f32_out.len() > total_samples {
        f32_out.truncate(total_samples);
    }

    Ok((width, height, channels, f32_out))
}

const DEVLOOM_CODEC_BATCH: usize = 2;

/// Guarda un archivo .devloom completo en paralelo.
///
/// Comprime todas las imágenes y máscaras en paralelo usando Rayon y las escribe
/// dentro del contenedor ZIP junto con el manifiesto project.json.
#[pyfunction]
pub fn write_devloom_project_rs<'py>(
    py: Python<'py>,
    file_path: &str,
    manifest_json: &str,
    images: Vec<(String, PyReadonlyArrayDyn<'py, f32>)>,
) -> PyResult<bool> {
    enum TaskData<'a> {
        Borrowed(&'a [f32]),
        Owned(Vec<f32>),
    }
    impl<'a> TaskData<'a> {
        fn as_slice(&self) -> &[f32] {
            match self {
                TaskData::Borrowed(s) => s,
                TaskData::Owned(v) => v.as_slice(),
            }
        }
    }

    struct PendingTask<'a> {
        name: String,
        width: u32,
        height: u32,
        channels: usize,
        data: TaskData<'a>,
    }

    // Validar formas antes de abrir/crear el archivo de proyecto
    for (name, arr) in &images {
        let shape = arr.shape();
        if shape.len() != 2 && shape.len() != 3 {
            return Err(PyValueError::new_err(format!(
                "Dimensión de array no soportada para '{}': {:?}",
                name, shape
            )));
        }
    }

    // 1. Abrir contenedor ZIP temporal y escribir project.json (escritura atómica sin GIL)
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_path = format!("{}.tmp.{}.{}", file_path, std::process::id(), seq);
    let mut zip = py.allow_threads(|| -> PyResult<ZipWriter<BufWriter<File>>> {
        let file = File::create(&tmp_path).map_err(|e| {
            PyIOError::new_err(format!(
                "No se pudo crear el archivo temporal '{}': {}",
                tmp_path, e
            ))
        })?;
        let mut zip = ZipWriter::new(BufWriter::new(file));

        let deflated_opts =
            SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        zip.start_file("project.json", deflated_opts)
            .map_err(|e| PyRuntimeError::new_err(format!("Error en ZIP project.json: {}", e)))?;
        zip.write_all(manifest_json.as_bytes())
            .map_err(|e| PyIOError::new_err(format!("Error escribiendo project.json: {}", e)))?;
        Ok(zip)
    })?;

    let write_res: PyResult<()> = (|| {
        let stored_opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);

        // 2. Codificar y escribir en lotes acotados (DEVLOOM_CODEC_BATCH) sin GIL
        for batch in images.chunks(DEVLOOM_CODEC_BATCH) {
            let mut tasks = Vec::with_capacity(batch.len());
            for (name, arr) in batch {
                let shape = arr.shape();
                let (height, width, channels) = if shape.len() == 2 {
                    (shape[0], shape[1], 1)
                } else {
                    (shape[0], shape[1], shape[2])
                };
                let data = match arr.as_slice() {
                    Ok(s) => TaskData::Borrowed(s),
                    Err(_) => {
                        let arr_view = arr.as_array();
                        TaskData::Owned(py.allow_threads(|| arr_view.iter().copied().collect()))
                    }
                };
                tasks.push(PendingTask {
                    name: name.clone(),
                    width: width as u32,
                    height: height as u32,
                    channels,
                    data,
                });
            }

            py.allow_threads(|| -> PyResult<()> {
                let encoded_images = tasks
                    .into_par_iter()
                    .map(|t| {
                        let png_bytes =
                            encode_png_16bit(t.data.as_slice(), t.width, t.height, t.channels)?;
                        Ok((t.name, png_bytes))
                    })
                    .collect::<Result<Vec<(String, Vec<u8>)>, String>>()
                    .map_err(PyRuntimeError::new_err)?;
                for (name, png_bytes) in encoded_images {
                    zip.start_file(name.as_str(), stored_opts).map_err(|e| {
                        PyRuntimeError::new_err(format!("Error en ZIP entrada '{}': {}", name, e))
                    })?;
                    zip.write_all(&png_bytes).map_err(|e| {
                        PyIOError::new_err(format!("Error escribiendo PNG '{}': {}", name, e))
                    })?;
                }
                Ok(())
            })?;
        }

        py.allow_threads(|| {
            zip.finish().map_err(|e| {
                PyRuntimeError::new_err(format!("Error finalizando contenedor ZIP: {}", e))
            })
        })?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    py.allow_threads(|| std::fs::rename(&tmp_path, file_path)).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        PyIOError::new_err(format!(
            "No se pudo mover el proyecto final a '{}': {}",
            file_path, e
        ))
    })?;

    Ok(true)
}

/// Lee y decodifica un proyecto .devloom en paralelo.
///
/// Extrae project.json y decodifica todas las imágenes/máscaras PNG de 16 bits
/// en paralelo usando Rayon, devolviendo el texto del manifiesto y un diccionario
/// con las matrices numpy correspondientes.
#[pyfunction]
pub fn read_devloom_project_rs<'py>(
    py: Python<'py>,
    file_path: &str,
) -> PyResult<(String, Bound<'py, PyDict>)> {
    const MAX_DEVLOOM_JSON_BYTES: usize = 64 * 1024 * 1024;
    const MAX_DEVLOOM_PNG_BYTES: usize = 512 * 1024 * 1024;
    let (mut archive, manifest_json, png_indices) = py.allow_threads(|| -> PyResult<_> {
        let file = File::open(file_path).map_err(|e| {
            PyIOError::new_err(format!(
                "No se pudo abrir el archivo de proyecto '{}': {}",
                file_path, e
            ))
        })?;

        let mut archive = ZipArchive::new(BufReader::new(file))
            .map_err(|e| PyRuntimeError::new_err(format!("Error abriendo archivo ZIP: {}", e)))?;

        // 1. Leer project.json (acotado contra zip bombs)
        let mut manifest_json = String::new();
        {
            let json_file = archive.by_name("project.json").map_err(|_| {
                PyValueError::new_err(
                    "El archivo no es un contenedor .devloom válido (falta project.json)",
                )
            })?;
            if json_file.size() > MAX_DEVLOOM_JSON_BYTES as u64 {
                return Err(PyValueError::new_err(
                    "project.json excede el tamaño máximo permitido (64 MiB)",
                ));
            }
            json_file
                .take((MAX_DEVLOOM_JSON_BYTES + 1) as u64)
                .read_to_string(&mut manifest_json)
                .map_err(|e| PyIOError::new_err(format!("Error leyendo project.json: {}", e)))?;
            if manifest_json.len() > MAX_DEVLOOM_JSON_BYTES {
                return Err(PyValueError::new_err(
                    "project.json excede el tamaño máximo permitido (64 MiB)",
                ));
            }
        }

        // 2. Localizar entradas .png sin cargarlas todas simultáneamente en memoria
        let mut png_indices: Vec<usize> = Vec::new();
        for i in 0..archive.len() {
            let entry = archive.by_index(i).map_err(|e| {
                PyRuntimeError::new_err(format!("Error accediendo a entrada ZIP {}: {}", i, e))
            })?;
            if entry.name().map(|n| n.ends_with(".png")).unwrap_or(false) {
                png_indices.push(i);
            }
        }
        Ok((archive, manifest_json, png_indices))
    })?;

    // 3. Extraer, decodificar en paralelo y pasar a Python en lotes acotados sin GIL durante I/O + PNG
    let dict = PyDict::new(py);
    for idx_batch in png_indices.chunks(DEVLOOM_CODEC_BATCH) {
        let decoded_images = py.allow_threads(|| -> PyResult<Vec<DecodedImage>> {
            let mut raw_pngs: Vec<(String, Vec<u8>)> = Vec::with_capacity(idx_batch.len());
            for &i in idx_batch {
                let entry = archive.by_index(i).map_err(|e| {
                    PyRuntimeError::new_err(format!("Error accediendo a entrada ZIP {}: {}", i, e))
                })?;
                let entry_name = entry.name().map_err(|e| {
                    PyRuntimeError::new_err(format!("Error leyendo nombre de entrada: {}", e))
                })?;
                let name = entry_name.to_string();
                let declared = entry.size();
                if declared > MAX_DEVLOOM_PNG_BYTES as u64 {
                    return Err(PyValueError::new_err(format!(
                        "Entrada '{}' excede tamaño máximo permitido (512 MiB)",
                        name
                    )));
                }
                let mut buf = Vec::with_capacity((declared as usize).min(64 * 1024 * 1024));
                entry
                    .take((MAX_DEVLOOM_PNG_BYTES + 1) as u64)
                    .read_to_end(&mut buf)
                    .map_err(|e| PyIOError::new_err(format!("Error leyendo entrada '{}': {}", name, e)))?;
                if buf.len() > MAX_DEVLOOM_PNG_BYTES {
                    return Err(PyValueError::new_err(format!(
                        "Entrada '{}' excede tamaño máximo descomprimido (512 MiB)",
                        name
                    )));
                }
                raw_pngs.push((name, buf));
            }

            raw_pngs
                .into_par_iter()
                .map(|(name, raw_bytes)| {
                    let (width, height, channels, data) = decode_png_to_f32(&raw_bytes)?;
                    Ok(DecodedImage {
                        name,
                        width,
                        height,
                        channels,
                        data,
                    })
                })
                .collect::<Result<Vec<DecodedImage>, String>>()
                .map_err(PyRuntimeError::new_err)
        })?;
        for img in decoded_images {
            let shape = if img.channels == 1 {
                vec![img.height, img.width]
            } else {
                vec![img.height, img.width, img.channels]
            };

            let arr = ArrayD::from_shape_vec(IxDyn(&shape), img.data).map_err(|e| {
                PyRuntimeError::new_err(format!(
                    "Error convirtiendo array para '{}': {:?}",
                    img.name, e
                ))
            })?;

            let py_arr = arr.into_pyarray(py);
            dict.set_item(img.name, py_arr)?;
        }
    }

    Ok((manifest_json, dict))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_16bit_roundtrip_preserves_dimensions_and_values() {
        let src = vec![0.0f32, 0.25, 0.5, 0.75, 1.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.9];
        let encoded = encode_png_16bit(&src, 2, 2, 3).expect("encode png");
        let (w, h, c, decoded) = decode_png_to_f32(&encoded).expect("decode png");
        assert_eq!((w, h, c), (2, 2, 3));
        assert_eq!(decoded.len(), src.len());
        for (a, b) in src.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-4, "mismatch: {} vs {}", a, b);
        }
    }

    #[test]
    fn decode_png_rejects_corrupted_bytes() {
        assert!(decode_png_to_f32(b"not a png").is_err());
    }
}
