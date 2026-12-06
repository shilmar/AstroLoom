pub mod gpu_context;
pub mod kernels;
pub mod paging;
pub mod prefix_cache;
pub mod vram_pool;

use std::sync::{Arc, Mutex, OnceLock};

use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use gpu_context::GpuContext;
use kernels::{ComputeEngine, LayerComposeSpec, ResidentChainParams};

static GLOBAL_ENGINE: OnceLock<Mutex<Option<Arc<ComputeEngine>>>> = OnceLock::new();

fn get_or_init_engine(
    vram_budget_mb: u64,
    backend_pref: Option<&str>,
) -> Result<Arc<ComputeEngine>, String> {
    let lock = GLOBAL_ENGINE.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock().map_err(|e| format!("WGPU engine mutex poisoned: {e}"))?;
    if let Some(ref eng) = *guard {
        if eng.ensure_healthy().is_ok() {
            if let Some(pref) = backend_pref {
                if eng.ctx.info.backend.eq_ignore_ascii_case(pref) {
                    return Ok(Arc::clone(eng));
                }
            } else {
                return Ok(Arc::clone(eng));
            }
        }
    }
    let budget_bytes = vram_budget_mb.saturating_mul(1024 * 1024);
    let eng = Arc::new(ComputeEngine::new(backend_pref, budget_bytes)?);
    *guard = Some(Arc::clone(&eng));
    Ok(eng)
}

fn get_existing_engine() -> Result<Arc<ComputeEngine>, String> {
    if let Some(lock) = GLOBAL_ENGINE.get() {
        if let Ok(guard) = lock.lock() {
            if let Some(ref eng) = *guard {
                if eng.ensure_healthy().is_ok() {
                    return Ok(Arc::clone(eng));
                }
            }
        }
    }
    get_or_init_engine(1536, None)
}

fn adapter_to_dict<'py>(py: Python<'py>, a: &gpu_context::AdapterSummary) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &a.name)?;
    d.set_item("backend", &a.backend)?;
    d.set_item("device_type", &a.device_type)?;
    d.set_item("vendor", a.vendor)?;
    d.set_item("device_id", a.device_id)?;
    d.set_item("max_storage_buffer_binding_size", a.max_storage_buffer_binding_size)?;
    d.set_item("max_buffer_size", a.max_buffer_size)?;
    d.set_item("max_compute_invocations_per_workgroup", a.max_compute_invocations_per_workgroup)?;
    d.set_item("max_compute_workgroup_size_x", a.max_compute_workgroup_size_x)?;
    d.set_item("max_compute_workgroup_size_y", a.max_compute_workgroup_size_y)?;
    d.set_item("max_compute_workgroups_per_dimension", a.max_compute_workgroups_per_dimension)?;
    Ok(d)
}

#[pyfunction]
pub fn probe_wgpu_adapters_rs<'py>(py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let adapters = GpuContext::enumerate_adapters();
    let mut out = Vec::with_capacity(adapters.len());
    for a in &adapters {
        out.push(adapter_to_dict(py, a)?);
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (vram_budget_mb=1536, backend=None))]
pub fn init_wgpu_rs<'py>(
    py: Python<'py>,
    vram_budget_mb: u64,
    backend: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let eng = get_or_init_engine(vram_budget_mb, backend.as_deref())
        .map_err(PyRuntimeError::new_err)?;
    adapter_to_dict(py, &eng.ctx.info)
}

#[pyfunction]
pub fn wgpu_pool_stats_rs<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let eng = get_existing_engine().map_err(PyRuntimeError::new_err)?;
    let s = eng.pool_stats();
    let d = PyDict::new(py);
    d.set_item("alloc_requests", s.alloc_requests)?;
    d.set_item("pool_hits", s.pool_hits)?;
    d.set_item("pool_misses", s.pool_misses)?;
    d.set_item("evictions", s.evictions)?;
    d.set_item("active_buffers", s.active_buffers)?;
    d.set_item("pooled_buffers", s.pooled_buffers)?;
    d.set_item("active_bytes", s.active_bytes)?;
    d.set_item("pooled_bytes", s.pooled_bytes)?;
    d.set_item("peak_total_bytes", s.peak_total_bytes)?;
    d.set_item("budget_bytes", s.budget_bytes)?;
    Ok(d)
}

#[pyfunction]
pub fn wgpu_clear_pool_rs() -> PyResult<()> {
    if let Some(lock) = GLOBAL_ENGINE.get() {
        if let Ok(guard) = lock.lock() {
            if let Some(ref eng) = *guard {
                eng.clear_pool();
                eng.clear_resident_images();
            }
        }
    }
    Ok(())
}

#[pyfunction]
pub fn wgpu_set_budget_mb_rs(mb: u64) -> PyResult<()> {
    let eng = get_existing_engine().map_err(PyRuntimeError::new_err)?;
    eng.set_vram_budget(mb.saturating_mul(1024 * 1024));
    Ok(())
}

fn copy_view2_flat(view: &numpy::ndarray::ArrayView2<'_, f32>, h: usize, w: usize) -> Vec<f32> {
    if let Some(s) = view.as_slice() {
        s.to_vec()
    } else {
        let mut v = Vec::with_capacity(h * w);
        for y in 0..h {
            for x in 0..w {
                v.push(unsafe { *view.uget((y, x)) });
            }
        }
        v
    }
}

#[pyfunction]
#[pyo3(signature = (
    work_channel,
    psf_kernel,
    iterations=15,
    noise_threshold_sq=0.0,
    bright_star_mask=None,
    deringing_floor=None,
    est_initial=None,
    step_callback=None,
    callback_interval=2
))]
#[allow(clippy::too_many_arguments)]
pub fn richardson_lucy_deconv_wgpu_rs<'py>(
    py: Python<'py>,
    work_channel: PyReadonlyArray2<'py, f32>,
    psf_kernel: PyReadonlyArray2<'py, f32>,
    iterations: usize,
    noise_threshold_sq: f32,
    bright_star_mask: Option<PyReadonlyArray2<'py, f32>>,
    deringing_floor: Option<PyReadonlyArray2<'py, f32>>,
    est_initial: Option<PyReadonlyArray2<'py, f32>>,
    step_callback: Option<PyObject>,
    callback_interval: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let wv = work_channel.as_array();
    let (h, w) = wv.dim();
    if h == 0 || w == 0 {
        return Err(PyValueError::new_err("work_channel must be non-empty"));
    }
    let pv = psf_kernel.as_array();
    let (kh, kw) = pv.dim();
    if kh != kw || kh == 0 || kh % 2 == 0 {
        return Err(PyValueError::new_err("PSF kernel must be non-empty, square, and odd-sized"));
    }

    let eng = get_existing_engine().map_err(PyRuntimeError::new_err)?;
    let sm_view = bright_star_mask.as_ref().map(|m| m.as_array());
    if let Some(ref sm) = sm_view {
        if sm.dim() != (h, w) {
            return Err(PyValueError::new_err("bright_star_mask shape mismatch"));
        }
    }
    let df_view = deringing_floor.as_ref().map(|m| m.as_array());
    if let Some(ref df) = df_view {
        if df.dim() != (h, w) {
            return Err(PyValueError::new_err("deringing_floor shape mismatch"));
        }
    }
    let init_view = est_initial.as_ref().map(|m| m.as_array());
    if let Some(ref iv) = init_view {
        if iv.dim() != (h, w) {
            return Err(PyValueError::new_err("est_initial shape mismatch"));
        }
    }

    let out_vec = py.allow_threads(|| -> PyResult<Vec<f32>> {
        let work_flat = copy_view2_flat(&wv, h, w);
        let psf_flat = copy_view2_flat(&pv, kh, kw);
        let sm_flat = sm_view.as_ref().map(|v| copy_view2_flat(v, h, w));
        let df_flat = df_view.as_ref().map(|v| copy_view2_flat(v, h, w));
        let init_flat = init_view.as_ref().map(|v| copy_view2_flat(v, h, w));

        eng.run_rl_deconv_wgpu(
            &work_flat,
            &psf_flat,
            h,
            w,
            kh,
            iterations,
            noise_threshold_sq,
            sm_flat.as_deref(),
            df_flat.as_deref(),
            init_flat.as_deref(),
            step_callback.as_ref(),
            callback_interval,
            None,
        )
    })?;

    Ok(Array2::from_shape_vec((h, w), out_vec)
        .unwrap()
        .into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (
    work_rgb,
    psf_kernel,
    iterations=15,
    noise_threshold_sq=0.0,
    bright_star_mask_rgb=None,
    deringing_floor_rgb=None,
    step_callback=None,
    callback_interval=2
))]
#[allow(clippy::too_many_arguments)]
pub fn richardson_lucy_deconv_rgb_wgpu_rs<'py>(
    py: Python<'py>,
    work_rgb: PyReadonlyArray3<'py, f32>,
    psf_kernel: PyReadonlyArray2<'py, f32>,
    iterations: usize,
    noise_threshold_sq: f32,
    bright_star_mask_rgb: Option<PyReadonlyArray3<'py, f32>>,
    deringing_floor_rgb: Option<PyReadonlyArray3<'py, f32>>,
    step_callback: Option<PyObject>,
    callback_interval: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let wv = work_rgb.as_array();
    let (h, w, c) = wv.dim();
    if h == 0 || w == 0 || c != 3 {
        return Err(PyValueError::new_err("work_rgb must be non-empty (H, W, 3)"));
    }
    let pv = psf_kernel.as_array();
    let (kh, kw) = pv.dim();
    if kh != kw || kh == 0 || kh % 2 == 0 {
        return Err(PyValueError::new_err("PSF kernel must be non-empty, square, and odd-sized"));
    }

    let eng = get_existing_engine().map_err(PyRuntimeError::new_err)?;
    let sm_view = bright_star_mask_rgb.as_ref().map(|m| m.as_array());
    if let Some(ref sm) = sm_view {
        if sm.dim() != (h, w, 3) {
            return Err(PyValueError::new_err("bright_star_mask_rgb shape mismatch"));
        }
    }
    let df_view = deringing_floor_rgb.as_ref().map(|m| m.as_array());
    if let Some(ref df) = df_view {
        if df.dim() != (h, w, 3) {
            return Err(PyValueError::new_err("deringing_floor_rgb shape mismatch"));
        }
    }

    let out_vec = py.allow_threads(|| -> PyResult<Vec<f32>> {
        let total = h * w;
        let psf_flat = copy_view2_flat(&pv, kh, kw);
        let mut out_interleaved = vec![0.0f32; total * 3];

        for ch in 0..3usize {
            let mut ch_work = Vec::with_capacity(total);
            for y in 0..h {
                for x in 0..w {
                    ch_work.push(unsafe { *wv.uget((y, x, ch)) });
                }
            }
            let ch_sm = sm_view.as_ref().map(|v| {
                let mut buf = Vec::with_capacity(total);
                for y in 0..h {
                    for x in 0..w {
                        buf.push(unsafe { *v.uget((y, x, ch)) });
                    }
                }
                buf
            });
            let ch_df = df_view.as_ref().map(|v| {
                let mut buf = Vec::with_capacity(total);
                for y in 0..h {
                    for x in 0..w {
                        buf.push(unsafe { *v.uget((y, x, ch)) });
                    }
                }
                buf
            });

            let ch_out = eng.run_rl_deconv_wgpu(
                &ch_work,
                &psf_flat,
                h,
                w,
                kh,
                iterations,
                noise_threshold_sq,
                ch_sm.as_deref(),
                ch_df.as_deref(),
                None,
                step_callback.as_ref(),
                callback_interval,
                Some(ch),
            )?;

            for i in 0..total {
                out_interleaved[i * 3 + ch] = ch_out[i];
            }
        }
        Ok(out_interleaved)
    })?;

    Ok(Array3::from_shape_vec((h, w, 3), out_vec)
        .unwrap()
        .into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (img_rgb, fuerza_estructura=0.0, reduccion_fondo=0.0, sky_mask=None, global_pedestal=None, step_scale=1))]
#[allow(clippy::too_many_arguments)]
pub fn atrous_wavelets_enhance_wgpu_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    fuerza_estructura: f32,
    reduccion_fondo: f32,
    sky_mask: Option<PyReadonlyArray2<'py, f32>>,
    global_pedestal: Option<f32>,
    step_scale: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let view = img_rgb.as_array();
    let (h, w, c) = view.dim();
    if h == 0 || w == 0 || c != 3 {
        return Err(PyValueError::new_err("img_rgb must be non-empty (H, W, 3)"));
    }
    let img_slice = view
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("img_rgb must be C-contiguous"))?;
    let eng = get_existing_engine().map_err(PyRuntimeError::new_err)?;
    let mask_view = sky_mask.as_ref().map(|m| m.as_array());
    if let Some(ref mv) = mask_view {
        if mv.dim() != (h, w) {
            return Err(PyValueError::new_err("sky_mask shape mismatch"));
        }
    }
    let mask_owned;
    let mask_slice = match mask_view.as_ref() {
        Some(mv) => {
            if let Some(s) = mv.as_slice() {
                Some(s)
            } else {
                mask_owned = mv.iter().copied().collect::<Vec<f32>>();
                Some(mask_owned.as_slice())
            }
        }
        None => None,
    };

    let out_vec = py
        .allow_threads(|| {
            eng.run_atrous_oneshot(
                img_slice,
                h,
                w,
                c,
                fuerza_estructura,
                reduccion_fondo,
                mask_slice,
                global_pedestal,
                step_scale,
            )
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok(Array3::from_shape_vec((h, w, c), out_vec)
        .unwrap()
        .into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (img_rgb, strength=0.0, color_strength=0.5, masking=0.5, sky_mask=None, is_draft=false, is_full_res=false))]
#[allow(clippy::too_many_arguments)]
pub fn astro_denoise_wgpu_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    strength: f32,
    color_strength: f32,
    masking: f32,
    sky_mask: Option<PyReadonlyArray2<'py, f32>>,
    is_draft: bool,
    is_full_res: bool,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let view = img_rgb.as_array();
    let (h, w, c) = view.dim();
    if h == 0 || w == 0 || c != 3 {
        return Err(PyValueError::new_err("img_rgb must be non-empty (H, W, 3)"));
    }
    let img_slice = view
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("img_rgb must be C-contiguous"))?;
    let eng = get_existing_engine().map_err(PyRuntimeError::new_err)?;
    let mask_view = sky_mask.as_ref().map(|m| m.as_array());
    if let Some(ref mv) = mask_view {
        if mv.dim() != (h, w) {
            return Err(PyValueError::new_err("sky_mask shape mismatch"));
        }
    }
    let mask_owned;
    let mask_slice = match mask_view.as_ref() {
        Some(mv) => {
            if let Some(s) = mv.as_slice() {
                Some(s)
            } else {
                mask_owned = mv.iter().copied().collect::<Vec<f32>>();
                Some(mask_owned.as_slice())
            }
        }
        None => None,
    };

    let out_vec = py
        .allow_threads(|| {
            eng.run_astro_denoise_oneshot(
                img_slice,
                h,
                w,
                c,
                strength,
                color_strength,
                masking,
                mask_slice,
                is_draft,
                is_full_res,
            )
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok(Array3::from_shape_vec((h, w, c), out_vec)
        .unwrap()
        .into_pyarray(py))
}

#[pyclass]
pub struct WgpuSessionRs {
    engine: Arc<ComputeEngine>,
}

#[pymethods]
impl WgpuSessionRs {
    #[new]
    #[pyo3(signature = (vram_budget_mb=1536, backend=None))]
    fn new(vram_budget_mb: u64, backend: Option<String>) -> PyResult<Self> {
        let engine = get_or_init_engine(vram_budget_mb, backend.as_deref())
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self { engine })
    }

    #[pyo3(signature = (img_rgb, sky_mask=None))]
    fn upload_rgb(
        &self,
        img_rgb: PyReadonlyArray3<'_, f32>,
        sky_mask: Option<PyReadonlyArray2<'_, f32>>,
    ) -> PyResult<u64> {
        let view = img_rgb.as_array();
        let (h, w, c) = view.dim();
        if c != 3 {
            return Err(PyValueError::new_err("Expected (H, W, 3) float32 array"));
        }
        let slice = view
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("img_rgb must be C-contiguous"))?;
        let mask_view = sky_mask.as_ref().map(|m| m.as_array());
        let mask_owned;
        let mask_slice = match mask_view.as_ref() {
            Some(mv) => {
                if mv.dim() != (h, w) {
                    return Err(PyValueError::new_err("sky_mask shape mismatch"));
                }
                if let Some(s) = mv.as_slice() {
                    Some(s)
                } else {
                    mask_owned = mv.iter().copied().collect::<Vec<f32>>();
                    Some(mask_owned.as_slice())
                }
            }
            None => None,
        };
        self.engine
            .upload_resident_rgb(slice, h, w, c, mask_slice)
            .map_err(PyRuntimeError::new_err)
    }

    fn release_image(&self, image_id: u64) -> bool {
        self.engine.release_resident_image(image_id)
    }

    fn clear_pool(&self) {
        self.engine.clear_pool();
    }

    fn prefix_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.engine.prefix_stats();
        let d = PyDict::new(py);
        d.set_item("hits", s.hits)?;
        d.set_item("misses", s.misses)?;
        d.set_item("stage0_hits", s.stage0_hits)?;
        d.set_item("stage1_hits", s.stage1_hits)?;
        d.set_item("stage2_hits", s.stage2_hits)?;
        d.set_item("cached_entries", s.cached_entries)?;
        d.set_item("cached_bytes", s.cached_bytes)?;
        d.set_item("evictions", s.evictions)?;
        Ok(d)
    }

    #[pyo3(signature = (
        image_id,
        temp_val=0.0,
        tint_val=0.0,
        scnr_amount=0.0,
        unpurple_amount=0.0,
        sat_sky=1.0,
        sat_gnd=1.0,
        vibrance=0.0,
        black_point=0.0,
        midtone=0.2,
        highlight_protection=0.0,
        clarity_strength=0.0,
        atrous_structure=0.0,
        atrous_step_scale=1,
        preview_max_dim=None,
        gnd_ev=0.0,
        gnd_sh=0.0,
        gnd_bp=0.0,
        use_ghs=false,
        ghs_luma_mode=true,
        ghs_lut=None,
        curve_rgb_lut=None,
        curve_hue_lut=None,
        curve_luma_lut=None,
        contrast_starless=0.0,
        contrast_global=0.0,
        orton_strength=0.0,
        orton_radius=24.0,
        orton_threshold=0.05,
        orton_tint=(1.0, 0.925, 0.775),
        orton_blend_mode=0,
        star_diff_strength=0.0,
        star_diff_radius=16.0,
        star_diff_threshold=0.45,
        star_diff_color=0.5,
        star_diff_mode=1,
        sharp_amount=0.0,
        sharp_radius=1.0,
        sharp_masking=0.0,
        sharp_detail=25.0,
        sharp_scope=0,
        sharp_mask_preview=false,
        atrous_bg=0.0,
        atrous_scope=1,
        clarity_log=0.0,
        texture_log=0.0,
        clarity_log_scope=2,
        fit_scale=1.0,
        ref_min_dim=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run_developer_chain<'py>(
        &self,
        py: Python<'py>,
        image_id: u64,
        temp_val: f32,
        tint_val: f32,
        scnr_amount: f32,
        unpurple_amount: f32,
        sat_sky: f32,
        sat_gnd: f32,
        vibrance: f32,
        black_point: f32,
        midtone: f32,
        highlight_protection: f32,
        clarity_strength: f32,
        atrous_structure: f32,
        atrous_step_scale: usize,
        preview_max_dim: Option<usize>,
        gnd_ev: f32,
        gnd_sh: f32,
        gnd_bp: f32,
        use_ghs: bool,
        ghs_luma_mode: bool,
        ghs_lut: Option<PyReadonlyArray1<'py, f32>>,
        curve_rgb_lut: Option<PyReadonlyArray1<'py, f32>>,
        curve_hue_lut: Option<PyReadonlyArray1<'py, f32>>,
        curve_luma_lut: Option<PyReadonlyArray1<'py, f32>>,
        contrast_starless: f32,
        contrast_global: f32,
        orton_strength: f32,
        orton_radius: f32,
        orton_threshold: f32,
        orton_tint: (f32, f32, f32),
        orton_blend_mode: u32,
        star_diff_strength: f32,
        star_diff_radius: f32,
        star_diff_threshold: f32,
        star_diff_color: f32,
        star_diff_mode: u32,
        sharp_amount: f32,
        sharp_radius: f32,
        sharp_masking: f32,
        sharp_detail: f32,
        sharp_scope: u32,
        sharp_mask_preview: bool,
        atrous_bg: f32,
        atrous_scope: u32,
        clarity_log: f32,
        texture_log: f32,
        clarity_log_scope: u32,
        fit_scale: f32,
        ref_min_dim: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let ghs_vec = match ghs_lut {
            Some(ref a) => Some(a.as_slice()?.to_vec()),
            None => None,
        };
        let crgb_vec = match curve_rgb_lut {
            Some(ref a) => Some(a.as_slice()?.to_vec()),
            None => None,
        };
        let chue_vec = match curve_hue_lut {
            Some(ref a) => Some(a.as_slice()?.to_vec()),
            None => None,
        };
        let clum_vec = match curve_luma_lut {
            Some(ref a) => Some(a.as_slice()?.to_vec()),
            None => None,
        };
        let (out_vec, oh, ow, oc) = py
            .allow_threads(|| {
                let params = ResidentChainParams {
                    temp_val,
                    tint_val,
                    scnr_amount,
                    unpurple_amount,
                    sat_sky,
                    sat_gnd,
                    vibrance,
                    gnd_ev,
                    gnd_sh,
                    gnd_bp,
                    use_ghs,
                    ghs_luma_mode,
                    ghs_lut: ghs_vec.as_deref(),
                    black_point,
                    midtone,
                    highlight_protection,
                    curve_rgb_lut: crgb_vec.as_deref(),
                    curve_hue_lut: chue_vec.as_deref(),
                    curve_luma_lut: clum_vec.as_deref(),
                    contrast_starless,
                    contrast_global,
                    clarity_strength,
                    orton_strength,
                    orton_radius,
                    orton_threshold,
                    orton_tint: [orton_tint.0, orton_tint.1, orton_tint.2],
                    orton_blend_mode,
                    star_diff_strength,
                    star_diff_radius,
                    star_diff_threshold,
                    star_diff_color,
                    star_diff_mode,
                    sharp_amount,
                    sharp_radius,
                    sharp_masking,
                    sharp_detail,
                    sharp_scope,
                    sharp_mask_preview,
                    atrous_structure,
                    atrous_bg,
                    atrous_step_scale,
                    atrous_scope,
                    clarity_log,
                    texture_log,
                    clarity_log_scope,
                    fit_scale,
                    ref_min_dim,
                    preview_max_dim,
                };
                self.engine.run_resident_chain(image_id, &params)
            })
            .map_err(PyRuntimeError::new_err)?;

        Ok(Array3::from_shape_vec((oh, ow, oc), out_vec)
            .unwrap()
            .into_pyarray(py))
    }

    #[pyo3(signature = (
        img_rgb,
        sky_mask=None,
        temp_val=0.0,
        tint_val=0.0,
        scnr_amount=0.0,
        unpurple_amount=0.0,
        sat_sky=1.0,
        sat_gnd=1.0,
        vibrance=0.0,
        black_point=0.0,
        midtone=0.2,
        highlight_protection=0.0,
        clarity_strength=0.0,
        atrous_structure=0.0,
        atrous_step_scale=1,
        gnd_ev=0.0,
        gnd_sh=0.0,
        gnd_bp=0.0,
        use_ghs=false,
        ghs_luma_mode=true,
        ghs_lut=None,
        curve_rgb_lut=None,
        curve_hue_lut=None,
        curve_luma_lut=None,
        contrast_starless=0.0,
        contrast_global=0.0,
        orton_strength=0.0,
        orton_radius=24.0,
        orton_threshold=0.05,
        orton_tint=(1.0, 0.925, 0.775),
        orton_blend_mode=0,
        star_diff_strength=0.0,
        star_diff_radius=16.0,
        star_diff_threshold=0.45,
        star_diff_color=0.5,
        star_diff_mode=1,
        sharp_amount=0.0,
        sharp_radius=1.0,
        sharp_masking=0.0,
        sharp_detail=25.0,
        sharp_scope=0,
        sharp_mask_preview=false,
        atrous_bg=0.0,
        atrous_scope=1,
        clarity_log=0.0,
        texture_log=0.0,
        clarity_log_scope=2,
        fit_scale=1.0,
        ref_min_dim=None,
        chunk_size=1024
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run_chunked_developer_chain<'py>(
        &self,
        py: Python<'py>,
        img_rgb: PyReadonlyArray3<'py, f32>,
        sky_mask: Option<PyReadonlyArray2<'py, f32>>,
        temp_val: f32,
        tint_val: f32,
        scnr_amount: f32,
        unpurple_amount: f32,
        sat_sky: f32,
        sat_gnd: f32,
        vibrance: f32,
        black_point: f32,
        midtone: f32,
        highlight_protection: f32,
        clarity_strength: f32,
        atrous_structure: f32,
        atrous_step_scale: usize,
        gnd_ev: f32,
        gnd_sh: f32,
        gnd_bp: f32,
        use_ghs: bool,
        ghs_luma_mode: bool,
        ghs_lut: Option<PyReadonlyArray1<'py, f32>>,
        curve_rgb_lut: Option<PyReadonlyArray1<'py, f32>>,
        curve_hue_lut: Option<PyReadonlyArray1<'py, f32>>,
        curve_luma_lut: Option<PyReadonlyArray1<'py, f32>>,
        contrast_starless: f32,
        contrast_global: f32,
        orton_strength: f32,
        orton_radius: f32,
        orton_threshold: f32,
        orton_tint: (f32, f32, f32),
        orton_blend_mode: u32,
        star_diff_strength: f32,
        star_diff_radius: f32,
        star_diff_threshold: f32,
        star_diff_color: f32,
        star_diff_mode: u32,
        sharp_amount: f32,
        sharp_radius: f32,
        sharp_masking: f32,
        sharp_detail: f32,
        sharp_scope: u32,
        sharp_mask_preview: bool,
        atrous_bg: f32,
        atrous_scope: u32,
        clarity_log: f32,
        texture_log: f32,
        clarity_log_scope: u32,
        fit_scale: f32,
        ref_min_dim: Option<usize>,
        chunk_size: usize,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let view = img_rgb.as_array();
        let (h, w, c) = view.dim();
        if c != 3 {
            return Err(PyValueError::new_err("Expected (H, W, 3) float32 array"));
        }
        let slice = view
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("img_rgb must be C-contiguous"))?;
        let mask_view = sky_mask.as_ref().map(|m| m.as_array());
        let mask_owned;
        let mask_slice = match mask_view.as_ref() {
            Some(mv) => {
                if mv.dim() != (h, w) {
                    return Err(PyValueError::new_err("sky_mask shape mismatch"));
                }
                if let Some(s) = mv.as_slice() {
                    Some(s)
                } else {
                    mask_owned = mv.iter().copied().collect::<Vec<f32>>();
                    Some(mask_owned.as_slice())
                }
            }
            None => None,
        };
        let ghs_vec = match ghs_lut {
            Some(ref a) => Some(a.as_slice()?.to_vec()),
            None => None,
        };
        let crgb_vec = match curve_rgb_lut {
            Some(ref a) => Some(a.as_slice()?.to_vec()),
            None => None,
        };
        let chue_vec = match curve_hue_lut {
            Some(ref a) => Some(a.as_slice()?.to_vec()),
            None => None,
        };
        let clum_vec = match curve_luma_lut {
            Some(ref a) => Some(a.as_slice()?.to_vec()),
            None => None,
        };

        let (out_vec, _pstats) = py
            .allow_threads(|| {
                let params = ResidentChainParams {
                    temp_val,
                    tint_val,
                    scnr_amount,
                    unpurple_amount,
                    sat_sky,
                    sat_gnd,
                    vibrance,
                    gnd_ev,
                    gnd_sh,
                    gnd_bp,
                    use_ghs,
                    ghs_luma_mode,
                    ghs_lut: ghs_vec.as_deref(),
                    black_point,
                    midtone,
                    highlight_protection,
                    curve_rgb_lut: crgb_vec.as_deref(),
                    curve_hue_lut: chue_vec.as_deref(),
                    curve_luma_lut: clum_vec.as_deref(),
                    contrast_starless,
                    contrast_global,
                    clarity_strength,
                    orton_strength,
                    orton_radius,
                    orton_threshold,
                    orton_tint: [orton_tint.0, orton_tint.1, orton_tint.2],
                    orton_blend_mode,
                    star_diff_strength,
                    star_diff_radius,
                    star_diff_threshold,
                    star_diff_color,
                    star_diff_mode,
                    sharp_amount,
                    sharp_radius,
                    sharp_masking,
                    sharp_detail,
                    sharp_scope,
                    sharp_mask_preview,
                    atrous_structure,
                    atrous_bg,
                    atrous_step_scale,
                    atrous_scope,
                    clarity_log,
                    texture_log,
                    clarity_log_scope,
                    fit_scale,
                    ref_min_dim,
                    preview_max_dim: None,
                };
                self.engine
                    .run_chunked_chain(slice, mask_slice, h, w, &params, chunk_size)
            })
            .map_err(PyRuntimeError::new_err)?;

        Ok(Array3::from_shape_vec((h, w, 3), out_vec)
            .unwrap()
            .into_pyarray(py))
    }

    fn compose_layers_gpu<'py>(
        &self,
        py: Python<'py>,
        base_rgb: PyReadonlyArray3<'py, f32>,
        layers: &Bound<'py, PyList>,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let view = base_rgb.as_array();
        let (h, w, c) = view.dim();
        if c != 3 {
            return Err(PyValueError::new_err("Expected (H, W, 3) float32 array"));
        }
        let base_slice = view
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("base_rgb must be C-contiguous"))?;

        let mut specs: Vec<LayerComposeSpec> = Vec::with_capacity(layers.len());
        for item in layers.iter() {
            let d = item.downcast::<PyDict>()?;
            let get_f32 = |k: &str, def: f32| -> PyResult<f32> {
                match d.get_item(k)? {
                    Some(v) if !v.is_none() => v.extract::<f32>(),
                    _ => Ok(def),
                }
            };
            let mode_str: String = match d.get_item("blend_mode")? {
                Some(v) if !v.is_none() => v.extract::<String>()?,
                _ => "normal".to_string(),
            };
            let blend_mode = match mode_str.to_ascii_lowercase().as_str() {
                "screen" => 1u32,
                "luminosity" => 2u32,
                "soft_light" => 3u32,
                "overlay" => 4u32,
                "multiply" => 5u32,
                _ => 0u32,
            };
            let top_rgb: Option<Vec<f32>> = match d.get_item("top_rgb")? {
                Some(v) if !v.is_none() => {
                    let arr: PyReadonlyArray3<'py, f32> = v.extract()?;
                    let av = arr.as_array();
                    if av.dim() != (h, w, 3) {
                        return Err(PyValueError::new_err("top_rgb shape mismatch"));
                    }
                    Some(av.iter().copied().collect())
                }
                _ => None,
            };
            let mask_2d: Option<Vec<f32>> = match d.get_item("mask")? {
                Some(v) if !v.is_none() => {
                    let arr: PyReadonlyArray2<'py, f32> = v.extract()?;
                    let av = arr.as_array();
                    if av.dim() != (h, w) {
                        return Err(PyValueError::new_err("mask shape mismatch"));
                    }
                    Some(av.iter().copied().collect())
                }
                _ => None,
            };
            let curve_lut: Option<Vec<f32>> = match d.get_item("curve_lut")? {
                Some(v) if !v.is_none() => {
                    let arr: PyReadonlyArray1<'py, f32> = v.extract()?;
                    Some(arr.as_slice()?.to_vec())
                }
                _ => None,
            };
            let blend_if: Option<[f32; 9]> = match d.get_item("blend_if")? {
                Some(v) if !v.is_none() => Some(v.extract::<[f32; 9]>()?),
                _ => None,
            };
            specs.push(LayerComposeSpec {
                top_rgb,
                mask_2d,
                curve_lut,
                blend_mode,
                opacity: get_f32("opacity", 1.0)?,
                exposure: get_f32("exposure", 0.0)?,
                shadows: get_f32("shadows", 0.0)?,
                highlights: get_f32("highlights", 0.0)?,
                saturation: get_f32("saturation", 1.0)?,
                vibrance: get_f32("vibrance", 0.0)?,
                temp: get_f32("temp", 0.0)?,
                tint: get_f32("tint", 0.0)?,
                blend_if,
            });
        }

        let out_vec = py
            .allow_threads(|| self.engine.compose_layers_gpu(base_slice, h, w, &specs))
            .map_err(PyRuntimeError::new_err)?;
        Ok(Array3::from_shape_vec((h, w, 3), out_vec)
            .unwrap()
            .into_pyarray(py))
    }

    #[pyo3(signature = (
        padded_rgb,
        padded_mask=None,
        ox1=0,
        oy1=0,
        out_h=512,
        out_w=512,
        temp_val=0.0,
        tint_val=0.0,
        scnr_amount=0.0,
        unpurple_amount=0.0,
        sat_sky=1.0,
        sat_gnd=1.0,
        vibrance=0.0,
        black_point=0.0,
        midtone=0.2,
        highlight_protection=0.0,
        clarity_strength=0.0,
        atrous_structure=0.0,
        atrous_step_scale=1,
        gnd_ev=0.0,
        gnd_sh=0.0,
        gnd_bp=0.0,
        use_ghs=false,
        ghs_luma_mode=true,
        ghs_lut=None,
        curve_rgb_lut=None,
        curve_hue_lut=None,
        curve_luma_lut=None,
        contrast_starless=0.0,
        contrast_global=0.0,
        orton_strength=0.0,
        orton_radius=24.0,
        orton_threshold=0.05,
        orton_tint=(1.0, 0.925, 0.775),
        orton_blend_mode=0,
        star_diff_strength=0.0,
        star_diff_radius=16.0,
        star_diff_threshold=0.45,
        star_diff_color=0.5,
        star_diff_mode=1,
        sharp_amount=0.0,
        sharp_radius=1.0,
        sharp_masking=0.0,
        sharp_detail=25.0,
        sharp_scope=0,
        sharp_mask_preview=false,
        atrous_bg=0.0,
        atrous_scope=1,
        clarity_log=0.0,
        texture_log=0.0,
        clarity_log_scope=2,
        fit_scale=1.0,
        ref_min_dim=None,
        global_sky_median=None,
        global_ond_pedestal=None,
        global_edge_p99=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn render_tile_u8<'py>(
        &self,
        py: Python<'py>,
        padded_rgb: PyReadonlyArray3<'py, f32>,
        padded_mask: Option<PyReadonlyArray2<'py, f32>>,
        ox1: usize,
        oy1: usize,
        out_h: usize,
        out_w: usize,
        temp_val: f32,
        tint_val: f32,
        scnr_amount: f32,
        unpurple_amount: f32,
        sat_sky: f32,
        sat_gnd: f32,
        vibrance: f32,
        black_point: f32,
        midtone: f32,
        highlight_protection: f32,
        clarity_strength: f32,
        atrous_structure: f32,
        atrous_step_scale: usize,
        gnd_ev: f32,
        gnd_sh: f32,
        gnd_bp: f32,
        use_ghs: bool,
        ghs_luma_mode: bool,
        ghs_lut: Option<PyReadonlyArray1<'py, f32>>,
        curve_rgb_lut: Option<PyReadonlyArray1<'py, f32>>,
        curve_hue_lut: Option<PyReadonlyArray1<'py, f32>>,
        curve_luma_lut: Option<PyReadonlyArray1<'py, f32>>,
        contrast_starless: f32,
        contrast_global: f32,
        orton_strength: f32,
        orton_radius: f32,
        orton_threshold: f32,
        orton_tint: (f32, f32, f32),
        orton_blend_mode: u32,
        star_diff_strength: f32,
        star_diff_radius: f32,
        star_diff_threshold: f32,
        star_diff_color: f32,
        star_diff_mode: u32,
        sharp_amount: f32,
        sharp_radius: f32,
        sharp_masking: f32,
        sharp_detail: f32,
        sharp_scope: u32,
        sharp_mask_preview: bool,
        atrous_bg: f32,
        atrous_scope: u32,
        clarity_log: f32,
        texture_log: f32,
        clarity_log_scope: u32,
        fit_scale: f32,
        ref_min_dim: Option<usize>,
        global_sky_median: Option<f32>,
        global_ond_pedestal: Option<f32>,
        global_edge_p99: Option<f32>,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let view = padded_rgb.as_array();
        let (ph, pw, c) = view.dim();
        if c != 3 || ox1 + out_w > pw || oy1 + out_h > ph {
            return Err(PyValueError::new_err("Invalid tile dimensions or crop bounds"));
        }
        let slice = view
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("padded_rgb must be C-contiguous"))?;
        let mask_view = padded_mask.as_ref().map(|m| m.as_array());
        let mask_owned;
        let mask_slice = match mask_view.as_ref() {
            Some(mv) => {
                if mv.dim() != (ph, pw) {
                    return Err(PyValueError::new_err("padded_mask shape mismatch"));
                }
                if let Some(s) = mv.as_slice() {
                    Some(s)
                } else {
                    mask_owned = mv.iter().copied().collect::<Vec<f32>>();
                    Some(mask_owned.as_slice())
                }
            }
            None => None,
        };
        let ghs_vec = match ghs_lut {
            Some(ref a) => Some(a.as_slice()?.to_vec()),
            None => None,
        };
        let crgb_vec = match curve_rgb_lut {
            Some(ref a) => Some(a.as_slice()?.to_vec()),
            None => None,
        };
        let chue_vec = match curve_hue_lut {
            Some(ref a) => Some(a.as_slice()?.to_vec()),
            None => None,
        };
        let clum_vec = match curve_luma_lut {
            Some(ref a) => Some(a.as_slice()?.to_vec()),
            None => None,
        };

        let out_u8 = py
            .allow_threads(|| {
                let params = ResidentChainParams {
                    temp_val,
                    tint_val,
                    scnr_amount,
                    unpurple_amount,
                    sat_sky,
                    sat_gnd,
                    vibrance,
                    gnd_ev,
                    gnd_sh,
                    gnd_bp,
                    use_ghs,
                    ghs_luma_mode,
                    ghs_lut: ghs_vec.as_deref(),
                    black_point,
                    midtone,
                    highlight_protection,
                    curve_rgb_lut: crgb_vec.as_deref(),
                    curve_hue_lut: chue_vec.as_deref(),
                    curve_luma_lut: clum_vec.as_deref(),
                    contrast_starless,
                    contrast_global,
                    clarity_strength,
                    orton_strength,
                    orton_radius,
                    orton_threshold,
                    orton_tint: [orton_tint.0, orton_tint.1, orton_tint.2],
                    orton_blend_mode,
                    star_diff_strength,
                    star_diff_radius,
                    star_diff_threshold,
                    star_diff_color,
                    star_diff_mode,
                    sharp_amount,
                    sharp_radius,
                    sharp_masking,
                    sharp_detail,
                    sharp_scope,
                    sharp_mask_preview,
                    atrous_structure,
                    atrous_bg,
                    atrous_step_scale,
                    atrous_scope,
                    clarity_log,
                    texture_log,
                    clarity_log_scope,
                    fit_scale,
                    ref_min_dim,
                    preview_max_dim: None,
                };
                self.engine.render_tile_u8(
                    slice,
                    mask_slice,
                    ph,
                    pw,
                    ox1,
                    oy1,
                    out_h,
                    out_w,
                    &params,
                    global_sky_median,
                    global_ond_pedestal,
                    global_edge_p99,
                )
            })
            .map_err(PyRuntimeError::new_err)?;

        Ok(Array3::from_shape_vec((out_h, out_w, 3), out_u8)
            .unwrap()
            .into_pyarray(py))
    }
}
