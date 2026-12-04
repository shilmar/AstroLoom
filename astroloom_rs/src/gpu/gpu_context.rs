use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use wgpu::{Adapter, Backends, Backend, Device, DeviceType, Instance, Limits, Queue};

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

pub fn block_on<F: Future>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = std::pin::pin!(fut);
    loop {
        match Pin::as_mut(&mut fut).poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => thread::park(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct AdapterSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor: u32,
    pub device_id: u32,
    pub max_storage_buffer_binding_size: u32,
    pub max_buffer_size: u64,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroup_size_y: u32,
    pub max_compute_workgroups_per_dimension: u32,
}

pub struct GpuContext {
    pub instance: Instance,
    pub adapter: Adapter,
    pub device: Arc<Device>,
    pub queue: Queue,
    pub info: AdapterSummary,
    pub limits: Limits,
    pub device_faulted: Arc<AtomicBool>,
}

fn score_adapter(adapter: &Adapter) -> i32 {
    let info = adapter.get_info();
    let type_score = match info.device_type {
        DeviceType::DiscreteGpu => 1000,
        DeviceType::IntegratedGpu => 500,
        DeviceType::VirtualGpu => 100,
        DeviceType::Other => 50,
        DeviceType::Cpu => -10000,
    };
    let backend_score = match info.backend {
        Backend::Vulkan => 100,
        Backend::Metal => 100,
        Backend::Dx12 => 50,
        _ => 0,
    };
    type_score + backend_score
}

impl GpuContext {
    pub fn new(backend_pref: Option<&str>) -> Result<Self, String> {
        let backends = match backend_pref.map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("vulkan") => Backends::VULKAN,
            Some("dx12") => Backends::DX12,
            Some("metal") => Backends::METAL,
            _ => Backends::VULKAN | Backends::DX12 | Backends::METAL,
        };

        let instance = Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        // Enumerate and pick best hardware adapter (DiscreteGpu + Vulkan/Metal preferred; reject CPU fallback)
        let mut candidates: Vec<(i32, Adapter)> = instance
            .enumerate_adapters(backends)
            .into_iter()
            .filter(|a| a.get_info().device_type != DeviceType::Cpu)
            .map(|a| (score_adapter(&a), a))
            .collect();
        candidates.sort_by(|a, b| b.0.cmp(&a.0));

        let adapter = if let Some((_, best)) = candidates.into_iter().next() {
            best
        } else {
            block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
            .ok_or_else(|| format!("No compatible wgpu hardware adapter found for {:?}", backends))?
        };

        let raw_info = adapter.get_info();
        if raw_info.device_type == DeviceType::Cpu {
            return Err(format!("Only software CPU wgpu adapter found ({})", raw_info.name));
        }
        let adapter_limits = adapter.limits();

        let mut req_limits = Limits::default();
        req_limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
        req_limits.max_buffer_size = adapter_limits.max_buffer_size;
        req_limits.max_compute_workgroup_storage_size =
            adapter_limits.max_compute_workgroup_storage_size;
        req_limits.max_compute_invocations_per_workgroup =
            adapter_limits.max_compute_invocations_per_workgroup;
        req_limits.max_compute_workgroup_size_x = adapter_limits.max_compute_workgroup_size_x;
        req_limits.max_compute_workgroup_size_y = adapter_limits.max_compute_workgroup_size_y;
        req_limits.max_compute_workgroups_per_dimension =
            adapter_limits.max_compute_workgroups_per_dimension;

        let (device, queue) = block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("astroloom_wgpu"),
                required_features: wgpu::Features::empty(),
                required_limits: req_limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("Failed to create wgpu device: {e:?}"))?;

        let faulted = Arc::new(AtomicBool::new(false));
        let faulted_cb = Arc::clone(&faulted);
        device.on_uncaptured_error(Box::new(move |err| {
            eprintln!("[astroloom_wgpu uncaptured error] {err:?}");
            faulted_cb.store(true, Ordering::Release);
        }));

        let summary = AdapterSummary {
            name: raw_info.name,
            backend: format!("{:?}", raw_info.backend),
            device_type: format!("{:?}", raw_info.device_type),
            vendor: raw_info.vendor,
            device_id: raw_info.device,
            max_storage_buffer_binding_size: req_limits.max_storage_buffer_binding_size,
            max_buffer_size: req_limits.max_buffer_size,
            max_compute_invocations_per_workgroup: req_limits.max_compute_invocations_per_workgroup,
            max_compute_workgroup_size_x: req_limits.max_compute_workgroup_size_x,
            max_compute_workgroup_size_y: req_limits.max_compute_workgroup_size_y,
            max_compute_workgroups_per_dimension: req_limits.max_compute_workgroups_per_dimension,
        };

        Ok(Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue,
            info: summary,
            limits: req_limits,
            device_faulted: faulted,
        })
    }

    pub fn enumerate_adapters() -> Vec<AdapterSummary> {
        let instance = Instance::new(wgpu::InstanceDescriptor {
            backends: Backends::VULKAN | Backends::DX12 | Backends::METAL,
            ..Default::default()
        });
        instance
            .enumerate_adapters(Backends::VULKAN | Backends::DX12 | Backends::METAL)
            .into_iter()
            .map(|a| {
                let raw = a.get_info();
                let lim = a.limits();
                AdapterSummary {
                    name: raw.name,
                    backend: format!("{:?}", raw.backend),
                    device_type: format!("{:?}", raw.device_type),
                    vendor: raw.vendor,
                    device_id: raw.device,
                    max_storage_buffer_binding_size: lim.max_storage_buffer_binding_size,
                    max_buffer_size: lim.max_buffer_size,
                    max_compute_invocations_per_workgroup: lim.max_compute_invocations_per_workgroup,
                    max_compute_workgroup_size_x: lim.max_compute_workgroup_size_x,
                    max_compute_workgroup_size_y: lim.max_compute_workgroup_size_y,
                    max_compute_workgroups_per_dimension: lim.max_compute_workgroups_per_dimension,
                }
            })
            .collect()
    }
}

static GLOBAL_CTX: OnceLock<Mutex<Option<Arc<GpuContext>>>> = OnceLock::new();

pub fn get_cached_context() -> Option<Arc<GpuContext>> {
    GLOBAL_CTX
        .get()
        .and_then(|m| m.lock().ok())
        .and_then(|g| g.clone())
}

pub fn reset_cached_context() {
    if let Some(lock) = GLOBAL_CTX.get() {
        if let Ok(mut g) = lock.lock() {
            *g = None;
        }
    }
}

pub fn get_or_init_context(backend_pref: Option<&str>) -> Result<Arc<GpuContext>, String> {
    let lock = GLOBAL_CTX.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock().map_err(|e| format!("Context mutex poisoned: {e}"))?;
    if let Some(ref existing) = *guard {
        if !existing.device_faulted.load(Ordering::Acquire) {
            if let Some(pref) = backend_pref {
                if existing.info.backend.eq_ignore_ascii_case(pref) {
                    return Ok(existing.clone());
                }
            } else {
                return Ok(existing.clone());
            }
        }
    }
    let ctx = Arc::new(GpuContext::new(backend_pref)?);
    *guard = Some(ctx.clone());
    Ok(ctx)
}
