use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Umbral mínimo (64 KiB) para reutilizar buffers en el pool global y evitar mmap/munmap.
pub const MIN_POOLED_BYTES: usize = 64 * 1024;
/// Presupuesto máximo por defecto del pool global de scratch (512 MiB).
pub const DEFAULT_BUDGET_BYTES: usize = 512 * 1024 * 1024;
/// Tiempo de inactividad tras el cual se liberan los buffers retenidos en el pool (2 s).
pub const IDLE_RELEASE_MS: u64 = 2000;

struct PooledEntry<T> {
    vec: Vec<T>,
    seq: u64,
}

trait AnyBucket: Send {
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn oldest_seq(&self) -> Option<u64>;
    fn evict_seq(&mut self, seq: u64) -> usize;
}

impl<T: Send + 'static> AnyBucket for Vec<PooledEntry<T>> {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn oldest_seq(&self) -> Option<u64> {
        self.iter().map(|e| e.seq).min()
    }

    fn evict_seq(&mut self, seq: u64) -> usize {
        if let Some(pos) = self.iter().position(|e| e.seq == seq) {
            let entry = self.swap_remove(pos);
            return entry.vec.capacity() * std::mem::size_of::<T>();
        }
        0
    }
}

struct ScratchPool {
    buckets: HashMap<TypeId, Box<dyn AnyBucket>>,
    pooled_bytes: usize,
    budget_bytes: usize,
    seq_counter: u64,
    last_activity: Instant,
    hits: u64,
    misses: u64,
}

impl ScratchPool {
    fn new() -> Self {
        Self {
            buckets: HashMap::new(),
            pooled_bytes: 0,
            budget_bytes: DEFAULT_BUDGET_BYTES,
            seq_counter: 0,
            last_activity: Instant::now(),
            hits: 0,
            misses: 0,
        }
    }

    fn evict_lru_one(&mut self) -> bool {
        let target = self
            .buckets
            .iter()
            .filter_map(|(&tid, b)| b.oldest_seq().map(|s| (s, tid)))
            .min_by_key(|&(s, _)| s);
        if let Some((seq, tid)) = target {
            if let Some(bucket) = self.buckets.get_mut(&tid) {
                let freed = bucket.evict_seq(seq);
                self.pooled_bytes = self.pooled_bytes.saturating_sub(freed);
                return freed > 0;
            }
        }
        false
    }

    fn take_vec<T: Default + Clone + Send + 'static>(&mut self, len: usize, zeroed: bool) -> Vec<T> {
        self.last_activity = Instant::now();
        let tid = TypeId::of::<T>();
        if let Some(bucket_box) = self.buckets.get_mut(&tid) {
            if let Some(entries) = bucket_box.as_any_mut().downcast_mut::<Vec<PooledEntry<T>>>() {
                // Best-fit: menor capacidad >= len, evitando retener un buffer >4x mayor para usos pequeños.
                let mut best_idx: Option<usize> = None;
                let mut best_cap = usize::MAX;
                let max_reasonable = len.saturating_mul(4).max(len + 65536);
                for (i, e) in entries.iter().enumerate() {
                    let cap = e.vec.capacity();
                    if cap >= len && cap <= max_reasonable && cap < best_cap {
                        best_cap = cap;
                        best_idx = Some(i);
                    }
                }
                if let Some(idx) = best_idx {
                    let mut vec = entries.swap_remove(idx).vec;
                    let cap_bytes = vec.capacity() * std::mem::size_of::<T>();
                    self.pooled_bytes = self.pooled_bytes.saturating_sub(cap_bytes);
                    self.hits += 1;
                    if zeroed {
                        vec.truncate(len);
                        vec.fill(T::default());
                        vec.resize(len, T::default());
                    } else {
                        vec.resize(len, T::default());
                    }
                    return vec;
                }
            }
        }
        self.misses += 1;
        vec![T::default(); len]
    }

    fn give_vec<T: Send + 'static>(&mut self, mut vec: Vec<T>) {
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 {
            return;
        }
        let cap_bytes = vec.capacity().saturating_mul(elem_size);
        if cap_bytes < MIN_POOLED_BYTES || cap_bytes > self.budget_bytes {
            return;
        }
        vec.clear();
        while self.pooled_bytes + cap_bytes > self.budget_bytes {
            if !self.evict_lru_one() {
                return;
            }
        }
        self.seq_counter = self.seq_counter.wrapping_add(1);
        self.last_activity = Instant::now();
        self.pooled_bytes += cap_bytes;

        let tid = TypeId::of::<T>();
        let bucket_box = self
            .buckets
            .entry(tid)
            .or_insert_with(|| Box::new(Vec::<PooledEntry<T>>::new()));
        if let Some(entries) = bucket_box.as_any_mut().downcast_mut::<Vec<PooledEntry<T>>>() {
            entries.push(PooledEntry {
                vec,
                seq: self.seq_counter,
            });
        }
    }

    fn clear(&mut self) {
        self.buckets.clear();
        self.pooled_bytes = 0;
    }
}

static GLOBAL_POOL: OnceLock<Mutex<ScratchPool>> = OnceLock::new();
static REAPER_HANDLE: OnceLock<JoinHandle<()>> = OnceLock::new();

fn pool() -> &'static Mutex<ScratchPool> {
    GLOBAL_POOL.get_or_init(|| Mutex::new(ScratchPool::new()))
}

fn ensure_reaper() {
    let handle = REAPER_HANDLE.get_or_init(|| {
        thread::Builder::new()
            .name("astroloom-scratch-reaper".to_string())
            .spawn(|| loop {
                let wait_dur = {
                    let mut guard = match pool().lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    if guard.pooled_bytes == 0 {
                        None
                    } else {
                        let elapsed = guard.last_activity.elapsed();
                        let idle = Duration::from_millis(IDLE_RELEASE_MS);
                        if elapsed >= idle {
                            guard.clear();
                            None
                        } else {
                            Some((idle - elapsed).min(Duration::from_millis(500)))
                        }
                    }
                };
                match wait_dur {
                    Some(d) => thread::park_timeout(d),
                    None => thread::park(),
                }
            })
            .expect("spawn scratch reaper")
    });
    handle.thread().unpark();
}

/// Guarda RAII sobre un `Vec<T>` temporal reutilizable en el pool global.
pub struct Buf<T: Send + 'static> {
    vec: Option<Vec<T>>,
}

impl<T: Send + 'static> Buf<T> {
    pub fn into_vec(mut self) -> Vec<T> {
        self.vec.take().expect("ScratchBuf already consumed")
    }
}

impl<T: Send + 'static> Deref for Buf<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.vec.as_deref().unwrap_or(&[])
    }
}

impl<T: Send + 'static> DerefMut for Buf<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.vec.as_deref_mut().unwrap_or(&mut [])
    }
}

impl<T: Send + 'static> Drop for Buf<T> {
    fn drop(&mut self) {
        if let Some(vec) = self.vec.take() {
            let elem_size = std::mem::size_of::<T>();
            if vec.capacity().saturating_mul(elem_size) >= MIN_POOLED_BYTES {
                let mut guard = match pool().lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                guard.give_vec(vec);
                drop(guard);
                ensure_reaper();
            }
        }
    }
}

/// Obtiene un buffer temporal de longitud `len` (sin limpiar contenido previo si viene del pool).
pub fn take<T: Default + Clone + Send + 'static>(len: usize) -> Buf<T> {
    let elem_size = std::mem::size_of::<T>();
    if len.saturating_mul(elem_size) < MIN_POOLED_BYTES {
        return Buf {
            vec: Some(vec![T::default(); len]),
        };
    }
    let vec = {
        let mut guard = match pool().lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.take_vec::<T>(len, false)
    };
    Buf { vec: Some(vec) }
}

/// Obtiene un buffer temporal de longitud `len` inicializado a `T::default()`.
pub fn take_zeroed<T: Default + Clone + Send + 'static>(len: usize) -> Buf<T> {
    let elem_size = std::mem::size_of::<T>();
    if len.saturating_mul(elem_size) < MIN_POOLED_BYTES {
        return Buf {
            vec: Some(vec![T::default(); len]),
        };
    }
    let vec = {
        let mut guard = match pool().lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.take_vec::<T>(len, true)
    };
    Buf { vec: Some(vec) }
}

/// Obtiene un buffer temporal inicializado copiando `src`.
pub fn take_slice<T: Default + Clone + Copy + Send + 'static>(src: &[T]) -> Buf<T> {
    let mut buf = take::<T>(src.len());
    buf.copy_from_slice(src);
    buf
}

#[pyfunction]
pub fn scratch_pool_stats_rs<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let guard = match pool().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    let d = PyDict::new(py);
    d.set_item("pooled_bytes", guard.pooled_bytes)?;
    d.set_item("budget_bytes", guard.budget_bytes)?;
    d.set_item("hits", guard.hits)?;
    d.set_item("misses", guard.misses)?;
    Ok(d)
}

#[pyfunction]
pub fn clear_scratch_pool_rs() {
    let mut guard = match pool().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    guard.clear();
}

#[pyfunction]
pub fn set_scratch_budget_mb_rs(budget_mb: usize) {
    let bytes = budget_mb.max(16) * 1024 * 1024;
    let mut guard = match pool().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    guard.budget_bytes = bytes;
    while guard.pooled_bytes > guard.budget_bytes {
        if !guard.evict_lru_one() {
            break;
        }
    }
}
