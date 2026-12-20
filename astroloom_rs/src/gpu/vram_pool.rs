use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, Device};

#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
struct PoolKey {
    bucket_bytes: u64,
    usage_bits: u32,
}

#[derive(Clone, Debug, Default)]
pub struct PoolStats {
    pub alloc_requests: u64,
    pub pool_hits: u64,
    pub pool_misses: u64,
    pub evictions: u64,
    pub active_buffers: usize,
    pub pooled_buffers: usize,
    pub active_bytes: u64,
    pub pooled_bytes: u64,
    pub peak_total_bytes: u64,
    pub budget_bytes: u64,
}

struct PoolInner {
    buckets: HashMap<PoolKey, VecDeque<(u64, Buffer)>>,
    lru: VecDeque<(u64, PoolKey)>,
    live_pooled_ids: HashSet<u64>,
    next_id: u64,
    active_buffers: usize,
    active_bytes: u64,
    pooled_buffers: usize,
    pooled_bytes: u64,
    peak_total_bytes: u64,
    budget_bytes: u64,
    alloc_requests: u64,
    pool_hits: u64,
    pool_misses: u64,
    evictions: u64,
}

/// Bucketed VRAM Buffer Pool with exact LRU eviction and RAII handles.
pub struct VramBufferPool {
    device: Arc<Device>,
    inner: Mutex<PoolInner>,
}

#[inline]
pub fn align_bucket_size(bytes: u64) -> u64 {
    let min_aligned = bytes.max(256).next_multiple_of(4096);
    if min_aligned <= 1024 * 1024 {
        min_aligned.next_power_of_two()
    } else {
        min_aligned.next_multiple_of(4 * 1024 * 1024)
    }
}

impl VramBufferPool {
    pub fn new(device: Arc<Device>, budget_bytes: u64) -> Self {
        Self {
            device,
            inner: Mutex::new(PoolInner {
                buckets: HashMap::new(),
                lru: VecDeque::new(),
                live_pooled_ids: HashSet::new(),
                next_id: 1,
                active_buffers: 0,
                active_bytes: 0,
                pooled_buffers: 0,
                pooled_bytes: 0,
                peak_total_bytes: 0,
                budget_bytes,
                alloc_requests: 0,
                pool_hits: 0,
                pool_misses: 0,
                evictions: 0,
            }),
        }
    }

    pub fn set_budget(&self, budget_bytes: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.budget_bytes = budget_bytes;
        Self::evict_to_budget(&mut inner, 0);
    }

    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        for (_, mut q) in inner.buckets.drain() {
            for (_, buf) in q.drain(..) {
                buf.destroy();
            }
        }
        inner.lru.clear();
        inner.live_pooled_ids.clear();
        inner.pooled_buffers = 0;
        inner.pooled_bytes = 0;
    }

    pub fn stats(&self) -> PoolStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        PoolStats {
            alloc_requests: inner.alloc_requests,
            pool_hits: inner.pool_hits,
            pool_misses: inner.pool_misses,
            evictions: inner.evictions,
            active_buffers: inner.active_buffers,
            pooled_buffers: inner.pooled_buffers,
            active_bytes: inner.active_bytes,
            pooled_bytes: inner.pooled_bytes,
            peak_total_bytes: inner.peak_total_bytes,
            budget_bytes: inner.budget_bytes,
        }
    }

    fn evict_to_budget(inner: &mut PoolInner, extra_needed: u64) {
        while inner.active_bytes + inner.pooled_bytes + extra_needed > inner.budget_bytes {
            let Some((id, key)) = inner.lru.pop_front() else {
                break;
            };
            if !inner.live_pooled_ids.remove(&id) {
                continue;
            }
            if let Some(q) = inner.buckets.get_mut(&key) {
                if let Some(pos) = q.iter().position(|(eid, _)| *eid == id) {
                    if let Some((_, buf)) = q.remove(pos) {
                        buf.destroy();
                        inner.pooled_buffers = inner.pooled_buffers.saturating_sub(1);
                        inner.pooled_bytes = inner.pooled_bytes.saturating_sub(key.bucket_bytes);
                        inner.evictions += 1;
                    }
                }
                if q.is_empty() {
                    inner.buckets.remove(&key);
                }
            }
        }
    }

    pub fn acquire(
        self: &Arc<Self>,
        min_bytes: u64,
        usage: BufferUsages,
        label: Option<&str>,
    ) -> PooledBuffer {
        let bucket_bytes = align_bucket_size(min_bytes);
        let key = PoolKey {
            bucket_bytes,
            usage_bits: usage.bits(),
        };

        let recycled = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.alloc_requests += 1;
            let hit = inner.buckets.get_mut(&key).and_then(|q| q.pop_back());
            if let Some((id, buf)) = hit {
                inner.live_pooled_ids.remove(&id);
                if inner.lru.len() > inner.live_pooled_ids.len() * 2 + 256 {
                    let drained = std::mem::take(&mut inner.lru);
                    let mut kept = VecDeque::with_capacity(inner.live_pooled_ids.len());
                    for item in drained {
                        if inner.live_pooled_ids.contains(&item.0) {
                            kept.push_back(item);
                        }
                    }
                    inner.lru = kept;
                }
                if inner.buckets.get(&key).is_some_and(|q| q.is_empty()) {
                    inner.buckets.remove(&key);
                }
                inner.pool_hits += 1;
                inner.pooled_buffers = inner.pooled_buffers.saturating_sub(1);
                inner.pooled_bytes = inner.pooled_bytes.saturating_sub(bucket_bytes);
                inner.active_buffers += 1;
                inner.active_bytes += bucket_bytes;
                let total = inner.active_bytes + inner.pooled_bytes;
                if total > inner.peak_total_bytes {
                    inner.peak_total_bytes = total;
                }
                Some(buf)
            } else {
                inner.pool_misses += 1;
                Self::evict_to_budget(&mut inner, bucket_bytes);
                inner.active_buffers += 1;
                inner.active_bytes += bucket_bytes;
                let total = inner.active_bytes + inner.pooled_bytes;
                if total > inner.peak_total_bytes {
                    inner.peak_total_bytes = total;
                }
                None
            }
        };

        let buffer = match recycled {
            Some(b) => b,
            None => self.device.create_buffer(&BufferDescriptor {
                label,
                size: bucket_bytes,
                usage,
                mapped_at_creation: false,
            }),
        };

        PooledBuffer {
            pool: Arc::clone(self),
            buffer: Some(buffer),
            key,
            logical_bytes: min_bytes,
        }
    }

    fn recycle(&self, key: PoolKey, buffer: Buffer) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.active_buffers = inner.active_buffers.saturating_sub(1);
        inner.active_bytes = inner.active_bytes.saturating_sub(key.bucket_bytes);

        if key.bucket_bytes > inner.budget_bytes {
            buffer.destroy();
            inner.evictions += 1;
            return;
        }

        let id = inner.next_id;
        inner.next_id += 1;
        inner.live_pooled_ids.insert(id);
        inner.buckets.entry(key).or_default().push_back((id, buffer));
        inner.lru.push_back((id, key));
        inner.pooled_buffers += 1;
        inner.pooled_bytes += key.bucket_bytes;
        Self::evict_to_budget(&mut inner, 0);
    }
}

pub struct PooledBuffer {
    pool: Arc<VramBufferPool>,
    buffer: Option<Buffer>,
    key: PoolKey,
    pub logical_bytes: u64,
}

impl PooledBuffer {
    #[inline]
    pub fn buffer(&self) -> &Buffer {
        self.buffer.as_ref().expect("PooledBuffer already released")
    }

    #[inline]
    pub fn bucket_bytes(&self) -> u64 {
        self.key.bucket_bytes
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.buffer.take() {
            self.pool.recycle(self.key, buf);
        }
    }
}
