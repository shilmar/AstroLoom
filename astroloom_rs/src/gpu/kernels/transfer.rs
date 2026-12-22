//! Banded CPU<->GPU transfers with double-buffered 16 MB staging to overlap PCIe DMA and CPU copy.

use rayon::prelude::*;
use wgpu::{Buffer, BufferUsages, MapMode, SubmissionIndex};

use super::super::vram_pool::PooledBuffer;
use super::ComputeEngine;

/// Buffers below 1 MB stay on the zero-overhead direct path.
pub(super) const BANDED_THRESHOLD_BYTES: usize = 1024 * 1024;

/// 16 MB staging band (4M f32s) balances PCIe throughput and mapping overhead.
pub(super) const STAGING_BAND_BYTES: usize = 16 * 1024 * 1024;
const STAGING_BAND_FLOATS: usize = STAGING_BAND_BYTES / std::mem::size_of::<f32>();
const PAR_COPY_CHUNK_BYTES: usize = 256 * 1024;

pub(super) fn band_ranges(total_elems: usize, band_elems: usize) -> Vec<(usize, usize)> {
    if total_elems == 0 || band_elems == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(total_elems.div_ceil(band_elems));
    let mut start = 0usize;
    while start < total_elems {
        let end = (start + band_elems).min(total_elems);
        out.push((start, end));
        start = end;
    }
    out
}

fn copy_bytes_parallel(src: &[u8], dst: &mut [u8]) {
    if src.len() >= PAR_COPY_CHUNK_BYTES * 2 {
        dst.par_chunks_mut(PAR_COPY_CHUNK_BYTES)
            .zip(src.par_chunks(PAR_COPY_CHUNK_BYTES))
            .for_each(|(d, s)| d.copy_from_slice(s));
    } else {
        dst.copy_from_slice(src);
    }
}

struct MappedGuard<'a> {
    buf: &'a Buffer,
    active: bool,
}

impl<'a> Drop for MappedGuard<'a> {
    fn drop(&mut self) {
        if self.active {
            self.buf.unmap();
        }
    }
}

impl ComputeEngine {
    /// Uploads a large f32 slice using two 16 MB ping-pong MAP_WRITE staging buffers.
    pub(super) fn upload_f32_banded(
        &self,
        data: &[f32],
        extra_usage: BufferUsages,
        label: &str,
    ) -> Result<PooledBuffer, String> {
        self.ensure_healthy()?;
        let byte_len = std::mem::size_of_val(data) as u64;
        let max_bind = self.ctx.limits.max_storage_buffer_binding_size as u64;
        if byte_len > max_bind {
            return Err(format!(
                "Buffer {label} ({byte_len} bytes) exceeds adapter max_storage_buffer_binding_size ({max_bind} bytes)"
            ));
        }

        let dst_buf = self.alloc_storage(
            byte_len,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | extra_usage,
            label,
        );
        let staging_len = (byte_len as usize).min(STAGING_BAND_BYTES) as u64;
        let staging = [
            self.pool.acquire(
                staging_len,
                BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
                Some("upload_staging_a"),
            ),
            self.pool.acquire(
                staging_len,
                BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
                Some("upload_staging_b"),
            ),
        ];
        let mut in_flight: [Option<SubmissionIndex>; 2] = [None, None];
        let ranges = band_ranges(data.len(), STAGING_BAND_FLOATS);

        for (i, (start, end)) in ranges.into_iter().enumerate() {
            let slot = i % 2;
            let buf = staging[slot].buffer();
            if let Some(prev_idx) = in_flight[slot].take() {
                self.poll_wait_submission(prev_idx)?;
            }

            let src_bytes: &[u8] = bytemuck::cast_slice(&data[start..end]);
            let band_bytes = src_bytes.len() as u64;
            let dst_offset = (start * std::mem::size_of::<f32>()) as u64;

            let slice = buf.slice(0..band_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(MapMode::Write, move |res| {
                let _ = tx.send(res);
            });
            // Non-blocking poll avoids stalling on the other slot's DMA; fall back to wait if backend defers.
            let _ = self.ctx.device.poll(wgpu::PollType::Poll);
            let map_res = match rx.try_recv() {
                Ok(r) => r,
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.poll_wait()?;
                    rx.recv().map_err(|e| format!("Upload map channel recv error: {e}"))?
                }
                Err(e) => return Err(format!("Upload map channel recv error: {e}")),
            };
            self.ensure_healthy()?;
            map_res.map_err(|e| format!("Upload buffer map failed: {e:?}"))?;

            let guard = MappedGuard { buf, active: true };
            {
                let mut view = slice.get_mapped_range_mut();
                copy_bytes_parallel(src_bytes, &mut view);
            }
            drop(guard);

            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("upload_banded_enc"),
                });
            enc.copy_buffer_to_buffer(buf, 0, dst_buf.buffer(), dst_offset, band_bytes);
            in_flight[slot] = Some(self.ctx.queue.submit(Some(enc.finish())));
        }

        // Wait so pooled staging buffers are idle before returning them on Drop.
        for idx in in_flight.into_iter().flatten() {
            self.poll_wait_submission(idx)?;
        }
        Ok(dst_buf)
    }

    /// Reads a GPU f32 buffer directly into `dst`, overlapping DMA and parallel CPU copy for >=1 MB.
    pub(super) fn readback_f32_banded_into(
        &self,
        src_buf: &Buffer,
        dst: &mut [f32],
    ) -> Result<(), String> {
        self.ensure_healthy()?;
        if dst.is_empty() {
            return Ok(());
        }
        let byte_len = std::mem::size_of_val(dst) as usize;
        if byte_len < BANDED_THRESHOLD_BYTES {
            let len_u64 = byte_len as u64;
            let staging = self.pool.acquire(
                len_u64,
                BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                Some("readback_staging"),
            );
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("readback_enc"),
                });
            enc.copy_buffer_to_buffer(src_buf, 0, staging.buffer(), 0, len_u64);
            let idx = self.ctx.queue.submit(Some(enc.finish()));

            let slice = staging.buffer().slice(0..len_u64);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.poll_wait_submission(idx)?;
            self.ensure_healthy()?;
            rx.recv()
                .map_err(|e| format!("Map channel recv error: {e}"))?
                .map_err(|e| format!("Buffer map failed: {e:?}"))?;

            let guard = MappedGuard {
                buf: staging.buffer(),
                active: true,
            };
            {
                let view = slice.get_mapped_range();
                let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(dst);
                dst_bytes.copy_from_slice(&view);
            }
            drop(guard);
            return Ok(());
        }

        let staging_len = byte_len.min(STAGING_BAND_BYTES) as u64;
        let staging = [
            self.pool.acquire(
                staging_len,
                BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                Some("readback_staging_a"),
            ),
            self.pool.acquire(
                staging_len,
                BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                Some("readback_staging_b"),
            ),
        ];
        let ranges = band_ranges(dst.len(), STAGING_BAND_FLOATS);
        let mut pending: [Option<(SubmissionIndex, u64)>; 2] = [None, None];

        let submit_copy = |slot: usize, start: usize, end: usize| -> SubmissionIndex {
            let band_bytes = ((end - start) * std::mem::size_of::<f32>()) as u64;
            let src_offset = (start * std::mem::size_of::<f32>()) as u64;
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("readback_banded_enc"),
                });
            enc.copy_buffer_to_buffer(src_buf, src_offset, staging[slot].buffer(), 0, band_bytes);
            self.ctx.queue.submit(Some(enc.finish()))
        };

        // Prime band 0 before entering the overlap loop.
        let (s0, e0) = ranges[0];
        let b0 = ((e0 - s0) * std::mem::size_of::<f32>()) as u64;
        pending[0] = Some((submit_copy(0, s0, e0), b0));

        for i in 0..ranges.len() {
            let slot = i % 2;
            let (start, end) = ranges[i];

            // Enqueue band i+1 copy before waiting/unpacking band i.
            if let Some(&(ns, ne)) = ranges.get(i + 1) {
                let nslot = (i + 1) % 2;
                let nb = ((ne - ns) * std::mem::size_of::<f32>()) as u64;
                pending[nslot] = Some((submit_copy(nslot, ns, ne), nb));
            }

            let (idx, band_bytes) = pending[slot].take().unwrap();
            let buf = staging[slot].buffer();
            let slice = buf.slice(0..band_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.poll_wait_submission(idx)?;
            self.ensure_healthy()?;
            rx.recv()
                .map_err(|e| format!("Readback map channel recv error: {e}"))?
                .map_err(|e| format!("Readback buffer map failed: {e:?}"))?;

            let guard = MappedGuard { buf, active: true };
            {
                let view = slice.get_mapped_range();
                let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut dst[start..end]);
                copy_bytes_parallel(&view, dst_bytes);
            }
            drop(guard);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_ranges_cover_exact_and_irregular_lengths() {
        assert!(band_ranges(0, STAGING_BAND_FLOATS).is_empty());
        assert_eq!(band_ranges(100, 100), vec![(0, 100)]);
        assert_eq!(
            band_ranges(STAGING_BAND_FLOATS * 2 + 13, STAGING_BAND_FLOATS),
            vec![
                (0, STAGING_BAND_FLOATS),
                (STAGING_BAND_FLOATS, STAGING_BAND_FLOATS * 2),
                (STAGING_BAND_FLOATS * 2, STAGING_BAND_FLOATS * 2 + 13),
            ]
        );
    }

    #[test]
    fn copy_bytes_parallel_matches_both_paths() {
        let small: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
        let mut out_small = vec![0u8; small.len()];
        copy_bytes_parallel(&small, &mut out_small);
        assert_eq!(out_small, small);

        let big_len = PAR_COPY_CHUNK_BYTES * 3 + 17;
        let big: Vec<u8> = (0..big_len).map(|i| ((i * 31) % 256) as u8).collect();
        let mut out_big = vec![0u8; big_len];
        copy_bytes_parallel(&big, &mut out_big);
        assert_eq!(out_big, big);
    }

    #[test]
    fn gpu_banded_roundtrip_bit_exact_if_adapter_available() {
        let engine = match ComputeEngine::new(None, 512 * 1024 * 1024) {
            Ok(e) => e,
            Err(_) => return, // Skip cleanly on headless CI without GPU adapter.
        };
        // Cover direct (<1 MB), exact 1 band (16 MB), irregular trailing band (~17.3 MB), and >2 bands (34 MB).
        for n in [1024usize, STAGING_BAND_FLOATS, STAGING_BAND_FLOATS + 333_337, STAGING_BAND_FLOATS * 2 + 17] {
            let src: Vec<f32> = (0..n).map(|i| ((i * 13) % 997) as f32 * 0.001).collect();
            let buf = engine
                .upload_f32(&src, BufferUsages::COPY_SRC, "rt_test")
                .expect("upload_f32 failed");
            let dst = engine
                .readback_f32(buf.buffer(), n)
                .expect("readback_f32 failed");
            assert_eq!(dst.len(), src.len());
            assert_eq!(dst, src, "round-trip mismatch for {n} floats");
        }
    }
}
