//! Render telemetry metrics and optional `wgpu::Features::TIMESTAMP_QUERY` GPU pass timer.

use wgpu;

/// Per-renderer counters and optional GPU hardware pass timings (in milliseconds).
#[derive(Debug, Clone, Default)]
pub struct RenderMetrics {
    pub point_pass_count: u64,
    pub line_pass_count: u64,
    pub compute_pass_count: u64,
    pub culled_chunks_last_frame: usize,
    pub drawn_chunks_last_frame: usize,
    pub drawn_points_last_frame: u64,
    pub vram_bytes: u64,
    pub gpu_points_ms: Option<f64>,
    pub gpu_resolve_ms: Option<f64>,
    pub gpu_lines_ms: Option<f64>,
    pub gpu_blit_ms: Option<f64>,
}

/// Optional GPU timestamp query slots (requires `wgpu::Features::TIMESTAMP_QUERY`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimerSlot {
    PointsStart = 0,
    PointsEnd = 1,
    ResolveStart = 2,
    ResolveEnd = 3,
    LinesStart = 4,
    LinesEnd = 5,
    BlitStart = 6,
    BlitEnd = 7,
}

pub const TIMER_QUERY_COUNT: u32 = 8;

/// Lightweight wrapper over `wgpu::QuerySet` for GPU pass timing.
/// Gracefully becomes a no-op when the device does not enable `TIMESTAMP_QUERY`.
pub struct GpuTimer {
    query_set: Option<wgpu::QuerySet>,
    resolve_buf: Option<wgpu::Buffer>,
    readback_buf: Option<wgpu::Buffer>,
    timestamp_period_ns: f32,
    inside_encoders: bool,
    used_mask: u8,
}

impl GpuTimer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let features = device.features();
        let supported = features.contains(wgpu::Features::TIMESTAMP_QUERY);
        if !supported {
            return Self {
                query_set: None,
                resolve_buf: None,
                readback_buf: None,
                timestamp_period_ns: 0.0,
                inside_encoders: false,
                used_mask: 0,
            };
        }
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("pcc_timestamp_queries"),
            ty: wgpu::QueryType::Timestamp,
            count: TIMER_QUERY_COUNT,
        });
        let byte_len = (TIMER_QUERY_COUNT as u64) * std::mem::size_of::<u64>() as u64;
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_timestamp_resolve"),
            size: byte_len,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_timestamp_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            query_set: Some(query_set),
            resolve_buf: Some(resolve_buf),
            readback_buf: Some(readback_buf),
            timestamp_period_ns: queue.get_timestamp_period(),
            inside_encoders: features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
            used_mask: 0,
        }
    }

    #[inline]
    pub fn is_supported(&self) -> bool {
        self.query_set.is_some()
    }

    /// Reset recorded slot mask at the start of a frame.
    #[inline]
    pub fn begin_frame(&mut self) {
        self.used_mask = 0;
    }

    /// Record a timestamp query on `encoder` if `TIMESTAMP_QUERY_INSIDE_ENCODERS` is supported.
    #[inline]
    pub fn write(&mut self, encoder: &mut wgpu::CommandEncoder, slot: TimerSlot) {
        if !self.inside_encoders {
            return;
        }
        if let Some(qs) = &self.query_set {
            let idx = slot as u32;
            encoder.write_timestamp(qs, idx);
            self.used_mask |= 1u8 << idx;
        }
    }

    /// Returns a `RenderPassTimestampWrites` pairing `start` and `end` if supported.
    #[inline]
    pub fn pass_writes(
        &mut self,
        start: TimerSlot,
        end: TimerSlot,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let qs = self.query_set.as_ref()?;
        self.used_mask |= (1u8 << (start as u32)) | (1u8 << (end as u32));
        Some(wgpu::RenderPassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(start as u32),
            end_of_pass_write_index: Some(end as u32),
        })
    }

    /// Returns a `ComputePassTimestampWrites` pairing `start` and `end` if supported.
    #[inline]
    pub fn compute_pass_writes(
        &mut self,
        start: TimerSlot,
        end: TimerSlot,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let qs = self.query_set.as_ref()?;
        self.used_mask |= (1u8 << (start as u32)) | (1u8 << (end as u32));
        Some(wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(start as u32),
            end_of_pass_write_index: Some(end as u32),
        })
    }

    /// Resolve recorded timestamps into the readback buffer.
    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.used_mask == 0 {
            return;
        }
        if let (Some(qs), Some(res), Some(rb)) =
            (&self.query_set, &self.resolve_buf, &self.readback_buf)
        {
            encoder.resolve_query_set(qs, 0..TIMER_QUERY_COUNT, res, 0);
            encoder.copy_buffer_to_buffer(
                res,
                0,
                rb,
                0,
                (TIMER_QUERY_COUNT as u64) * std::mem::size_of::<u64>() as u64,
            );
        }
    }

    /// Synchronously read back resolved timestamps (intended for benchmarks/diagnostics, not 60Hz UI).
    pub fn readback_ms(&self, device: &wgpu::Device, metrics: &mut RenderMetrics) {
        if self.used_mask == 0 {
            return;
        }
        let Some(rb) = &self.readback_buf else {
            return;
        };
        let slice = rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        if rx.recv().ok().and_then(|r| r.ok()).is_none() {
            return;
        }
        let mapped = slice.get_mapped_range();
        let vals: &[u64] = bytemuck::cast_slice(&mapped);
        let pair_ms = |s: TimerSlot, e: TimerSlot| -> Option<f64> {
            let si = s as usize;
            let ei = e as usize;
            let bit_s = 1u8 << si;
            let bit_e = 1u8 << ei;
            if (self.used_mask & bit_s) == 0 || (self.used_mask & bit_e) == 0 {
                return None;
            }
            let diff = vals[ei].saturating_sub(vals[si]);
            Some((diff as f64) * (self.timestamp_period_ns as f64) / 1_000_000.0)
        };
        metrics.gpu_points_ms = pair_ms(TimerSlot::PointsStart, TimerSlot::PointsEnd);
        metrics.gpu_resolve_ms = pair_ms(TimerSlot::ResolveStart, TimerSlot::ResolveEnd);
        metrics.gpu_lines_ms = pair_ms(TimerSlot::LinesStart, TimerSlot::LinesEnd);
        metrics.gpu_blit_ms = pair_ms(TimerSlot::BlitStart, TimerSlot::BlitEnd);
        drop(mapped);
        rb.unmap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_metrics_defaults_are_zero_and_none() {
        let m = RenderMetrics::default();
        assert_eq!(m.point_pass_count, 0);
        assert_eq!(m.line_pass_count, 0);
        assert_eq!(m.compute_pass_count, 0);
        assert_eq!(m.vram_bytes, 0);
        assert!(m.gpu_points_ms.is_none());
        assert!(m.gpu_resolve_ms.is_none());
        assert!(m.gpu_lines_ms.is_none());
        assert!(m.gpu_blit_ms.is_none());
    }
}
