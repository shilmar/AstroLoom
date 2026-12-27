//! Adaptive GPU submission pacing to stay under OS driver watchdogs (Windows 2s TDR / amdgpu 10s).

use std::collections::HashMap;

/// Target submission budget in seconds (1/8 of Windows' default 2s TDR timeout).
pub(super) const SUBMIT_BUDGET_S: f64 = 0.250;

#[derive(Clone, Copy, Debug)]
struct OpRate {
    rate_s_per_unit: f64,
    last_units: f64,
}

#[derive(Default)]
pub(super) struct GpuPacer {
    rates: HashMap<&'static str, OpRate>,
    slowest_rate: f64,
}

impl GpuPacer {
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// Returns how many items (each costing `unit_size` work units, e.g. pixels per iteration)
    /// fit safely inside `budget_s`, capped at 2x the last timed batch and `hard_max`.
    pub(super) fn recommended_batch(
        &self,
        op: &'static str,
        unit_size: f64,
        remaining_items: usize,
        hard_max: usize,
        budget_s: f64,
    ) -> usize {
        if remaining_items == 0 {
            return 0;
        }
        let max_allowed = remaining_items.min(hard_max.max(1));
        if !unit_size.is_finite() || unit_size <= 0.0 || !budget_s.is_finite() || budget_s <= 0.0 {
            return 1.min(max_allowed);
        }

        let est_items = if let Some(entry) = self.rates.get(op) {
            let item_s = entry.rate_s_per_unit * unit_size;
            let budget_items = (budget_s / item_s.max(1e-18)).floor().max(1.0);
            let last_items = (entry.last_units / unit_size).max(1.0);
            let ramp_cap = (last_items * 2.0).max(1.0);
            budget_items.min(ramp_cap)
        } else if self.slowest_rate > 0.0 {
            // Cold-start new ops from 1/16 budget at the slowest rate observed on this adapter.
            let est_item_s = self.slowest_rate * unit_size * 16.0;
            (budget_s / est_item_s.max(1e-18)).floor().max(1.0)
        } else {
            1.0
        };

        (est_items as usize).clamp(1, max_allowed)
    }

    /// Records a timed submission; ignores zero/non-finite inputs.
    pub(super) fn record(&mut self, op: &'static str, work_units: f64, elapsed_s: f64) {
        if !work_units.is_finite() || work_units <= 0.0 || !elapsed_s.is_finite() || elapsed_s <= 0.0 {
            return;
        }
        let sample = elapsed_s / work_units;
        let next_rate = match self.rates.get(op) {
            Some(prev) => 0.5 * prev.rate_s_per_unit + 0.5 * sample,
            None => sample,
        };
        self.rates.insert(
            op,
            OpRate {
                rate_s_per_unit: next_rate,
                last_units: work_units,
            },
        );
        if sample > self.slowest_rate {
            self.slowest_rate = sample;
        }
    }

    /// Returns a 16-row-aligned band height for splitting a single heavy shader dispatch
    /// so modest iGPUs stay under `budget_s` (returns `h` on small/fast frames with zero overhead).
    pub(super) fn recommended_band_rows(
        &self,
        op: &'static str,
        w: usize,
        h: usize,
        work_per_row: f64,
        budget_s: f64,
    ) -> usize {
        if h <= 16 || w == 0 {
            return h.max(1);
        }
        if let Ok(raw) = std::env::var("ASTROLOOM_WGPU_MAX_BAND_ROWS") {
            if let Ok(v) = raw.trim().parse::<usize>() {
                if v > 0 && v < h {
                    return v.div_ceil(16) * 16;
                }
            }
        }
        // Only pace single-pass row bands on large images (>= 4 MP) once a slow adapter rate is observed.
        if (w * h) < 4_000_000 {
            return h;
        }
        let rate = self
            .rates
            .get(op)
            .map(|r| r.rate_s_per_unit)
            .unwrap_or(self.slowest_rate);
        if rate <= 0.0 || !work_per_row.is_finite() || work_per_row <= 0.0 {
            return h;
        }
        let est_full_s = rate * work_per_row * (h as f64);
        if est_full_s <= budget_s {
            return h;
        }
        let raw_rows = (budget_s / (rate * work_per_row).max(1e-18)).floor().max(16.0) as usize;
        let aligned = (raw_rows / 16).max(1) * 16;
        aligned.min(h)
    }

    #[cfg(test)]
    pub(super) fn rate_of(&self, op: &'static str) -> Option<f64> {
        self.rates.get(op).map(|r| r.rate_s_per_unit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_start_probes_with_one_item() {
        let p = GpuPacer::new();
        assert_eq!(p.recommended_batch("rl_deconv", 1_000_000.0, 20, 12, SUBMIT_BUDGET_S), 1);
    }

    #[test]
    fn ramp_is_capped_at_twice_last_batch_and_hard_max() {
        let mut p = GpuPacer::new();
        // Very fast op: 1 ms for 1M px -> budget 250ms would allow 250, but ramp cap is 2x last (2).
        p.record("rl_deconv", 1_000_000.0, 0.001);
        assert_eq!(p.recommended_batch("rl_deconv", 1_000_000.0, 50, 16, SUBMIT_BUDGET_S), 2);

        p.record("rl_deconv", 2_000_000.0, 0.002);
        assert_eq!(p.recommended_batch("rl_deconv", 1_000_000.0, 50, 16, SUBMIT_BUDGET_S), 4);

        // Scaling up resolution by 4x cuts batch proportionally under tight budget.
        p.record("slow_op", 1_000_000.0, 0.050);
        assert_eq!(p.recommended_batch("slow_op", 4_000_000.0, 20, 16, SUBMIT_BUDGET_S), 1);
        assert_eq!(p.recommended_batch("slow_op", 500_000.0, 20, 2, SUBMIT_BUDGET_S), 2);
    }

    #[test]
    fn unseen_op_uses_conservative_slowest_rate() {
        let mut p = GpuPacer::new();
        p.record("fast", 1_000_000.0, 0.001);
        // Budget 0.25 / (1e-9 * 16 * 1e6) = 15.6 -> 15 items max instead of probing 1 blindly.
        let batch = p.recommended_batch("new_op", 1_000_000.0, 30, 30, SUBMIT_BUDGET_S);
        assert_eq!(batch, 15);
    }

    #[test]
    fn ignores_invalid_recordings_and_empty_remaining() {
        let mut p = GpuPacer::new();
        p.record("x", 0.0, 0.1);
        p.record("x", 100.0, 0.0);
        p.record("x", f64::NAN, 0.1);
        p.record("x", 100.0, f64::INFINITY);
        assert!(p.rate_of("x").is_none());
        assert_eq!(p.recommended_batch("x", 100.0, 0, 10, SUBMIT_BUDGET_S), 0);
    }
}
