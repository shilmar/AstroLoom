//! Bounded, deadlock-free trace queue for forwarding `astroloom_rs` messages to Python `log_hub`.
//!
//! Rust worker threads (including `wgpu` uncaptured-error callbacks and `rayon` pools) push
//! entries without ever acquiring the Python GIL; a lightweight Python daemon thread (or
//! explicit `drain_rust_logs_rs()` call) drains the queue and writes to `astroloom.log`.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

use pyo3::prelude::*;

const MAX_QUEUED_LOGS: usize = 512;

type LogTuple = (String, String, String);

struct LogQueue {
    entries: Mutex<VecDeque<LogTuple>>,
    notify: Condvar,
}

fn queue() -> &'static LogQueue {
    static INSTANCE: OnceLock<LogQueue> = OnceLock::new();
    INSTANCE.get_or_init(|| LogQueue {
        entries: Mutex::new(VecDeque::with_capacity(64)),
        notify: Condvar::new(),
    })
}

fn normalize_level(level: &str) -> &'static str {
    match level.trim().to_ascii_uppercase().as_str() {
        "ERROR" | "ERR" | "CRITICAL" => "ERROR",
        "WARNING" | "WARN" => "WARNING",
        "DEBUG" | "TRACE" => "DEBUG",
        _ => "INFO",
    }
}

/// Pushes a structured trace entry without touching the Python GIL.
pub fn log_entry(level: &str, target: &str, message: impl Into<String>) {
    let q = queue();
    let lvl = normalize_level(level).to_string();
    let tgt = if target.trim().is_empty() {
        "Rust".to_string()
    } else {
        target.trim().to_string()
    };
    let msg = message.into();

    let mut guard = q.entries.lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() >= MAX_QUEUED_LOGS {
        guard.pop_front();
    }
    guard.push_back((lvl, tgt, msg));
    drop(guard);
    q.notify.notify_all();
}

#[allow(dead_code)]
pub fn info(target: &str, message: impl Into<String>) {
    log_entry("INFO", target, message);
}

#[allow(dead_code)]
pub fn warn(target: &str, message: impl Into<String>) {
    log_entry("WARNING", target, message);
}

pub fn error(target: &str, message: impl Into<String>) {
    log_entry("ERROR", target, message);
}

fn drain_internal() -> Vec<LogTuple> {
    let q = queue();
    let mut guard = q.entries.lock().unwrap_or_else(|e| e.into_inner());
    guard.drain(..).collect()
}

/// Non-blocking drain of all pending Rust trace entries `(level, target, message)`.
#[pyfunction]
pub fn drain_rust_logs_rs() -> Vec<LogTuple> {
    drain_internal()
}

/// Waits up to `timeout_ms` (without holding the GIL) for at least one Rust trace entry, then drains.
#[pyfunction]
#[pyo3(signature = (timeout_ms=250))]
pub fn wait_rust_logs_rs(py: Python<'_>, timeout_ms: u64) -> Vec<LogTuple> {
    let wait_dur = Duration::from_millis(timeout_ms.clamp(1, 5000));
    py.allow_threads(move || {
        let q = queue();
        let mut guard = q.entries.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_empty() {
            let (new_guard, _) = q
                .notify
                .wait_timeout(guard, wait_dur)
                .unwrap_or_else(|e| e.into_inner());
            guard = new_guard;
        }
        guard.drain(..).collect()
    })
}

/// Enqueues a trace entry from Python/tests through the exact same Rust queue.
#[pyfunction]
pub fn emit_rust_log_rs(level: &str, target: &str, message: &str) {
    log_entry(level, target, message);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_pushes_bounds_and_drains() {
        let _ = drain_internal();
        for i in 0..(MAX_QUEUED_LOGS + 10) {
            log_entry("warn", "Rust.Test", format!("msg-{i}"));
        }
        let drained = drain_internal();
        assert_eq!(drained.len(), MAX_QUEUED_LOGS);
        assert_eq!(drained[0].0, "WARNING");
        assert_eq!(drained[0].1, "Rust.Test");
        assert_eq!(drained[0].2, "msg-10");
        assert!(drain_internal().is_empty());
    }
}
