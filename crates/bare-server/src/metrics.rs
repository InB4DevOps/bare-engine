//! Zero-dependency Prometheus metrics (`GET /metrics`, text exposition format 0.0.4).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::monitor::Monitor;
use crate::power::{EnergyMeter, EnergySample};
use crate::{GenerateParams, GenerateStats, InferenceBackend, StreamEvent};

pub const METRICS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// A gauge holding an `f64` as its bit pattern.
#[derive(Default)]
struct GaugeF64(AtomicU64);

impl GaugeF64 {
    fn set(&self, v: f64) {
        self.0.store(v.to_bits(), Ordering::Relaxed);
    }
    fn get(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Relaxed))
    }
}

#[derive(Default)]
pub struct ServerMetrics {
    pub(crate) monitor: Arc<Monitor>,
    requests_total: AtomicU64,
    request_errors_total: AtomicU64,
    tokens_generated_total: AtomicU64,
    prompt_tokens_total: AtomicU64,
    prefix_cached_tokens_total: AtomicU64,
    ssd_spills_total: AtomicU64,
    ssd_restores_total: AtomicU64,
    active_requests: AtomicU64,
    prefix_cache_hits_total: AtomicU64,
    prefix_cache_misses_total: AtomicU64,
    refusal_guard_nudges_total: AtomicU64,
    refusal_guard_stops_total: AtomicU64,
    last_decode_tok_s: GaugeF64,
    last_ttft_ms: GaugeF64,
    dspark_accept_rate_pct: GaugeF64,
    last_mean_k: GaugeF64,
    /// Jobs inside the current `run_batch`. Decode energy is reported only while this stays at 1.
    pub(crate) generations: GenerationGate,
    energy_meter: Mutex<Option<Arc<dyn EnergyMeter>>>,
}

/// Active-generation counter plus an epoch that moves on every enter and leave.
///
/// A decode that sees `active != 1`, or an epoch change between its first output and
/// finish, shared the GPU with another job. Those requests omit per-request joules.
#[derive(Default)]
pub(crate) struct GenerationGate {
    active: AtomicUsize,
    epoch: AtomicU64,
}

#[derive(Clone, Copy)]
pub(crate) struct OverlapStamp {
    pub(crate) active: usize,
    pub(crate) epoch: u64,
}

pub(crate) struct GenerationGuard<'a> {
    gate: &'a GenerationGate,
    count: usize,
}

impl GenerationGate {
    pub(crate) fn enter_many(&self, count: usize) -> GenerationGuard<'_> {
        if count > 0 {
            self.active.fetch_add(count, Ordering::SeqCst);
            self.epoch.fetch_add(1, Ordering::SeqCst);
        }
        GenerationGuard { gate: self, count }
    }

    pub(crate) fn stamp(&self) -> OverlapStamp {
        loop {
            let epoch = self.epoch.load(Ordering::SeqCst);
            let active = self.active.load(Ordering::SeqCst);
            if self.epoch.load(Ordering::SeqCst) == epoch {
                return OverlapStamp { active, epoch };
            }
        }
    }

    pub(crate) fn overlapped(&self, stamp: OverlapStamp) -> bool {
        let now = self.stamp();
        stamp.active != 1 || now.active != 1 || stamp.epoch != now.epoch
    }
}

impl Drop for GenerationGuard<'_> {
    fn drop(&mut self) {
        if self.count == 0 {
            return;
        }
        self.gate.active.fetch_sub(self.count, Ordering::SeqCst);
        self.gate.epoch.fetch_add(1, Ordering::SeqCst);
    }
}

pub(crate) struct ActiveRequests<'a> {
    gauge: &'a AtomicU64,
    count: u64,
}

impl Drop for ActiveRequests<'_> {
    fn drop(&mut self) {
        self.gauge.fetch_sub(self.count, Ordering::Relaxed);
    }
}

impl ServerMetrics {
    pub(crate) fn active(&self, count: usize) -> ActiveRequests<'_> {
        let count = count as u64;
        self.active_requests.fetch_add(count, Ordering::Relaxed);
        ActiveRequests { gauge: &self.active_requests, count }
    }

    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn set_energy_meter(&self, meter: Arc<dyn EnergyMeter>) {
        *self.energy_meter.lock().unwrap() = Some(meter);
    }

    pub(crate) fn sample_energy(&self) -> Option<EnergySample> {
        if let Some(meter) = self.energy_meter.lock().unwrap().clone() {
            return meter.read();
        }
        self.monitor.sample_gpu_energy()
    }

    pub(crate) fn integrate_energy(&self, t0: Instant, t1: Instant) -> Option<f64> {
        if let Some(meter) = self.energy_meter.lock().unwrap().clone() {
            return meter.trapezoid_joules(t0, t1);
        }
        self.monitor.integrate_gpu_joules(t0, t1)
    }

    /// Records an asynchronous / post-response `.bssd` L2 spill completed after `[DONE]`.
    pub fn record_ssd_spill(&self) {
        self.ssd_spills_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one finished generation request.
    pub fn record(&self, res: &Result<GenerateStats, String>) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        let s = match res {
            Ok(s) => s,
            Err(_) => {
                self.request_errors_total.fetch_add(1, Ordering::Relaxed);
                return;
            }
        };
        self.tokens_generated_total.fetch_add(s.completion_tokens as u64, Ordering::Relaxed);
        self.prompt_tokens_total.fetch_add(s.prompt_tokens as u64, Ordering::Relaxed);
        self.prefix_cached_tokens_total.fetch_add(s.cached_tokens as u64, Ordering::Relaxed);
        self.ssd_spills_total.fetch_add(u64::from(s.ssd_spilled), Ordering::Relaxed);
        self.ssd_restores_total.fetch_add(u64::from(s.ssd_restored), Ordering::Relaxed);
        match s.prefix_cache_hit {
            Some(true) => self.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed),
            Some(false) => self.prefix_cache_misses_total.fetch_add(1, Ordering::Relaxed),
            None => 0,
        };
        if let Some(v) = s.decode_tok_s {
            self.last_decode_tok_s.set(v);
        }
        if let Some(v) = s.ttft_ms {
            self.last_ttft_ms.set(v);
        }
        if let Some(v) = s.accept_rate_pct {
            self.dspark_accept_rate_pct.set(v);
        }
        if let Some(v) = s.mean_k {
            self.last_mean_k.set(v);
        }
    }

    pub(crate) fn record_refusal_guard(&self, stopped: bool) {
        let counter = if stopped { &self.refusal_guard_stops_total } else { &self.refusal_guard_nudges_total };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// Renders the Prometheus text exposition, reading `MemAvailable` live.
    pub fn render(&self) -> String {
        self.render_with_mem(read_mem_available_bytes())
    }

    pub fn render_with_mem(&self, mem_available: Option<u64>) -> String {
        let mut out = String::with_capacity(2048);
        let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let mut counter = |name: &str, help: &str, v: u64| {
            let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} counter\n{name} {v}\n");
        };
        counter("bare_requests_total", "Generation requests processed.", load(&self.requests_total));
        counter("bare_request_errors_total", "Generation requests that failed.", load(&self.request_errors_total));
        counter("bare_tokens_generated_total", "Completion tokens generated.", load(&self.tokens_generated_total));
        counter("bare_prompt_tokens_total", "Prompt tokens received.", load(&self.prompt_tokens_total));
        counter("bare_prefix_cached_tokens_total", "Prompt tokens served from a cached prefix.", load(&self.prefix_cached_tokens_total));
        counter("bare_ssd_spills_total", "Generations that wrote a prefix to SSD.", load(&self.ssd_spills_total));
        counter("bare_ssd_restores_total", "Generations that restored a prefix from SSD.", load(&self.ssd_restores_total));
        counter("bare_prefix_cache_hits_total", "Requests that reused a cached KV prefix.", load(&self.prefix_cache_hits_total));
        counter("bare_prefix_cache_misses_total", "Requests that found no reusable KV prefix.", load(&self.prefix_cache_misses_total));
        counter("bare_refusal_guard_nudges_total", "Requests nudged after repeated tool refusals.", load(&self.refusal_guard_nudges_total));
        counter("bare_refusal_guard_stops_total", "Requests stopped after repeated tool refusals.", load(&self.refusal_guard_stops_total));
        let mut gauge = |name: &str, help: &str, v: f64| {
            let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} gauge\n{name} {}\n", fmt_f64(v));
        };
        gauge("bare_active_requests", "Requests running on the inference worker.", load(&self.active_requests) as f64);
        gauge("bare_last_decode_tok_s", "Decode throughput of the last request (tokens/s).", self.last_decode_tok_s.get());
        gauge("bare_last_ttft_ms", "Time to first token of the last request (ms).", self.last_ttft_ms.get());
        gauge("bare_dspark_accept_rate_pct", "DSpark draft acceptance of the last speculative request (%).", self.dspark_accept_rate_pct.get());
        gauge("bare_last_mean_k", "Mean speculative draft length of the last request.", self.last_mean_k.get());
        if let Some(m) = mem_available {
            gauge("bare_mem_available_bytes", "Host MemAvailable from /proc/meminfo (bytes).", m as f64);
        }
        out
    }
}

/// Prometheus floats: plain decimal, `NaN`/`+Inf`/`-Inf` spelled out.
fn fmt_f64(v: f64) -> String {
    if v.is_nan() {
        String::from("NaN")
    } else if v.is_infinite() {
        String::from(if v > 0.0 { "+Inf" } else { "-Inf" })
    } else if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

pub fn read_mem_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_mem_available(&text)
}

fn parse_mem_available(text: &str) -> Option<u64> {
    parse_meminfo_bytes(text, "MemAvailable:")
}

pub(crate) fn parse_meminfo_bytes(text: &str, key: &str) -> Option<u64> {
    let value = text.lines().find_map(|line| line.strip_prefix(key))?;
    let kb: u64 = value.split_whitespace().next()?.parse().ok()?;
    kb.checked_mul(1024)
}

/// Forwards to a backend and records each request's stats.
pub struct MetricsBackend<'a> {
    pub inner: &'a mut dyn InferenceBackend,
    pub metrics: &'a ServerMetrics,
}

impl InferenceBackend for MetricsBackend<'_> {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        let res = self.inner.generate_stream(params, on_event);
        self.metrics.record(&res);
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal Prometheus text-format checker: every sample belongs to a declared
    /// family, HELP precedes TYPE, names are legal and values parse as floats.
    fn validate_prometheus(text: &str) -> Vec<(String, f64)> {
        let legal = |n: &str| {
            !n.is_empty()
                && n.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_' || c == ':')
                && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
        };
        let mut typed: Vec<(String, String)> = Vec::new();
        let mut last_help: Option<String> = None;
        let mut samples = Vec::new();
        assert!(text.ends_with('\n'), "exposition must end with a newline");
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("# HELP ") {
                let name = rest.split(' ').next().unwrap();
                assert!(legal(name), "bad HELP name {name}");
                last_help = Some(name.to_string());
            } else if let Some(rest) = line.strip_prefix("# TYPE ") {
                let mut it = rest.split(' ');
                let (name, kind) = (it.next().unwrap(), it.next().unwrap());
                assert_eq!(last_help.as_deref(), Some(name), "TYPE {name} must follow its HELP");
                assert!(matches!(kind, "counter" | "gauge"), "bad TYPE {kind}");
                assert!(!typed.iter().any(|(n, _)| n == name), "duplicate family {name}");
                typed.push((name.to_string(), kind.to_string()));
            } else {
                let mut it = line.split(' ');
                let (name, value) = (it.next().unwrap(), it.next().expect("sample needs a value"));
                assert!(it.next().is_none(), "unexpected tokens in {line}");
                let (fam, kind) = typed.last().expect("sample before TYPE");
                assert_eq!(name, fam, "sample {name} outside its family");
                let v: f64 = match value {
                    "NaN" => f64::NAN,
                    "+Inf" => f64::INFINITY,
                    "-Inf" => f64::NEG_INFINITY,
                    other => other.parse().unwrap_or_else(|_| panic!("bad value {other}")),
                };
                if kind == "counter" {
                    assert!(name.ends_with("_total") && v >= 0.0, "counter {name}");
                }
                samples.push((name.to_string(), v));
            }
        }
        samples
    }

    #[test]
    fn renders_valid_prometheus_text() {
        let m = ServerMetrics::new();
        m.record(&Ok(GenerateStats {
            prompt_tokens: 2103,
            cached_tokens: 18,
            ssd_spilled: true,
            ssd_restored: true,
            completion_tokens: 512,
            finish_reason: String::from("length"),
            ttft_ms: Some(5848.75),
            decode_tok_s: Some(73.74),
            accept_rate_pct: Some(86.1),
            mean_k: Some(6.91),
            prefix_cache_hit: Some(false),
            reasoning_tokens: Some(37),
        }));
        m.record(&Ok(GenerateStats {
            prompt_tokens: 40,
            completion_tokens: 8,
            prefix_cache_hit: Some(true),
            ..Default::default()
        }));
        m.record(&Err(String::from("boom")));
        m.record_refusal_guard(false);
        m.record_refusal_guard(false);
        m.record_refusal_guard(true);

        let active = m.active(2);
        let text = m.render_with_mem(Some(46 * 1024 * 1024 * 1024));
        let samples = validate_prometheus(&text);
        let get = |n: &str| samples.iter().find(|(k, _)| k == n).map(|(_, v)| *v).unwrap();
        assert_eq!(get("bare_requests_total"), 3.0);
        assert_eq!(get("bare_prefix_cached_tokens_total"), 18.0);
        assert_eq!(get("bare_ssd_spills_total"), 1.0);
        assert_eq!(get("bare_ssd_restores_total"), 1.0);
        assert_eq!(get("bare_active_requests"), 2.0);
        drop(active);
        assert!(m.render().contains("bare_active_requests 0\n"));
        assert_eq!(get("bare_request_errors_total"), 1.0);
        assert_eq!(get("bare_refusal_guard_nudges_total"), 2.0);
        assert_eq!(get("bare_refusal_guard_stops_total"), 1.0);
        assert_eq!(get("bare_tokens_generated_total"), 520.0);
        assert_eq!(get("bare_prompt_tokens_total"), 2143.0);
        assert_eq!(get("bare_prefix_cache_hits_total"), 1.0);
        assert_eq!(get("bare_prefix_cache_misses_total"), 1.0);
        assert_eq!(get("bare_last_decode_tok_s"), 73.74);
        assert_eq!(get("bare_last_ttft_ms"), 5848.75);
        assert_eq!(get("bare_dspark_accept_rate_pct"), 86.1);
        assert_eq!(get("bare_last_mean_k"), 6.91);
        assert_eq!(get("bare_mem_available_bytes"), 46.0 * 1024.0 * 1024.0 * 1024.0);
        // Live render also works and stays valid.
        validate_prometheus(&m.render());
    }

    #[test]
    fn parses_mem_available() {
        let sample = "MemTotal:       126877696 kB\nMemAvailable:   40894464 kB\n";
        assert_eq!(parse_mem_available(sample), Some(40_894_464 * 1024));
        assert_eq!(parse_mem_available("MemTotal: 1 kB\n"), None);
    }
}
