//! Bounded, stats-only telemetry for the serving dashboard.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::{metrics::parse_meminfo_bytes, GenerateStats};

pub const MONITOR_PATH: &str = "/telemetry/v1";
const RECENT_LIMIT: usize = 32;

#[derive(Debug, Deserialize, Serialize)]
pub struct MonitorSnapshot {
    pub instance_id: String,
    pub sample_ms: u64,
    pub model: String,
    pub output_tokens_total: u64,
    pub prefill_tokens_total: Option<u64>,
    pub active_requests: usize,
    pub queued_requests: usize,
    pub memory: Option<UnifiedMemory>,
    pub gpu_power_mw: Option<u32>,
    pub recent_requests: Vec<RecentRequest>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct UnifiedMemory {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

impl UnifiedMemory {
    fn read() -> Option<Self> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let total_bytes = parse_meminfo_bytes(&text, "MemTotal:")?;
        let available_bytes = parse_meminfo_bytes(&text, "MemAvailable:")?;
        (total_bytes > 0 && available_bytes <= total_bytes).then_some(Self {
            total_bytes,
            available_bytes,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestStatus {
    Done,
    Error,
    Cancelled,
    Rejected,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RecentRequest {
    pub finished_at_ms: u64,
    pub status: RequestStatus,
    pub prompt_tokens: Option<usize>,
    pub cached_tokens: Option<usize>,
    pub output_tokens: Option<usize>,
    pub decode_tok_s: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub duration_ms: u64,
}

#[derive(Default)]
struct Activity {
    queued: usize,
    active: usize,
    recent: VecDeque<RecentRequest>,
}

pub(crate) struct Monitor {
    started: Instant,
    instance_id: String,
    output_tokens: AtomicU64,
    prefilled_tokens: Arc<AtomicU64>,
    activity: Mutex<Activity>,
    #[cfg(target_os = "linux")]
    power: crate::power::GpuPower,
}

impl Default for Monitor {
    fn default() -> Self {
        static NEXT_INSTANCE: AtomicU64 = AtomicU64::new(0);
        let wall_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        Self {
            started: Instant::now(),
            instance_id: format!(
                "{}-{}-{}",
                std::process::id(),
                wall_time.as_nanos(),
                NEXT_INSTANCE.fetch_add(1, Relaxed),
            ),
            output_tokens: AtomicU64::new(0),
            prefilled_tokens: Arc::default(),
            activity: Mutex::default(),
            #[cfg(target_os = "linux")]
            power: crate::power::GpuPower::default(),
        }
    }
}

impl Monitor {
    pub(crate) fn prefill_counter(&self) -> Arc<AtomicU64> {
        self.prefilled_tokens.clone()
    }

    pub(crate) fn snapshot(&self, model: &str) -> MonitorSnapshot {
        let memory = UnifiedMemory::read();
        #[cfg(target_os = "linux")]
        let gpu_power_mw = self.power.milliwatts();
        #[cfg(not(target_os = "linux"))]
        let gpu_power_mw = None;
        let activity = self.activity.lock().unwrap();
        let prefilled = self.prefilled_tokens.load(Relaxed);
        MonitorSnapshot {
            instance_id: self.instance_id.clone(),
            sample_ms: self.started.elapsed().as_millis() as u64,
            model: model.to_owned(),
            output_tokens_total: self.output_tokens.load(Relaxed),
            prefill_tokens_total: (prefilled > 0).then_some(prefilled),
            active_requests: activity.active,
            queued_requests: activity.queued,
            memory,
            gpu_power_mw,
            recent_requests: activity.recent.iter().rev().cloned().collect(),
        }
    }

    pub(crate) fn request(
        self: &Arc<Self>,
        choices: usize,
        cancelled: Arc<AtomicBool>,
    ) -> MonitoredRequest {
        self.activity.lock().unwrap().queued += 1;
        MonitoredRequest {
            monitor: self.clone(),
            started: Instant::now(),
            cancelled,
            observed_output: AtomicU64::new(0),
            first_output_ms: OnceLock::new(),
            state: Mutex::new(RequestState {
                phase: Phase::Queued,
                choices: vec![false; choices],
                failed: false,
                cancelled: false,
                prompt: None,
                cached: None,
                output: None,
                rate: None,
                ttft: None,
            }),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Queued,
    Active,
    Finished,
}

struct RequestState {
    phase: Phase,
    choices: Vec<bool>,
    failed: bool,
    cancelled: bool,
    prompt: Option<usize>,
    cached: Option<usize>,
    output: Option<usize>,
    rate: Option<f64>,
    ttft: Option<f64>,
}

pub(crate) struct MonitoredRequest {
    monitor: Arc<Monitor>,
    started: Instant,
    cancelled: Arc<AtomicBool>,
    observed_output: AtomicU64,
    first_output_ms: OnceLock<f64>,
    state: Mutex<RequestState>,
}

impl MonitoredRequest {
    pub(crate) fn output(&self, tokens: usize) {
        if tokens > 0 {
            self.first_output_ms
                .get_or_init(|| self.started.elapsed().as_secs_f64() * 1000.0);
        }
        self.observed_output.fetch_add(tokens as u64, Relaxed);
        self.monitor.output_tokens.fetch_add(tokens as u64, Relaxed);
    }

    pub(crate) fn prefill(&self, tokens: usize) {
        self.monitor
            .prefilled_tokens
            .fetch_add(tokens as u64, Relaxed);
    }

    pub(crate) fn activate(&self) {
        let mut state = self.state.lock().unwrap();
        if state.phase == Phase::Queued {
            let mut activity = self.monitor.activity.lock().unwrap();
            activity.queued -= 1;
            activity.active += 1;
            state.phase = Phase::Active;
        }
    }

    pub(crate) fn prompt(&self, choice: usize, tokens: usize, cached: usize) {
        if choice == 0 {
            let mut state = self.state.lock().unwrap();
            state.prompt = Some(tokens);
            state.cached = Some(cached);
        }
    }

    pub(crate) fn finish(&self, choice: usize, result: &Result<GenerateStats, String>) {
        self.finish_choice(choice, Some(result));
    }

    pub(crate) fn cancel(&self, choice: usize) {
        self.finish_choice(choice, None);
    }

    fn finish_choice(&self, choice: usize, result: Option<&Result<GenerateStats, String>>) {
        let mut state = self.state.lock().unwrap();
        if state.phase == Phase::Finished || state.choices.get(choice) != Some(&false) {
            return;
        }
        state.choices[choice] = true;
        match result {
            Some(Ok(stats)) => {
                // Later choices can internally reuse the first choice's prompt.
                if choice == 0 {
                    state.prompt = Some(stats.prompt_tokens);
                    state.cached = Some(stats.cached_tokens);
                }
                *state.output.get_or_insert(0) += stats.completion_tokens;
                if state.choices.len() == 1 {
                    state.ttft = stats.ttft_ms.filter(|v| v.is_finite() && *v >= 0.0);
                    state.rate = stats.decode_tok_s.filter(|v| v.is_finite() && *v > 0.0);
                }
                if stats.finish_reason == "cancelled" {
                    state.cancelled = true;
                }
            }
            Some(Err(_)) => state.failed = true,
            None => state.cancelled = true,
        }
        if state.choices.iter().all(|&done| done) {
            let status = if state.failed {
                RequestStatus::Error
            } else if state.cancelled || self.cancelled.load(Relaxed) {
                RequestStatus::Cancelled
            } else {
                RequestStatus::Done
            };
            self.publish(&mut state, status);
        }
    }

    pub(crate) fn reject(&self) {
        let mut state = self.state.lock().unwrap();
        self.publish(&mut state, RequestStatus::Rejected);
    }

    fn publish(&self, state: &mut RequestState, status: RequestStatus) {
        let mut activity = self.monitor.activity.lock().unwrap();
        match state.phase {
            Phase::Queued => activity.queued -= 1,
            Phase::Active => activity.active -= 1,
            Phase::Finished => return,
        }
        state.phase = Phase::Finished;
        if activity.recent.len() == RECENT_LIMIT {
            activity.recent.pop_front();
        }
        let observed = self.observed_output.load(Relaxed) as usize;
        let output = match state.output {
            Some(finished) => Some(finished.max(observed)),
            None => (observed > 0).then_some(observed),
        };
        activity.recent.push_back(RecentRequest {
            finished_at_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64,
            status,
            prompt_tokens: state.prompt,
            cached_tokens: state.cached,
            output_tokens: output,
            decode_tok_s: state.rate,
            ttft_ms: state.ttft.or_else(|| self.first_output_ms.get().copied()),
            duration_ms: self.started.elapsed().as_millis() as u64,
        });
    }
}

impl Drop for MonitoredRequest {
    fn drop(&mut self) {
        let mut state = self.state.lock().unwrap();
        if state.phase != Phase::Finished {
            let cancelled = state.cancelled || self.cancelled.load(Relaxed);
            let status = if cancelled && !state.failed && !std::thread::panicking() {
                RequestStatus::Cancelled
            } else {
                RequestStatus::Error
            };
            self.publish(&mut state, status);
        }
    }
}
