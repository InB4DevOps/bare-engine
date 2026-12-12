//! Optional GPU power and cumulative energy telemetry.
//!
//! NVML is initialized once per process. Request threads and the sampler share that
//! device through a mutex; a `millijoules` read on the open handle does not reload
//! the driver.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
use std::thread;

/// Hardware counter: `nvmlDeviceGetTotalEnergyConsumption` delta, in joules.
pub(crate) const NVML_INTEGRATED: &str = "nvml_integrated";
/// Power samples integrated with the trapezoidal rule.
pub(crate) const NVML_TRAPEZOIDAL: &str = "nvml_trapezoidal";

/// One point on a monotonic energy clock.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EnergySample {
    pub at: Instant,
    pub millijoules: Option<u64>,
    pub method: &'static str,
}

/// Cumulative energy source. Tests inject a scripted clock; production reads NVML.
pub(crate) trait EnergyMeter: Send + Sync {
    fn read(&self) -> Option<EnergySample>;

    /// Joules over `[t0, t1]` when the hardware counter is unavailable.
    fn trapezoid_joules(&self, t0: Instant, t1: Instant) -> Option<f64> {
        let _ = (t0, t1);
        None
    }
}

/// Pops scripted `(Instant, millijoules)` readings so tests need no GPU.
#[cfg(test)]
pub(crate) struct ScriptedMeter {
    samples: Mutex<VecDeque<EnergySample>>,
    trapezoid: Option<f64>,
}

#[cfg(test)]
impl ScriptedMeter {
    pub(crate) fn integrated(samples: impl IntoIterator<Item = EnergySample>) -> Self {
        Self {
            samples: Mutex::new(samples.into_iter().collect()),
            trapezoid: None,
        }
    }

    pub(crate) fn trapezoidal(samples: impl IntoIterator<Item = EnergySample>, joules: f64) -> Self {
        Self {
            samples: Mutex::new(samples.into_iter().collect()),
            trapezoid: Some(joules),
        }
    }
}

#[cfg(test)]
impl EnergyMeter for ScriptedMeter {
    fn read(&self) -> Option<EnergySample> {
        self.samples.lock().unwrap().pop_front()
    }

    fn trapezoid_joules(&self, _t0: Instant, _t1: Instant) -> Option<f64> {
        self.trapezoid
    }
}

thread_local! {
    static ENERGY_METER_OVERRIDE: Cell<Option<Arc<dyn EnergyMeter>>> = Cell::new(None);
}

/// Clears a test meter installed for the next `serve_connections` on this thread.
#[cfg(test)]
pub(crate) struct EnergyMeterGuard;

#[cfg(test)]
impl Drop for EnergyMeterGuard {
    fn drop(&mut self) {
        ENERGY_METER_OVERRIDE.with(|slot| slot.set(None));
    }
}

/// The next server created on this thread reads `meter` instead of NVML.
#[cfg(test)]
pub(crate) fn override_energy_meter(meter: Arc<dyn EnergyMeter>) -> EnergyMeterGuard {
    ENERGY_METER_OVERRIDE.with(|slot| slot.set(Some(meter)));
    EnergyMeterGuard
}

pub(crate) fn take_energy_meter_override() -> Option<Arc<dyn EnergyMeter>> {
    ENERGY_METER_OVERRIDE.with(|slot| slot.take())
}

/// Joules from power samples in milliwatts, trapezoidal over `[t0, t1]`.
///
/// `samples` must cover both endpoints. Milliwatts × seconds = millijoules.
pub(crate) fn trapezoid_joules(samples: &[(Instant, u32)], t0: Instant, t1: Instant) -> Option<f64> {
    if t1.checked_duration_since(t0).is_none_or(|dt| dt.is_zero()) {
        return None;
    }
    let p0 = power_at(samples, t0)?;
    let p1 = power_at(samples, t1)?;
    let mut points = Vec::with_capacity(samples.len() + 2);
    points.push((t0, p0));
    for &(at, milliwatts) in samples {
        if at > t0 && at < t1 {
            points.push((at, milliwatts as f64));
        }
    }
    points.push((t1, p1));
    let mut millijoules = 0.0;
    for pair in points.windows(2) {
        let dt = pair[1].0.checked_duration_since(pair[0].0)?.as_secs_f64();
        millijoules += (pair[0].1 + pair[1].1) * 0.5 * dt;
    }
    (millijoules.is_finite() && millijoules > 0.0).then_some(millijoules / 1000.0)
}

fn power_at(samples: &[(Instant, u32)], t: Instant) -> Option<f64> {
    let (first, last) = (samples.first()?.0, samples.last()?.0);
    if t < first || t > last {
        return None;
    }
    // First sample strictly after `t`; the previous one is at or before `t`.
    let idx = samples.partition_point(|(at, _)| *at <= t);
    let (left_at, left_mw) = samples[idx - 1];
    if left_at == t || idx == samples.len() {
        return Some(left_mw as f64);
    }
    let (right_at, right_mw) = samples[idx];
    let span = right_at.checked_duration_since(left_at)?.as_secs_f64();
    if span <= 0.0 {
        return Some(left_mw as f64);
    }
    let frac = t.checked_duration_since(left_at)?.as_secs_f64() / span;
    Some(left_mw as f64 + (right_mw as f64 - left_mw as f64) * frac)
}

#[cfg(target_os = "linux")]
const SAMPLE_INTERVAL: Duration = Duration::from_secs(1);
#[cfg(target_os = "linux")]
const MAX_SAMPLE_AGE: Duration = Duration::from_secs(3);
#[cfg(target_os = "linux")]
const RING_CAP: usize = 256;

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct Reading {
    at: Instant,
    milliwatts: u32,
}

#[cfg(target_os = "linux")]
type SampleCache = Arc<Mutex<Option<Reading>>>;

#[cfg(target_os = "linux")]
struct PowerState {
    latest: SampleCache,
    ring: Arc<Mutex<VecDeque<Reading>>>,
}

#[cfg(target_os = "linux")]
#[derive(Default)]
pub(crate) struct GpuPower {
    cache: OnceLock<Option<PowerState>>,
}

#[cfg(target_os = "linux")]
impl GpuPower {
    pub(crate) fn milliwatts(&self) -> Option<u32> {
        let state = self.state()?;
        let cached = state.latest.lock().ok()?;
        cached
            .as_ref()
            .filter(|reading| reading.at.elapsed() <= MAX_SAMPLE_AGE)
            .map(|reading| reading.milliwatts)
    }

    /// Cumulative GPU energy since driver load, in millijoules.
    pub(crate) fn millijoules(&self) -> Option<u64> {
        let _ = self;
        read_shared_millijoules()
    }

    /// Hardware counter when the device supports it, otherwise a trapezoid anchor.
    pub(crate) fn sample(&self) -> Option<EnergySample> {
        shared_device()?;
        let at = Instant::now();
        if let Some(millijoules) = self.millijoules() {
            return Some(EnergySample {
                at,
                millijoules: Some(millijoules),
                method: NVML_INTEGRATED,
            });
        }
        self.record_power_sample();
        Some(EnergySample {
            at,
            millijoules: None,
            method: NVML_TRAPEZOIDAL,
        })
    }

    pub(crate) fn trapezoid_joules(&self, t0: Instant, t1: Instant) -> Option<f64> {
        let state = self.state()?;
        let ring = state.ring.lock().ok()?;
        let samples: Vec<(Instant, u32)> = ring.iter().map(|reading| (reading.at, reading.milliwatts)).collect();
        trapezoid_joules(&samples, t0, t1)
    }

    fn state(&self) -> Option<&PowerState> {
        self.cache.get_or_init(Self::start).as_ref()
    }

    fn start() -> Option<PowerState> {
        shared_device()?;
        let latest = Arc::new(Mutex::new(None));
        let ring = Arc::new(Mutex::new(VecDeque::new()));
        let reader_latest = Arc::downgrade(&latest);
        let reader_ring = Arc::clone(&ring);
        thread::Builder::new()
            .name("bare-gpu-power".into())
            .spawn(move || {
                while let Some(latest) = reader_latest.upgrade() {
                    if let Some(reading) = read_power() {
                        *latest.lock().unwrap() = Some(reading);
                        push_reading(&reader_ring, reading);
                    }
                    drop(latest);
                    thread::sleep(SAMPLE_INTERVAL);
                }
            })
            .ok()?;
        Some(PowerState { latest, ring })
    }

    fn record_power_sample(&self) {
        let Some(state) = self.state() else {
            return;
        };
        let Some(reading) = read_power() else {
            return;
        };
        if let Ok(mut latest) = state.latest.lock() {
            *latest = Some(reading);
        }
        push_reading(&state.ring, reading);
    }
}

#[cfg(target_os = "linux")]
fn push_reading(ring: &Mutex<VecDeque<Reading>>, reading: Reading) {
    let Ok(mut ring) = ring.lock() else {
        return;
    };
    ring.push_back(reading);
    while ring.len() > RING_CAP {
        ring.pop_front();
    }
}

#[cfg(target_os = "linux")]
fn read_power() -> Option<Reading> {
    let milliwatts = shared_device()?.lock().ok()?.milliwatts()?;
    Some(Reading { at: Instant::now(), milliwatts })
}

#[cfg(target_os = "linux")]
fn read_shared_millijoules() -> Option<u64> {
    shared_device()?.lock().ok()?.read_millijoules()
}

#[cfg(target_os = "linux")]
use libloading::Library;
#[cfg(target_os = "linux")]
use std::ffi::{c_int, c_uint, c_ulonglong, c_void};

#[cfg(target_os = "linux")]
type DeviceHandle = *mut c_void;
#[cfg(target_os = "linux")]
type NvmlStatus = c_int;
#[cfg(target_os = "linux")]
type PowerUsage = unsafe extern "C" fn(DeviceHandle, *mut c_uint) -> NvmlStatus;
#[cfg(target_os = "linux")]
type TotalEnergy = unsafe extern "C" fn(DeviceHandle, *mut c_ulonglong) -> NvmlStatus;
#[cfg(target_os = "linux")]
type NvmlLifecycle = unsafe extern "C" fn() -> NvmlStatus;
#[cfg(target_os = "linux")]
type DeviceByIndex = unsafe extern "C" fn(c_uint, *mut DeviceHandle) -> NvmlStatus;

#[cfg(target_os = "linux")]
struct NvmlDevice {
    device: DeviceHandle,
    power_usage: PowerUsage,
    total_energy: Option<TotalEnergy>,
    /// Set once a counter read is missing or rejected, so later calls stay on the fallback.
    energy_disabled: bool,
    shutdown: NvmlLifecycle,
    _library: Library,
}

#[cfg(target_os = "linux")]
// SAFETY: NVML device handles may be used from any thread. Every call takes the
// process-wide mutex, the `Library` stays loaded until this value drops, and
// `nvmlShutdown` runs only from `Drop` after that mutex is released for the last time.
unsafe impl Send for NvmlDevice {}

#[cfg(target_os = "linux")]
fn shared_device() -> Option<Arc<Mutex<NvmlDevice>>> {
    static DEVICE: OnceLock<Option<Arc<Mutex<NvmlDevice>>>> = OnceLock::new();
    DEVICE
        .get_or_init(|| NvmlDevice::open().map(|device| Arc::new(Mutex::new(device))))
        .clone()
}

#[cfg(target_os = "linux")]
impl NvmlDevice {
    fn open() -> Option<Self> {
        // SAFETY: the NVIDIA driver exports these symbols with the declared C ABI.
        // The library stays loaded through the last call, including shutdown.
        unsafe {
            let library = Library::new("libnvidia-ml.so.1").ok()?;
            let init = *library.get::<NvmlLifecycle>(b"nvmlInit_v2\0").ok()?;
            let shutdown = *library.get::<NvmlLifecycle>(b"nvmlShutdown\0").ok()?;
            let handle = *library
                .get::<DeviceByIndex>(b"nvmlDeviceGetHandleByIndex_v2\0")
                .ok()?;
            let power_usage = *library.get::<PowerUsage>(b"nvmlDeviceGetPowerUsage\0").ok()?;
            let total_energy = library
                .get::<TotalEnergy>(b"nvmlDeviceGetTotalEnergyConsumption\0")
                .ok()
                .map(|symbol| *symbol);
            if init() != 0 {
                return None;
            }
            let mut nvml = Self {
                device: std::ptr::null_mut(),
                power_usage,
                total_energy,
                energy_disabled: false,
                shutdown,
                _library: library,
            };
            // Bare targets the machine's single NVIDIA device.
            if handle(0, &mut nvml.device) != 0 || nvml.device.is_null() {
                return None;
            }
            Some(nvml)
        }
    }

    fn milliwatts(&self) -> Option<u32> {
        let mut power = 0;
        // SAFETY: the device is initialized and `power` is a writable NVML output.
        (unsafe { (self.power_usage)(self.device, &mut power) } == 0).then_some(power)
    }

    fn read_millijoules(&mut self) -> Option<u64> {
        if self.energy_disabled {
            return None;
        }
        let Some(read) = self.total_energy else {
            self.energy_disabled = true;
            return None;
        };
        let mut millijoules = 0;
        // SAFETY: the device is initialized and `millijoules` is a writable NVML output.
        if unsafe { read(self.device, &mut millijoules) } != 0 {
            self.energy_disabled = true;
            return None;
        }
        Some(millijoules)
    }
}

#[cfg(target_os = "linux")]
impl Drop for NvmlDevice {
    fn drop(&mut self) {
        // SAFETY: construction follows a successful init and the library is still loaded.
        unsafe { (self.shutdown)() };
    }
}

/// One-shot NVML sample for CLI tools that are not the serving process.
#[cfg(target_os = "linux")]
pub struct GpuPowerReader;

#[cfg(target_os = "linux")]
impl GpuPowerReader {
    /// Current device power in milliwatts, when the NVIDIA driver reports it.
    pub fn milliwatts() -> Option<u32> {
        shared_device()?.lock().ok()?.milliwatts()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::ServerMetrics;
    use crate::scheduler::{BatchRequest, ServerChunk};
    use crate::{
        serve_connections, GenerateParams, GenerateStats, InferenceBackend, ServeConfig, StreamEvent,
    };
    use serde_json::{json, Value};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;
    use std::time::Duration;

    fn pair(start_mj: u64, end_mj: u64) -> Vec<EnergySample> {
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(1);
        vec![
            EnergySample { at: t0, millijoules: Some(start_mj), method: NVML_INTEGRATED },
            EnergySample { at: t1, millijoules: Some(end_mj), method: NVML_INTEGRATED },
        ]
    }

    fn assert_integrated(usage: &Value) {
        assert_eq!(usage["decode_gpu_joules"], 40.0);
        assert_eq!(usage["decode_gpu_watts"], 40.0);
        assert_eq!(usage["gpu_tok_per_j"], 2.5);
        assert_eq!(usage["gpu_energy_method"], "nvml_integrated");
    }

    fn recv_energy(response: &crate::scheduler::ConnectionEvents) -> Option<crate::scheduler::DecodeGpuEnergy> {
        loop {
            match response.receiver.try_recv().unwrap() {
                ServerChunk::Event(_, _) | ServerChunk::Count(_) => continue,
                ServerChunk::Finished(_, Ok(_), energy) => return energy,
                ServerChunk::Finished(_, Err(error), _) => panic!("generation failed: {error}"),
            }
        }
    }

    fn assert_energy_absent(usage: &Value) {
        for key in ["decode_gpu_joules", "decode_gpu_watts", "gpu_tok_per_j", "gpu_energy_method"] {
            assert!(usage.get(key).is_none(), "{key} leaked into {usage}");
        }
    }

    struct EnergyBackend {
        completion_tokens: usize,
    }

    impl InferenceBackend for EnergyBackend {
        fn model_id(&self) -> &str {
            "energy-fixture"
        }

        fn generate_stream(
            &mut self,
            _params: &GenerateParams,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            on_event(StreamEvent::Content("ok".into()));
            Ok(GenerateStats {
                prompt_tokens: 4,
                completion_tokens: self.completion_tokens,
                finish_reason: "stop".into(),
                ..Default::default()
            })
        }
    }

    fn post_chat(body: Value, completion_tokens: usize, meter: Arc<dyn EnergyMeter>) -> String {
        let _guard = override_energy_meter(meter);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let (socket, _) = listener.accept().unwrap();
        let payload = body.to_string();
        write!(
            client,
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{payload}",
            payload.len()
        )
        .unwrap();
        serve_connections(
            [Ok(socket)],
            EnergyBackend { completion_tokens },
            ServeConfig::default(),
        )
        .unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        response
    }

    fn usage_of(response: &str, stream: bool) -> Value {
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        if stream {
            let mut usage = None;
            for line in response.lines() {
                let Some(data) = line.strip_prefix("data: ") else {
                    continue;
                };
                if data == "[DONE]" {
                    continue;
                }
                let chunk: Value = serde_json::from_str(data).unwrap();
                if chunk.get("usage").is_some() {
                    usage = Some(chunk["usage"].clone());
                }
            }
            usage.expect("SSE usage chunk")
        } else {
            let body = response.split_once("\r\n\r\n").unwrap().1;
            serde_json::from_str::<Value>(body).unwrap()["usage"].clone()
        }
    }

    #[test]
    fn trapezoid_integrates_milliwatts_over_the_interval() {
        let t0 = Instant::now();
        let mid = t0 + Duration::from_millis(500);
        let t1 = t0 + Duration::from_secs(1);
        let joules = trapezoid_joules(&[(t0, 10_000), (mid, 10_000), (t1, 30_000)], t0, t1).unwrap();
        assert_eq!(joules, 15.0);
        assert_eq!(trapezoid_joules(&[(t0, 40_000), (t1, 40_000)], t0, t1), Some(40.0));
        assert!(trapezoid_joules(&[(mid, 40_000)], t0, t1).is_none());
        assert!(trapezoid_joules(&[(t0, 40_000), (t1, 40_000)], t0, t0).is_none());
    }

    #[test]
    fn scripted_counter_fills_usage_for_one_exclusive_decode() {
        let metrics = Arc::new(ServerMetrics::new());
        metrics.set_energy_meter(Arc::new(ScriptedMeter::integrated(pair(0, 40_000))));
        let _generation = metrics.generations.enter_many(1);
        let (job, response) =
            BatchRequest::channel(GenerateParams::default(), 1, false, metrics.clone());
        assert!(job.event(0, StreamEvent::OutputTokens(1)));
        assert!(job.finish(
            0,
            Ok(GenerateStats { completion_tokens: 101, ..Default::default() })
        ));
        let energy = recv_energy(&response).expect("integrated decode energy");
        let stats = GenerateStats { completion_tokens: 101, ..Default::default() };
        let mut usage = json!({});
        crate::add_generation_metrics(&mut usage, &stats, Some(&energy));
        assert_integrated(&usage);
    }

    #[test]
    fn scripted_trapezoid_uses_the_fallback_method() {
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(1);
        let meter = ScriptedMeter::trapezoidal(
            [
                EnergySample { at: t0, millijoules: None, method: NVML_TRAPEZOIDAL },
                EnergySample { at: t1, millijoules: None, method: NVML_TRAPEZOIDAL },
            ],
            40.0,
        );
        let metrics = Arc::new(ServerMetrics::new());
        metrics.set_energy_meter(Arc::new(meter));
        let _generation = metrics.generations.enter_many(1);
        let (job, response) =
            BatchRequest::channel(GenerateParams::default(), 1, false, metrics.clone());
        assert!(job.event(
            0,
            StreamEvent::ToolCall {
                index: 0,
                id: "call_0".into(),
                name: "lookup".into(),
                arguments: "{}".into(),
            }
        ));
        assert!(job.finish(
            0,
            Ok(GenerateStats { completion_tokens: 101, ..Default::default() })
        ));
        let energy = recv_energy(&response).expect("trapezoidal decode energy");
        assert_eq!(energy.method, NVML_TRAPEZOIDAL);
        assert_eq!(energy.decode_gpu_joules, 40.0);
        assert_eq!(energy.gpu_tok_per_j, 2.5);
    }

    #[test]
    fn prefill_only_and_shared_gpu_omit_decode_energy() {
        let metrics = Arc::new(ServerMetrics::new());
        metrics.set_energy_meter(Arc::new(ScriptedMeter::integrated(pair(0, 40_000))));
        let _generation = metrics.generations.enter_many(1);
        let (job, response) =
            BatchRequest::channel(GenerateParams::default(), 1, false, metrics.clone());
        assert!(job.event(0, StreamEvent::Content(String::new())));
        assert!(job.event(0, StreamEvent::OutputTokens(0)));
        assert!(job.event(0, StreamEvent::Reasoning("a".into())));
        assert!(job.finish(
            0,
            Ok(GenerateStats { completion_tokens: 1, ..Default::default() })
        ));
        assert!(recv_energy(&response).is_none());

        let metrics = Arc::new(ServerMetrics::new());
        metrics.set_energy_meter(Arc::new(ScriptedMeter::integrated(pair(0, 40_000))));
        let _one = metrics.generations.enter_many(1);
        let _two = metrics.generations.enter_many(1);
        let (job, response) =
            BatchRequest::channel(GenerateParams::default(), 1, false, metrics.clone());
        assert!(job.event(0, StreamEvent::Content("ok".into())));
        assert!(job.finish(
            0,
            Ok(GenerateStats { completion_tokens: 101, ..Default::default() })
        ));
        assert!(recv_energy(&response).is_none());

        let metrics = Arc::new(ServerMetrics::new());
        metrics.set_energy_meter(Arc::new(ScriptedMeter::integrated(pair(0, 40_000))));
        let _generation = metrics.generations.enter_many(1);
        let (job, response) =
            BatchRequest::channel(GenerateParams::default(), 2, false, metrics.clone());
        assert!(job.event(0, StreamEvent::Content("ok".into())));
        assert!(job.finish(
            0,
            Ok(GenerateStats { completion_tokens: 101, ..Default::default() })
        ));
        assert!(recv_energy(&response).is_none());
    }

    #[test]
    fn http_usage_reports_integrated_decode_energy_and_omits_shared_or_prefill() {
        let meter = || Arc::new(ScriptedMeter::integrated(pair(10_000, 50_000))) as Arc<dyn EnergyMeter>;
        for stream in [true, false] {
            let response = post_chat(
                json!({"messages":[{"role":"user","content":"hi"}],"stream":stream}),
                101,
                meter(),
            );
            assert_integrated(&usage_of(&response, stream));
        }
        for stream in [true, false] {
            let response = post_chat(
                json!({"messages":[{"role":"user","content":"hi"}],"stream":stream}),
                1,
                meter(),
            );
            assert_energy_absent(&usage_of(&response, stream));
        }
        let response = post_chat(
            json!({
                "messages":[{"role":"user","content":"hi"}],
                "stream": false,
                "n": 2,
                "temperature": 0.7
            }),
            101,
            meter(),
        );
        assert_energy_absent(&usage_of(&response, false));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn gb10_reads_nonzero_millijoules_when_nvml_is_available() {
        match GpuPower::default().millijoules() {
            Some(millijoules) => assert!(millijoules > 0, "NVML total energy was zero"),
            None => eprintln!("skipping GB10 energy smoke test: NVML total energy is unavailable"),
        }
    }
}
