//! Optional GB10 power telemetry. Only the sampler thread calls the driver.

use libloading::Library;
use std::ffi::{c_int, c_uint, c_void};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

const SAMPLE_INTERVAL: Duration = Duration::from_secs(1);
const MAX_SAMPLE_AGE: Duration = Duration::from_secs(3);

struct Reading {
    at: Instant,
    milliwatts: u32,
}

type SampleCache = Arc<Mutex<Option<Reading>>>;

#[derive(Default)]
pub(crate) struct GpuPower {
    cache: OnceLock<Option<SampleCache>>,
}

impl GpuPower {
    pub(crate) fn milliwatts(&self) -> Option<u32> {
        let cached = self.cache.get_or_init(Self::start).as_ref()?.lock().ok()?;
        cached
            .as_ref()
            .filter(|reading| reading.at.elapsed() <= MAX_SAMPLE_AGE)
            .map(|reading| reading.milliwatts)
    }

    fn start() -> Option<SampleCache> {
        let cache = Arc::new(Mutex::new(None));
        let reader = Arc::downgrade(&cache);
        thread::Builder::new()
            .name("bare-gpu-power".into())
            .spawn(move || {
                let Some(device) = NvmlDevice::open() else {
                    return;
                };
                while let Some(cache) = reader.upgrade() {
                    let reading = device.milliwatts().map(|milliwatts| Reading {
                        at: Instant::now(),
                        milliwatts,
                    });
                    *cache.lock().unwrap() = reading;
                    drop(cache);
                    thread::sleep(SAMPLE_INTERVAL);
                }
            })
            .ok()?;
        Some(cache)
    }
}

type DeviceHandle = *mut c_void;
type NvmlStatus = c_int;
type PowerUsage = unsafe extern "C" fn(DeviceHandle, *mut c_uint) -> NvmlStatus;
type NvmlLifecycle = unsafe extern "C" fn() -> NvmlStatus;
type DeviceByIndex = unsafe extern "C" fn(c_uint, *mut DeviceHandle) -> NvmlStatus;

struct NvmlDevice {
    device: DeviceHandle,
    power_usage: PowerUsage,
    shutdown: NvmlLifecycle,
    _library: Library,
}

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
            let power_usage = *library
                .get::<PowerUsage>(b"nvmlDeviceGetPowerUsage\0")
                .ok()?;
            if init() != 0 {
                return None;
            }
            let mut nvml = Self {
                device: std::ptr::null_mut(),
                power_usage,
                shutdown,
                _library: library,
            };
            // Bare targets the GB10 machine's single NVIDIA device.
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
}

impl Drop for NvmlDevice {
    fn drop(&mut self) {
        // SAFETY: construction follows a successful init and the library is still loaded.
        unsafe { (self.shutdown)() };
    }
}

/// One-shot NVML sample for CLI tools that are not the serving process.
pub struct GpuPowerReader;

impl GpuPowerReader {
    /// Current device power in milliwatts, when the NVIDIA driver reports it.
    pub fn milliwatts() -> Option<u32> {
        NvmlDevice::open()?.milliwatts()
    }
}
