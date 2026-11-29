use std::fmt;
use std::fs;
use std::path::Path;

use bare_cuda::{run_smoke_test, CudaContext, CudaDevice, DeviceInfo, SmokeResult};

use crate::mem_guard::{HostMemInfo, MemoryBudget, MemoryGuard, MemoryGuardConfig, GIB, MIB};

/// Approximate on-disk weight footprint of Inkling-2-Mini (19.0 GiB main + 0.6 GiB DSpark).
pub const INKLING_2_MINI_WEIGHTS_BYTES: u64 = 20_000_000_000;

#[derive(Debug, Clone)]
pub struct NicPcieStatus {
    pub bdf: String,
    pub link_speed: String,
    pub link_width: String,
    pub throttled: bool,
}

#[derive(Debug, Clone)]
pub struct SystemDiagReport {
    pub device: DeviceInfo,
    pub smoke: SmokeResult,
    pub host_mem: HostMemInfo,
    pub budget: MemoryBudget,
    pub nics: Vec<NicPcieStatus>,
}

pub fn probe_mellanox_nics() -> Vec<NicPcieStatus> {
    let mut nics = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") else {
        return nics;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(vendor) = fs::read_to_string(path.join("vendor")) else {
            continue;
        };
        if vendor.trim() != "0x15b3" {
            continue;
        }
        let bdf = entry.file_name().to_string_lossy().into_owned();
        let link_speed = read_trimmed(&path.join("current_link_speed"));
        let link_width = read_trimmed(&path.join("current_link_width"));

        let width_num: u32 = link_width.trim_start_matches('x').parse().unwrap_or(0);
        let speed_gt: f64 = link_speed
            .split_whitespace()
            .next()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        let throttled = (width_num > 0 && width_num < 4) || (speed_gt > 0.0 && speed_gt < 32.0);

        nics.push(NicPcieStatus {
            bdf,
            link_speed,
            link_width,
            throttled,
        });
    }
    nics.sort_by(|a, b| a.bdf.cmp(&b.bdf));
    nics
}

fn read_trimmed(path: &Path) -> String {
    fs::read_to_string(path)
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| String::from("unknown"))
}

pub fn run_system_diag(guard_config: MemoryGuardConfig) -> Result<SystemDiagReport, String> {
    let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
    let device = dev.info().map_err(|e| e.to_string())?;
    let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
    let smoke = run_smoke_test(&ctx).map_err(|e| e.to_string())?;

    let host_mem = HostMemInfo::read_proc_meminfo().map_err(|e| e.to_string())?;
    let guard = MemoryGuard::new(guard_config);
    let budget = guard
        .compute_budget_from_info(&host_mem, INKLING_2_MINI_WEIGHTS_BYTES)
        .map_err(|e| e.to_string())?;

    let nics = probe_mellanox_nics();

    Ok(SystemDiagReport {
        device,
        smoke,
        host_mem,
        budget,
        nics,
    })
}

impl fmt::Display for SystemDiagReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "=== BARE Hardware & Memory Diagnostic ===")?;
        writeln!(
            f,
            "GPU [{}]      : {} (sm_{}{} | {} SMs | {} MiB L2 | driver {})",
            self.device.ordinal,
            self.device.name,
            self.device.compute_major,
            self.device.compute_minor,
            self.device.sm_count,
            self.device.l2_cache_bytes as u64 / MIB,
            self.device.driver_version
        )?;
        writeln!(
            f,
            "Unified Mem  : integrated={} unified_addr={} managed={} concurrent_managed={}",
            self.device.integrated,
            self.device.unified_addressing,
            self.device.managed_memory,
            self.device.concurrent_managed_access
        )?;
        writeln!(
            f,
            "Smoke Kernel : vec_add_f32={} ({} elems) | mem_copy_u64={:.1} GB/s ({:.3} ms for {} MiB)",
            if self.smoke.vec_add_ok { "PASS" } else { "FAIL" },
            self.smoke.elements_verified,
            self.smoke.bandwidth_gb_s,
            self.smoke.copy_ms,
            self.smoke.copy_bytes as u64 / MIB
        )?;
        writeln!(
            f,
            "Host Memory  : total={:.2} GiB | available={:.2} GiB | swap_free={:.2} GiB",
            self.host_mem.mem_total_bytes as f64 / GIB as f64,
            self.host_mem.mem_available_bytes as f64 / GIB as f64,
            self.host_mem.swap_free_bytes as f64 / GIB as f64
        )?;
        writeln!(
            f,
            "Anti-Zombie  : profile={} | effective_total={:.2} GiB | os_reserve={:.2} GiB | ceiling={:.2} GiB",
            self.budget.profile,
            self.budget.effective_total_bytes as f64 / GIB as f64,
            self.budget.os_reserve_bytes as f64 / GIB as f64,
            self.budget.hard_ceiling_bytes as f64 / GIB as f64
        )?;
        writeln!(
            f,
            "Inkling Budget: weights={:.2} GiB | max_kv_arena={:.2} GiB",
            self.budget.weights_bytes as f64 / GIB as f64,
            self.budget.kv_arena_bytes as f64 / GIB as f64
        )?;
        for w in &self.budget.warnings {
            writeln!(f, "WARNING      : {w}")?;
        }
        if self.nics.is_empty() {
            writeln!(f, "ConnectX NICs: none detected (single-node mode)")?;
        } else {
            for nic in &self.nics {
                writeln!(
                    f,
                    "ConnectX NIC : {} speed={} width={} status={}",
                    nic.bdf,
                    nic.link_speed,
                    nic.link_width,
                    if nic.throttled { "THROTTLED" } else { "OK" }
                )?;
            }
        }
        Ok(())
    }
}
