use std::fmt;
use std::fs;
use std::io;

pub const GIB: u64 = 1024 * 1024 * 1024;
pub const MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryProfile {
    Spark64GB,
    Spark128GB,
}

impl fmt::Display for MemoryProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryProfile::Spark64GB => write!(f, "Spark-64GB"),
            MemoryProfile::Spark128GB => write!(f, "Spark-128GB"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemInfo {
    pub mem_total_bytes: u64,
    pub mem_available_bytes: u64,
    pub swap_total_bytes: u64,
    pub swap_free_bytes: u64,
}

impl HostMemInfo {
    pub fn read_proc_meminfo() -> io::Result<Self> {
        let contents = fs::read_to_string("/proc/meminfo")?;
        Self::parse(&contents)
    }

    pub fn parse(contents: &str) -> io::Result<Self> {
        let mut mem_total = None;
        let mut mem_available = None;
        let mut swap_total = 0u64;
        let mut swap_free = 0u64;

        for line in contents.lines() {
            let mut parts = line.split_whitespace();
            let Some(key) = parts.next() else { continue };
            let Some(val_str) = parts.next() else {
                continue;
            };
            let Ok(kb) = val_str.parse::<u64>() else {
                continue;
            };
            let bytes = kb.saturating_mul(1024);
            match key {
                "MemTotal:" => mem_total = Some(bytes),
                "MemAvailable:" => mem_available = Some(bytes),
                "SwapTotal:" => swap_total = bytes,
                "SwapFree:" => swap_free = bytes,
                _ => {}
            }
        }

        let mem_total_bytes = mem_total.ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "MemTotal missing in /proc/meminfo")
        })?;
        let mem_available_bytes = mem_available.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "MemAvailable missing in /proc/meminfo",
            )
        })?;

        Ok(Self {
            mem_total_bytes,
            mem_available_bytes,
            swap_total_bytes: swap_total,
            swap_free_bytes: swap_free,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct MemoryGuardConfig {
    pub max_mem_bytes: Option<u64>,
    pub os_reserve_bytes: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct MemoryBudget {
    pub profile: MemoryProfile,
    pub effective_total_bytes: u64,
    pub os_reserve_bytes: u64,
    pub current_available_bytes: u64,
    pub hard_ceiling_bytes: u64,
    pub weights_bytes: u64,
    pub kv_arena_bytes: u64,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
pub enum MemoryGuardError {
    Io(String),
    WeightsExceedCeiling {
        weights_bytes: u64,
        hard_ceiling_bytes: u64,
    },
    InsufficientHeadroom {
        requested_bytes: u64,
        available_bytes: u64,
        os_reserve_bytes: u64,
    },
}

impl fmt::Display for MemoryGuardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryGuardError::Io(msg) => write!(f, "memory guard I/O error: {msg}"),
            MemoryGuardError::WeightsExceedCeiling {
                weights_bytes,
                hard_ceiling_bytes,
            } => write!(
                f,
                "weights ({:.2} GiB) exceed Anti-Zombie hard ceiling ({:.2} GiB)",
                *weights_bytes as f64 / GIB as f64,
                *hard_ceiling_bytes as f64 / GIB as f64
            ),
            MemoryGuardError::InsufficientHeadroom {
                requested_bytes,
                available_bytes,
                os_reserve_bytes,
            } => write!(
                f,
                "insufficient unified memory headroom: requested {:.2} MiB, available {:.2} GiB, OS reserve {:.2} GiB",
                *requested_bytes as f64 / MIB as f64,
                *available_bytes as f64 / GIB as f64,
                *os_reserve_bytes as f64 / GIB as f64
            ),
        }
    }
}

impl std::error::Error for MemoryGuardError {}

pub struct MemoryGuard {
    config: MemoryGuardConfig,
}

impl MemoryGuard {
    pub fn new(config: MemoryGuardConfig) -> Self {
        Self { config }
    }

    pub fn compute_budget(&self, weights_bytes: u64) -> Result<MemoryBudget, MemoryGuardError> {
        let info =
            HostMemInfo::read_proc_meminfo().map_err(|e| MemoryGuardError::Io(e.to_string()))?;
        self.compute_budget_from_info(&info, weights_bytes)
    }

    pub fn compute_budget_from_info(
        &self,
        info: &HostMemInfo,
        weights_bytes: u64,
    ) -> Result<MemoryBudget, MemoryGuardError> {
        let effective_total_bytes = match self.config.max_mem_bytes {
            Some(cap) => cap.min(info.mem_total_bytes),
            None => info.mem_total_bytes,
        };

        let profile = if effective_total_bytes <= 72 * GIB {
            MemoryProfile::Spark64GB
        } else {
            MemoryProfile::Spark128GB
        };

        let os_reserve_bytes = self.config.os_reserve_bytes.unwrap_or(match profile {
            MemoryProfile::Spark64GB => 8 * GIB,
            MemoryProfile::Spark128GB => 12 * GIB,
        });

        let profile_ceiling = effective_total_bytes.saturating_sub(os_reserve_bytes);
        let live_ceiling = info.mem_available_bytes.saturating_sub(os_reserve_bytes);
        let hard_ceiling_bytes = profile_ceiling.min(live_ceiling);

        let mut warnings = Vec::new();
        let used_elsewhere = info
            .mem_total_bytes
            .saturating_sub(info.mem_available_bytes);
        if used_elsewhere > 16 * GIB {
            warnings.push(format!(
                "Co-resident processes are using {:.1} GiB ({:.1} GiB MemAvailable); KV arena capped accordingly",
                used_elsewhere as f64 / GIB as f64,
                info.mem_available_bytes as f64 / GIB as f64
            ));
        }
        if info.mem_available_bytes <= os_reserve_bytes {
            warnings.push(format!(
                "MemAvailable ({:.2} GiB) is at or below OS reserve ({:.2} GiB)",
                info.mem_available_bytes as f64 / GIB as f64,
                os_reserve_bytes as f64 / GIB as f64
            ));
        }

        if weights_bytes > hard_ceiling_bytes {
            return Err(MemoryGuardError::WeightsExceedCeiling {
                weights_bytes,
                hard_ceiling_bytes,
            });
        }

        let kv_arena_bytes = hard_ceiling_bytes.saturating_sub(weights_bytes);

        Ok(MemoryBudget {
            profile,
            effective_total_bytes,
            os_reserve_bytes,
            current_available_bytes: info.mem_available_bytes,
            hard_ceiling_bytes,
            weights_bytes,
            kv_arena_bytes,
            warnings,
        })
    }

    pub fn check_headroom(&self, additional_bytes: u64) -> Result<HostMemInfo, MemoryGuardError> {
        let info =
            HostMemInfo::read_proc_meminfo().map_err(|e| MemoryGuardError::Io(e.to_string()))?;
        let os_reserve_bytes = self.resolve_os_reserve(&info);
        self.check_headroom_from_info(&info, os_reserve_bytes, additional_bytes)?;
        Ok(info)
    }

    pub fn check_headroom_from_info(
        &self,
        info: &HostMemInfo,
        os_reserve_bytes: u64,
        additional_bytes: u64,
    ) -> Result<(), MemoryGuardError> {
        let safe_free = info.mem_available_bytes.saturating_sub(os_reserve_bytes);
        if additional_bytes > safe_free {
            return Err(MemoryGuardError::InsufficientHeadroom {
                requested_bytes: additional_bytes,
                available_bytes: info.mem_available_bytes,
                os_reserve_bytes,
            });
        }
        Ok(())
    }

    fn resolve_os_reserve(&self, info: &HostMemInfo) -> u64 {
        let effective_total = match self.config.max_mem_bytes {
            Some(cap) => cap.min(info.mem_total_bytes),
            None => info.mem_total_bytes,
        };
        self.config.os_reserve_bytes.unwrap_or_else(|| {
            if effective_total <= 72 * GIB {
                8 * GIB
            } else {
                12 * GIB
            }
        })
    }

    /// Recommends a safe default `max_seq_len` for 64 GB and 128 GB unified-memory systems
    /// based on available KV headroom, preventing OOM / swap thrashing.
    pub fn recommend_max_seq_len(budget: &MemoryBudget, use_spec: bool) -> usize {
        Self::recommend_max_seq_len_for_copies(budget, use_spec, 1)
    }

    /// Default prefix-cache conversations (live + stored) for a memory profile.
    pub fn default_prefix_slots(budget: &MemoryBudget) -> usize {
        match budget.profile {
            MemoryProfile::Spark64GB => 1,
            MemoryProfile::Spark128GB => 2,
        }
    }

    /// Like `recommend_max_seq_len`, with the per-token KV budget shared by `kv_copies`
    /// full KV states (the live state plus stored prefix-cache snapshots).
    pub fn recommend_max_seq_len_for_copies(budget: &MemoryBudget, use_spec: bool, kv_copies: usize) -> usize {
        let safety_and_fixed = 2 * GIB + 512 * MIB;
        let usable = budget.kv_arena_bytes.saturating_sub(safety_and_fixed);
        let per_copy: u64 = if use_spec { 44 * 1024 } else { 32 * 1024 };
        let bytes_per_tok = per_copy * kv_copies.max(1) as u64;
        let max_by_mem = (usable / bytes_per_tok) as usize;
        let profile_cap = match budget.profile {
            MemoryProfile::Spark64GB => 16384,
            MemoryProfile::Spark128GB => 32768,
        };
        let target = max_by_mem.min(profile_cap);
        for &tier in &[32768usize, 16384, 8192, 4096, 2048] {
            if target >= tier {
                return tier;
            }
        }
        2048
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_meminfo_and_reads_live() {
        let sample = "\
MemTotal:       126877696 kB
MemFree:         8000000 kB
MemAvailable:   40894464 kB
SwapTotal:      15728636 kB
SwapFree:       15728636 kB
";
        let parsed = HostMemInfo::parse(sample).unwrap();
        assert_eq!(parsed.mem_total_bytes, 126_877_696 * 1024);
        assert_eq!(parsed.mem_available_bytes, 40_894_464 * 1024);

        let live = HostMemInfo::read_proc_meminfo().unwrap();
        assert!(live.mem_total_bytes > 0);
        assert!(live.mem_available_bytes > 0);
    }

    #[test]
    fn simulated_64gb_cap_and_rejection() {
        let info = HostMemInfo {
            mem_total_bytes: 121 * GIB,
            mem_available_bytes: 50 * GIB,
            swap_total_bytes: 15 * GIB,
            swap_free_bytes: 15 * GIB,
        };
        let guard = MemoryGuard::new(MemoryGuardConfig {
            max_mem_bytes: Some(64 * GIB),
            os_reserve_bytes: None,
        });
        let budget = guard.compute_budget_from_info(&info, 20 * GIB).unwrap();
        assert_eq!(budget.profile, MemoryProfile::Spark64GB);
        assert_eq!(budget.os_reserve_bytes, 8 * GIB);
        // min(64-8=56, 50-8=42) = 42 GiB ceiling -> 22 GiB KV arena
        assert_eq!(budget.hard_ceiling_bytes, 42 * GIB);
        assert_eq!(budget.kv_arena_bytes, 22 * GIB);

        let err = guard
            .compute_budget_from_info(&info, 43 * GIB)
            .unwrap_err();
        assert!(matches!(err, MemoryGuardError::WeightsExceedCeiling { .. }));

        let headroom_err = guard
            .check_headroom_from_info(&info, 8 * GIB, 43 * GIB)
            .unwrap_err();
        assert!(matches!(
            headroom_err,
            MemoryGuardError::InsufficientHeadroom { .. }
        ));
    }

    #[test]
    fn recommends_safe_max_seq_len_for_64gb_and_128gb() {
        let info64 = HostMemInfo {
            mem_total_bytes: 64 * GIB,
            mem_available_bytes: 58 * GIB,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        };
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let b64 = guard.compute_budget_from_info(&info64, 20 * GIB).unwrap();
        assert_eq!(MemoryGuard::recommend_max_seq_len(&b64, true), 16384);

        let tight64 = HostMemInfo {
            mem_total_bytes: 64 * GIB,
            mem_available_bytes: 31 * GIB,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        };
        let bt = guard.compute_budget_from_info(&tight64, 20 * GIB).unwrap();
        assert_eq!(MemoryGuard::recommend_max_seq_len(&bt, true), 8192);

        let info128 = HostMemInfo {
            mem_total_bytes: 121 * GIB,
            mem_available_bytes: 110 * GIB,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        };
        let b128 = guard.compute_budget_from_info(&info128, 20 * GIB).unwrap();
        assert_eq!(MemoryGuard::recommend_max_seq_len(&b128, true), 32768);
    }
}
