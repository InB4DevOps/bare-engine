//! Discover and pin a calling thread to its allowed performance cores.

use std::path::Path;

const MAX_CPUS: usize = 1024;

/// Discover online CPUs within 95% of the fastest advertised core. An
/// incomplete frequency survey cannot distinguish a homogeneous host from a
/// partial view of a heterogeneous one, so it returns no recommendation.
pub fn detect_p_cores_from_sysfs(sys_cpu_root: &Path) -> Option<Vec<usize>> {
    let mut frequencies = Vec::new();
    let online = std::fs::read_to_string(sys_cpu_root.join("online"))
        .ok()
        .and_then(|text| parse_online(&text));
    for cpu in 0..MAX_CPUS {
        let dir = sys_cpu_root.join(format!("cpu{cpu}"));
        if let Some(online) = &online {
            if !online[cpu] {
                continue;
            }
        } else if !dir.is_dir()
            || std::fs::read_to_string(dir.join("online")).is_ok_and(|text| text.trim() == "0")
        {
            continue;
        }
        let frequency = std::fs::read_to_string(dir.join("cpufreq/cpuinfo_max_freq"))
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()
            .filter(|&value| value > 0)?;
        frequencies.push((cpu, frequency));
    }
    let max = frequencies.iter().map(|&(_, frequency)| frequency).max()?;
    if frequencies.iter().all(|&(_, frequency)| frequency == max) {
        return None;
    }
    Some(
        frequencies
            .into_iter()
            .filter(|&(_, frequency)| u128::from(frequency) * 100 >= u128::from(max) * 95)
            .map(|(cpu, _)| cpu)
            .collect(),
    )
}

fn parse_online(text: &str) -> Option<[bool; MAX_CPUS]> {
    let mut online = [false; MAX_CPUS];
    for item in text.trim().split(',') {
        let (first, last) = item.split_once('-').unwrap_or((item, item));
        let first = first.parse::<usize>().ok()?;
        let last = last.parse::<usize>().ok()?;
        if first > last {
            return None;
        }
        if first < MAX_CPUS {
            online[first..=last.min(MAX_CPUS - 1)].fill(true);
        }
    }
    Some(online)
}

/// Restrict the calling Linux thread to its currently allowed performance
/// cores. This is a no-op when disabled or when no eligible CPUs are found.
pub fn pin_current_thread_to_p_cores() -> Result<Option<Vec<usize>>, String> {
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("BARE_NO_PIN").is_some_and(|value| value == "1") {
            return Ok(None);
        }
        let Some(cpus) = detect_p_cores_from_sysfs(Path::new("/sys/devices/system/cpu")) else {
            return Ok(None);
        };
        linux::pin(&cpus)
    }
    #[cfg(not(target_os = "linux"))]
    Ok(None)
}

#[cfg(target_os = "linux")]
mod linux {
    use super::MAX_CPUS;
    use std::{io, mem};

    const WORD_BITS: usize = usize::BITS as usize;

    // Linux cpu_set_t is 1024 bits, arranged in native unsigned-long words.
    #[repr(C)]
    struct CpuSet([usize; MAX_CPUS / WORD_BITS]);

    unsafe extern "C" {
        fn sched_getaffinity(
            pid: std::ffi::c_int,
            cpusetsize: usize,
            mask: *mut CpuSet,
        ) -> std::ffi::c_int;
        fn sched_setaffinity(
            pid: std::ffi::c_int,
            cpusetsize: usize,
            mask: *const CpuSet,
        ) -> std::ffi::c_int;
    }

    impl CpuSet {
        fn empty() -> Self {
            Self([0; MAX_CPUS / WORD_BITS])
        }

        fn contains(&self, cpu: usize) -> bool {
            self.0[cpu / WORD_BITS] & (1 << (cpu % WORD_BITS)) != 0
        }

        fn insert(&mut self, cpu: usize) {
            self.0[cpu / WORD_BITS] |= 1 << (cpu % WORD_BITS);
        }

        fn current() -> Result<Self, String> {
            let mut mask = Self::empty();
            // SAFETY: mask is writable for the supplied size. A zero PID
            // addresses the calling OS thread.
            if unsafe { sched_getaffinity(0, mem::size_of::<Self>(), &mut mask) } != 0 {
                return Err(format!("sched_getaffinity: {}", io::Error::last_os_error()));
            }
            Ok(mask)
        }

        fn apply(&self) -> Result<(), String> {
            // SAFETY: self is readable for the supplied size.
            if unsafe { sched_setaffinity(0, mem::size_of::<Self>(), self) } != 0 {
                return Err(format!("sched_setaffinity: {}", io::Error::last_os_error()));
            }
            Ok(())
        }
    }

    pub(super) fn pin(cpus: &[usize]) -> Result<Option<Vec<usize>>, String> {
        let allowed = CpuSet::current()?;
        let mut requested = CpuSet::empty();
        let selected: Vec<_> = cpus
            .iter()
            .copied()
            .filter(|&cpu| allowed.contains(cpu))
            .collect();
        if selected.is_empty() {
            return Ok(None);
        }
        for &cpu in &selected {
            requested.insert(cpu);
        }
        requested.apply()?;
        let applied = CpuSet::current()?;
        Ok(Some(
            selected
                .into_iter()
                .filter(|&cpu| applied.contains(cpu))
                .collect(),
        ))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn affinity_restricted_thread_with_synthetic_tiers() {
            std::thread::spawn(|| {
                let allowed = CpuSet::current().unwrap();
                let mut available = (0..MAX_CPUS).filter(|&cpu| allowed.contains(cpu));
                let Some(efficiency) = available.next() else {
                    return;
                };
                let Some(performance) = available.next() else {
                    return;
                };
                let mut mask = CpuSet::empty();
                mask.insert(efficiency);
                mask.insert(performance);
                mask.apply().unwrap();

                let sysfs = super::super::tests::Sysfs::new();
                sysfs.cpu(efficiency, 2808000, true);
                sysfs.cpu(performance, 3900000, true);
                let detected = crate::affinity::detect_p_cores_from_sysfs(&sysfs.0).unwrap();
                assert_eq!(pin(&detected).unwrap(), Some(vec![performance]));
                assert!(CpuSet::current().unwrap().contains(performance));
                assert!(!CpuSet::current().unwrap().contains(efficiency));

                let mut mask = CpuSet::empty();
                mask.insert(efficiency);
                mask.apply().unwrap();
                assert_eq!(pin(&detected).unwrap(), None);
                assert!(CpuSet::current().unwrap().contains(efficiency));
            })
            .join()
            .unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub(super) struct Sysfs(pub PathBuf);

    impl Sysfs {
        pub(super) fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let dir = std::env::temp_dir().join(format!(
                    "bare-affinity-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                match std::fs::create_dir(&dir) {
                    Ok(()) => return Self(dir),
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(error) => panic!("cannot create {}: {error}", dir.display()),
                }
            }
        }

        pub(super) fn cpu(&self, id: usize, freq: u64, online: bool) {
            let cpu = self.0.join(format!("cpu{id}"));
            std::fs::create_dir_all(cpu.join("cpufreq")).unwrap();
            std::fs::write(cpu.join("cpufreq/cpuinfo_max_freq"), freq.to_string()).unwrap();
            std::fs::write(cpu.join("online"), if online { "1" } else { "0" }).unwrap();
        }
    }

    impl Drop for Sysfs {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn affinity_homogeneous_missing_and_offline_cpu() {
        let sysfs = Sysfs::new();
        assert_eq!(detect_p_cores_from_sysfs(&sysfs.0), None);
        sysfs.cpu(0, 2808000, true);
        sysfs.cpu(1, 2808000, true);
        sysfs.cpu(2, 3900000, false);
        assert_eq!(detect_p_cores_from_sysfs(&sysfs.0), None);
        std::fs::write(sysfs.0.join("online"), "0-3\n").unwrap();
        assert_eq!(detect_p_cores_from_sysfs(&sysfs.0), None);
    }

    #[test]
    fn affinity_heterogeneous_threshold_includes_exactly_95_percent() {
        let sysfs = Sysfs::new();
        sysfs.cpu(0, 3500, true);
        sysfs.cpu(5, 4000, true);
        sysfs.cpu(64, 3800, true);
        sysfs.cpu(140, 3799, true);
        sysfs.cpu(1023, 3900, true);
        sysfs.cpu(1024, 9000, true);
        std::fs::write(sysfs.0.join("online"), "0,5,64,140,1023-1024\n").unwrap();
        assert_eq!(detect_p_cores_from_sysfs(&sysfs.0), Some(vec![5, 64, 1023]));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn affinity_gb10_live() {
        if std::env::var_os("BARE_TEST_GB10").is_none() {
            return;
        }
        let expected = vec![5, 6, 7, 8, 9, 15, 16, 17, 18, 19];
        assert_eq!(
            detect_p_cores_from_sysfs(Path::new("/sys/devices/system/cpu")),
            Some(expected.clone())
        );
        let pinned = std::thread::spawn(pin_current_thread_to_p_cores)
            .join()
            .unwrap()
            .unwrap();
        if std::env::var_os("BARE_NO_PIN").is_some_and(|value| value == "1") {
            assert_eq!(pinned, None);
        } else {
            assert_eq!(pinned, Some(expected));
        }
    }
}
