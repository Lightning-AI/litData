//! Cgroup- and topology-aware machine resource detection for LDV2 auto-tuning.
//!
//! Ensures LDV2 scales smoothly from 4-vCPU containers and `1xH200` VMs up to
//! `8xH200` (192-vCPU, multi-TiB) nodes and multi-rank DDP jobs without
//! over-subscribing OS threads, TCP sockets, or host RAM.

use std::fs;
use std::path::Path;

/// Effective hardware resource budget visible to the current process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceBudget {
    /// Total logical CPUs available to the container/VM (cgroup-clamped).
    pub node_cpus: usize,
    /// Total available host/container RAM in bytes (cgroup-clamped), if known.
    pub node_ram_bytes: Option<u64>,
    /// Local DDP ranks sharing this node (`LOCAL_WORLD_SIZE`, default 1).
    pub local_world_size: usize,
    /// Forked DataLoader worker processes per rank (`LITDATA_DATALOADER_WORKERS`, default 1).
    pub worker_processes: usize,
}

impl ResourceBudget {
    /// Detect the current process's effective resource budget (cgroup v2/v1 + env topology).
    pub fn detect() -> Self {
        let host_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let node_cpus = cgroup_cpu_quota()
            .map(|q| (q.ceil() as usize).clamp(1, host_cpus))
            .unwrap_or(host_cpus)
            .max(1);

        let host_ram = host_available_ram_bytes();
        let cg_ram = cgroup_available_ram_bytes();
        let node_ram_bytes = match (host_ram, cg_ram) {
            (Some(h), Some(c)) => Some(h.min(c)),
            (Some(h), None) => Some(h),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };

        let local_world_size = parse_env_usize("LOCAL_WORLD_SIZE")
            .unwrap_or(1)
            .clamp(1, 64);
        let worker_processes = parse_env_usize("LITDATA_DATALOADER_WORKERS")
            .unwrap_or(1)
            .clamp(1, 256);

        Self {
            node_cpus,
            node_ram_bytes,
            local_world_size,
            worker_processes,
        }
    }

    #[inline]
    pub fn total_local_processes(&self) -> usize {
        self.local_world_size
            .saturating_mul(self.worker_processes)
            .max(1)
    }

    #[inline]
    pub fn cpus_per_rank(&self) -> usize {
        (self.node_cpus / self.local_world_size.max(1)).max(1)
    }

    #[inline]
    pub fn cpus_per_process(&self) -> usize {
        (self.node_cpus / self.total_local_processes()).max(1)
    }

    #[inline]
    pub fn ram_per_process_bytes(&self) -> Option<u64> {
        self.node_ram_bytes
            .map(|b| b / (self.total_local_processes() as u64).max(1))
    }

    /// Optimal Tokio I/O worker thread count for this process.
    pub fn default_tokio_threads(&self) -> usize {
        if self.worker_processes > 1 {
            // Inside a forked DataLoader worker process: keep I/O threads compact so
            // multi-rank × multi-worker jobs never explode OS thread counts.
            self.cpus_per_process().clamp(1, 4)
        } else {
            (self.cpus_per_rank() / 2).clamp(2, 16)
        }
    }

    /// Optimal Rayon compute thread count for this process.
    pub fn default_rayon_threads(&self) -> usize {
        if self.worker_processes > 1 {
            self.cpus_per_process().clamp(1, 4)
        } else {
            self.cpus_per_rank().clamp(1, 32)
        }
    }

    /// Optimal process-wide concurrent cloud HTTP GET permit ceiling.
    ///
    /// Calibrated across 1x/2x/4x/8x H200 live R2 sweeps:
    /// - Small/tight nodes (<=8 vCPU or <32 GiB RAM): 24 node streams
    /// - Mid/single-to-quad GPU nodes (<=128 vCPU, e.g. 1x/2x/4x H200): 36 node streams
    ///   (empirically +34%..+59% faster than 96 due to avoiding TCP incast & R2 rate shaping)
    /// - Large 8-GPU nodes (>128 vCPU, e.g. 8x H200 192 vCPU): 64 node streams
    ///   Divided cleanly across local ranks × worker processes and bounded by RAM.
    pub fn default_cloud_global_concurrency(&self) -> usize {
        const GIB: u64 = 1024 * 1024 * 1024;
        const PER_STREAM_MEM_BYTES: u64 = 16 * 1024 * 1024; // 8 MiB part + decode buffer

        let small_ram = self.node_ram_bytes.is_some_and(|b| b < 32 * GIB);
        let node_budget = if self.node_cpus <= 8 || small_ram {
            24
        } else if self.node_cpus <= 128 {
            36
        } else {
            64
        };

        let procs = self.total_local_processes();
        let mut per_proc = if procs <= 1 {
            node_budget
        } else {
            // Allow modest 1.5x multiplexing headroom across independent workers while
            // capping node-wide sockets tightly (e.g. 4 GPU x 8 workers -> 4/worker).
            ((node_budget * 3) / (2 * procs)).clamp(4, node_budget)
        };

        if let Some(ram_p) = self.ram_per_process_bytes() {
            // Keep in-flight network buffers <= ~25% of per-process available RAM.
            let ram_cap = ((ram_p / 4) / PER_STREAM_MEM_BYTES).max(4) as usize;
            per_proc = per_proc.min(ram_cap);
        }

        per_proc.clamp(4, 256)
    }

    /// Optimal per-object split range-GET concurrency for large (>16 MiB) objects.
    pub fn default_cloud_split_concurrency(&self, global_conc: usize) -> usize {
        if self.worker_processes > 1 {
            (global_conc / 2).clamp(2, 8)
        } else {
            (global_conc / 2).clamp(4, 16)
        }
    }
}

fn parse_env_usize(key: &str) -> Option<usize> {
    std::env::var(key)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
}

/// Parse Linux cgroup v2 (`cpu.max`) or v1 (`cpu.cfs_quota_us` / `cpu.cfs_period_us`) CPU quota.
fn cgroup_cpu_quota() -> Option<f64> {
    // cgroup v2
    if let Ok(text) = fs::read_to_string("/sys/fs/cgroup/cpu.max") {
        if let Some(q) = parse_cgroup_v2_cpu_max(&text) {
            return Some(q);
        }
    }
    // cgroup v1
    let quota_s = fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").ok()?;
    let period_s = fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us").ok()?;
    let quota: i64 = quota_s.trim().parse().ok()?;
    let period: i64 = period_s.trim().parse().ok()?;
    if quota > 0 && period > 0 {
        return Some((quota as f64) / (period as f64));
    }
    None
}

pub(crate) fn parse_cgroup_v2_cpu_max(text: &str) -> Option<f64> {
    let mut parts = text.split_whitespace();
    let quota_tok = parts.next()?;
    if quota_tok == "max" {
        return None;
    }
    let period_tok = parts.next()?;
    let quota: f64 = quota_tok.parse().ok()?;
    let period: f64 = period_tok.parse().ok()?;
    if quota > 0.0 && period > 0.0 {
        Some(quota / period)
    } else {
        None
    }
}

/// Parse Linux cgroup v2/v1 remaining memory ceiling (`limit - usage`), if bounded.
fn cgroup_available_ram_bytes() -> Option<u64> {
    // cgroup v2
    if let Ok(max_s) = fs::read_to_string("/sys/fs/cgroup/memory.max") {
        let trimmed = max_s.trim();
        if trimmed != "max" {
            if let Ok(limit) = trimmed.parse::<u64>() {
                if limit > 0 && limit < (1u64 << 60) {
                    let cur = fs::read_to_string("/sys/fs/cgroup/memory.current")
                        .ok()
                        .and_then(|s| s.trim().parse::<u64>().ok())
                        .unwrap_or(0);
                    return Some(limit.saturating_sub(cur).max(64 * 1024 * 1024));
                }
            }
        }
    }
    // cgroup v1
    let lim_path = Path::new("/sys/fs/cgroup/memory/memory.limit_in_bytes");
    if let Ok(lim_s) = fs::read_to_string(lim_path) {
        if let Ok(limit) = lim_s.trim().parse::<u64>() {
            if limit > 0 && limit < (1u64 << 60) {
                let cur = fs::read_to_string("/sys/fs/cgroup/memory/memory.usage_in_bytes")
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .unwrap_or(0);
                return Some(limit.saturating_sub(cur).max(64 * 1024 * 1024));
            }
        }
    }
    None
}

/// Read available host RAM from `/proc/meminfo` on Linux (`MemAvailable`, fallback `MemTotal`)
/// or `sysctl hw.memsize` on macOS.
fn host_available_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut mem: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let name = b"hw.memsize\0";
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr().cast::<libc::c_char>(),
                (&mut mem as *mut u64).cast::<libc::c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && mem > 0 {
            return Some(mem);
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        let text = fs::read_to_string("/proc/meminfo").ok()?;
        parse_proc_meminfo_available(&text)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_proc_meminfo_available(text: &str) -> Option<u64> {
    let mut mem_total: Option<u64> = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                return Some(kb.saturating_mul(1024));
            }
        } else if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                mem_total = Some(kb.saturating_mul(1024));
            }
        }
    }
    mem_total
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn test_resource_budget_scaling_across_h200_skus() {
        // Small 4-vCPU / 8 GiB container
        let small = ResourceBudget {
            node_cpus: 4,
            node_ram_bytes: Some(8 * GIB),
            local_world_size: 1,
            worker_processes: 1,
        };
        assert_eq!(small.default_cloud_global_concurrency(), 24);
        assert_eq!(small.default_tokio_threads(), 2);
        assert_eq!(small.default_rayon_threads(), 4);

        // 1xH200 (24 vCPU, 108 GiB RAM, single process)
        let h200_1 = ResourceBudget {
            node_cpus: 24,
            node_ram_bytes: Some(108 * GIB),
            local_world_size: 1,
            worker_processes: 1,
        };
        assert_eq!(h200_1.default_cloud_global_concurrency(), 36);
        assert_eq!(h200_1.default_tokio_threads(), 12);
        assert_eq!(h200_1.default_rayon_threads(), 24);

        // 4xH200 DDP (96 vCPU, 432 GiB RAM, 4 ranks x 8 forked workers = 32 processes)
        let h200_4_ddp = ResourceBudget {
            node_cpus: 96,
            node_ram_bytes: Some(432 * GIB),
            local_world_size: 4,
            worker_processes: 8,
        };
        assert_eq!(h200_4_ddp.default_cloud_global_concurrency(), 4);
        assert_eq!(h200_4_ddp.default_tokio_threads(), 3);
        assert_eq!(h200_4_ddp.default_rayon_threads(), 3);

        // 8xH200 (192 vCPU, 1700 GiB RAM, single process)
        let h200_8 = ResourceBudget {
            node_cpus: 192,
            node_ram_bytes: Some(1700 * GIB),
            local_world_size: 1,
            worker_processes: 1,
        };
        assert_eq!(h200_8.default_cloud_global_concurrency(), 64);
        assert_eq!(h200_8.default_tokio_threads(), 16);
        assert_eq!(h200_8.default_rayon_threads(), 32);
    }

    #[test]
    fn test_ram_cap_protects_tiny_containers() {
        let tiny = ResourceBudget {
            node_cpus: 16,
            node_ram_bytes: Some(512 * 1024 * 1024), // 512 MiB
            local_world_size: 1,
            worker_processes: 1,
        };
        // 512 MiB / 4 / 16 MiB = 8 permits max
        assert_eq!(tiny.default_cloud_global_concurrency(), 8);
    }

    #[test]
    fn test_parsers() {
        assert_eq!(parse_cgroup_v2_cpu_max("max 100000\n"), None);
        assert_eq!(parse_cgroup_v2_cpu_max("400000 100000\n"), Some(4.0));
        let mem = "MemTotal:       1000000 kB\nMemAvailable:    500000 kB\n";
        assert_eq!(parse_proc_meminfo_available(mem), Some(500_000 * 1024));
    }
}
