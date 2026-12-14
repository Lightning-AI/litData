//! LDV2: Unified Multimodal Storage, Snapshot, and Data-Delivery Engine.
//!
//! Implements RFC 0001 (Rev 10 — Pre-Freeze) normative contracts:
//! - Contract 1 (`format`, `crypto`, `codecs`, `writer`, `reader`): `.ld2` / `.col.ld2` binary file format
//! - Contract 2 (`manifest`): `LDSM`, `LDPG`, and `LDSV` binary schemas & content addressing
//! - Contract 3 (`planner`): Cloud Range Planner with post-coalescing collapse ratio `R`

use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

pub mod cache;
pub mod codecs;
pub mod crud;
pub mod crypto;
pub mod dlpack;
pub mod format;
pub mod manifest;
pub mod planner;
pub mod reader;
pub mod resources;
pub mod store;
pub mod writer;

#[cfg(feature = "python")]
pub mod py_bindings;

#[cfg(test)]
mod tests;

/// RAII guard for PID-tagged atomic spin-init locks: guarantees the owner PID is cleared
/// on normal return, error return, AND unwind/panic so no init failure can spin-livelock.
pub(crate) struct PidInitGuard<'a> {
    owner: &'a AtomicU32,
    pid: u32,
}

impl<'a> PidInitGuard<'a> {
    #[inline]
    pub(crate) fn new(owner: &'a AtomicU32, pid: u32) -> Self {
        Self { owner, pid }
    }
}

impl Drop for PidInitGuard<'_> {
    fn drop(&mut self) {
        let _ = self
            .owner
            .compare_exchange(self.pid, 0, Ordering::Release, Ordering::Relaxed);
    }
}

/// Returns a dedicated, fork-safe Rayon `ThreadPool` for LDV2 encode/decode/hashing work.
///
/// Using a dedicated PID-checked pool rather than Rayon's global thread pool eliminates the
/// post-`os.fork()` deadlock hazard in Python multiprocessing DataLoader workers.
/// When a child process observes a PID change after `fork()`, the inherited dead parent
/// pool is intentionally leaked rather than dropped, avoiding hangs on joining dead parent
/// worker threads.
pub(crate) fn ldv2_rayon_pool() -> &'static rayon::ThreadPool {
    static POOL_PID: AtomicU32 = AtomicU32::new(0);
    static POOL_PTR: AtomicPtr<rayon::ThreadPool> = AtomicPtr::new(std::ptr::null_mut());
    // PID-tagged init guard: a forked child sees `owner != child_pid` and takes over
    // immediately without deadlocking on an inherited mutex held by a dead parent thread.
    static POOL_INIT_OWNER: AtomicU32 = AtomicU32::new(0);

    let pid = std::process::id();
    loop {
        if POOL_PID.load(Ordering::Acquire) == pid {
            let ptr = POOL_PTR.load(Ordering::Acquire);
            if !ptr.is_null() {
                // SAFETY: `POOL_PTR` is published via `Box::into_raw` before `POOL_PID` (Release)
                // and intentionally never freed, so `&*ptr` is valid for `'static`.
                return unsafe { &*ptr };
            }
        }

        let owner = POOL_INIT_OWNER.load(Ordering::Acquire);
        if owner == pid {
            std::thread::yield_now();
            continue;
        }
        if POOL_INIT_OWNER
            .compare_exchange(owner, pid, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            std::thread::yield_now();
            continue;
        }
        let _init_guard = PidInitGuard::new(&POOL_INIT_OWNER, pid);

        if POOL_PID.load(Ordering::Acquire) == pid {
            let ptr = POOL_PTR.load(Ordering::Acquire);
            if !ptr.is_null() {
                // SAFETY: see above.
                return unsafe { &*ptr };
            }
            continue;
        }

        // First init or forked child: deliberately never drop an inherited parent pool.
        let threads = std::env::var("LITDATA_LDV2_RAYON_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 64))
            .unwrap_or_else(|| resources::ResourceBudget::detect().default_rayon_threads());
        let built = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("ldv2-worker-{i}"))
            .build()
            .or_else(|_| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .thread_name(|i| format!("ldv2-worker-{i}"))
                    .build()
            })
            .unwrap_or_else(|e| {
                panic!("failed to initialize 1-thread LDV2 Rayon fallback pool: {e}")
            });
        let leaked: *mut rayon::ThreadPool = Box::into_raw(Box::new(built));
        POOL_PTR.store(leaked, Ordering::Release);
        POOL_PID.store(pid, Ordering::Release);
        // SAFETY: `leaked` was allocated via `Box::into_raw` and is intentionally never freed.
        return unsafe { &*leaked };
    }
}

/// Executes `op` on the current Rayon pool when already inside a Rayon worker thread
/// (e.g. a RAM-bounded CRUD pool), otherwise installs it on `ldv2_rayon_pool()`.
pub(crate) fn install_or_run_in_ldv2_pool<OP, R>(op: OP) -> R
where
    OP: FnOnce() -> R + Send,
    R: Send,
{
    if rayon::current_thread_index().is_some() {
        op()
    } else {
        ldv2_rayon_pool().install(op)
    }
}
