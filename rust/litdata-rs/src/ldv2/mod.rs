//! LDV2: Unified Multimodal Storage, Snapshot, and Data-Delivery Engine.
//!
//! Implements RFC 0001 (Rev 10 — Pre-Freeze) normative contracts:
//! - Contract 1 (`format`, `crypto`, `codecs`, `writer`, `reader`): `.ld2` / `.col.ld2` binary file format
//! - Contract 2 (`manifest`): `LDSM`, `LDPG`, and `LDSV` binary schemas & content addressing
//! - Contract 3 (`planner`): Cloud Range Planner with post-coalescing collapse ratio `R`

use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
use std::sync::Mutex;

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
    static POOL_INIT_LOCK: Mutex<()> = Mutex::new(());

    let pid = std::process::id();
    if POOL_PID.load(Ordering::Acquire) == pid {
        let ptr = POOL_PTR.load(Ordering::Acquire);
        if !ptr.is_null() {
            // SAFETY: `POOL_PTR` is published via `Box::into_raw` before `POOL_PID` (Release)
            // and intentionally never freed, so `&*ptr` is valid for `'static`.
            return unsafe { &*ptr };
        }
    }

    let _guard = POOL_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if POOL_PID.load(Ordering::Acquire) == pid {
        let ptr = POOL_PTR.load(Ordering::Acquire);
        if !ptr.is_null() {
            // SAFETY: see above.
            return unsafe { &*ptr };
        }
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
        .unwrap_or_else(|e| panic!("failed to initialize 1-thread LDV2 Rayon fallback pool: {e}"));
    let leaked: *mut rayon::ThreadPool = Box::into_raw(Box::new(built));
    POOL_PTR.store(leaked, Ordering::Release);
    POOL_PID.store(pid, Ordering::Release);
    // SAFETY: `leaked` was allocated via `Box::into_raw` and is intentionally never freed.
    unsafe { &*leaked }
}
