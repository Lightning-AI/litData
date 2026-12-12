//! LDV2: Unified Multimodal Storage, Snapshot, and Data-Delivery Engine.
//!
//! Implements RFC 0001 (Rev 10 — Pre-Freeze) normative contracts:
//! - Contract 1 (`format`, `crypto`, `codecs`, `writer`, `reader`): `.ld2` / `.col.ld2` binary file format
//! - Contract 2 (`manifest`): `LDSM`, `LDPG`, and `LDSV` binary schemas & content addressing
//! - Contract 3 (`planner`): Cloud Range Planner with post-coalescing collapse ratio `R`

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

pub mod cache;
pub mod codecs;
pub mod crypto;
pub mod format;
pub mod manifest;
pub mod planner;
pub mod reader;
pub mod store;
pub mod writer;

#[cfg(feature = "python")]
pub mod py_bindings;

#[cfg(test)]
mod tests;

static RAYON_POOL_PID: AtomicU32 = AtomicU32::new(0);
static RAYON_POOL: Mutex<Option<Arc<rayon::ThreadPool>>> = Mutex::new(None);

/// Returns a dedicated, fork-safe Rayon `ThreadPool` for LDV2 encode/decode/hashing work.
///
/// Using a dedicated PID-checked pool rather than Rayon's global thread pool eliminates the
/// post-`os.fork()` deadlock hazard in Python multiprocessing DataLoader workers (D6).
/// When a child process observes a PID change after `fork()`, the inherited dead parent
/// pool is intentionally leaked via `std::mem::forget` rather than dropped, avoiding hangs
/// on joining dead parent worker threads.
pub(crate) fn ldv2_rayon_pool() -> Arc<rayon::ThreadPool> {
    let pid = std::process::id();
    let mut guard = RAYON_POOL.lock().unwrap_or_else(|e| e.into_inner());
    let old_pid = RAYON_POOL_PID.load(Ordering::Acquire);
    if old_pid == pid {
        if let Some(pool) = guard.as_ref() {
            return Arc::clone(pool);
        }
    } else if old_pid != 0 {
        if let Some(dead_pool) = guard.take() {
            std::mem::forget(dead_pool);
        }
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 32))
        .unwrap_or(4);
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
    let pool = Arc::new(built);
    *guard = Some(Arc::clone(&pool));
    RAYON_POOL_PID.store(pid, Ordering::Release);
    pool
}
