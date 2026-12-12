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
pub(crate) fn ldv2_rayon_pool() -> Arc<rayon::ThreadPool> {
    let pid = std::process::id();
    let mut guard = RAYON_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if RAYON_POOL_PID.load(Ordering::Acquire) == pid {
        if let Some(pool) = guard.as_ref() {
            return Arc::clone(pool);
        }
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 32))
        .unwrap_or(4);
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("ldv2-worker-{i}"))
            .build()
            .expect("failed to initialize LDV2 Rayon thread pool"),
    );
    *guard = Some(Arc::clone(&pool));
    RAYON_POOL_PID.store(pid, Ordering::Release);
    pool
}
