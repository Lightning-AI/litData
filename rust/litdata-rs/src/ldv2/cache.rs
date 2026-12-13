//! Contract 3 §2 Crash-Safe Hybrid Shared Node-Local Cache.
//!
//! Features:
//! - Multi-tenant `0o700` per-UID directory keyed by 128-bit BLAKE3 of canonical scope.
//! - Trailing 16-byte integrity footer (`*b"LDCB"`, `ver_flags: u32 = 1`, `xxhash3_64: u64`
//!   at EOF-16) preserving offset-0 64B SIMD / 4 KiB `O_DIRECT` alignment!
//! - Deadlock-free single-flight coalescing on a 4,096-byte `flight.lock` file:
//!   - Strictly ascending `stripe_idx` acquisition order (`0..4096`), eliminating AB-BA deadlocks.
//!   - Fresh `fd` per lock guard on Linux using **`F_OFD_SETLK`** (auto-released by kernel on
//!     `SIGKILL` / OOM kill; works cleanly across both threads and multi-GPU processes).
//!   - Portable striped `Mutex` + advisory `flock` fallback on non-Linux hosts (macOS local dev).
//! - Crash-safe open-fd eviction (never disturbs active readers; skips `.tmp.<pid>.*` < 1 hour
//!   or owned by a live PID).
//! - Full telemetry counters (`CacheStats`).

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
#[cfg(not(target_os = "linux"))]
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime};

#[cfg(unix)]
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64;

use crate::ldv2::format::{generate_uuid_v4, uuid_to_hex, Ldv2Error, Ldv2Result};
use crate::ldv2::manifest::blake3_256;
use crate::ldv2::store::check_not_fuse;

#[inline]
fn cache_key_hash16(bytes: &[u8]) -> [u8; 16] {
    let full = blake3_256(bytes);
    let mut out = [0u8; 16];
    out.copy_from_slice(&full[..16]);
    out
}

/// Atomically renames `tmp` onto `dst`, retrying transient Windows sharing/access conflicts
/// (`ERROR_ACCESS_DENIED`=5, `ERROR_SHARING_VIOLATION`=32, `ERROR_LOCK_VIOLATION`=33) and
/// `AlreadyExists` replace races within a single bounded retry loop.
pub(crate) fn atomic_rename_replace(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        let is_transient = |e: &std::io::Error| {
            matches!(
                e.kind(),
                std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::ResourceBusy
            ) || matches!(e.raw_os_error(), Some(5 | 32 | 33))
        };
        let mut last_err = None;
        for attempt in 0..8u32 {
            match fs::rename(tmp, dst) {
                Ok(()) => return Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    match fs::remove_file(dst) {
                        Ok(()) => {}
                        Err(re) if re.kind() == std::io::ErrorKind::NotFound => {}
                        Err(re) if is_transient(&re) => {
                            last_err = Some(re);
                            std::thread::sleep(Duration::from_millis(10 * (attempt as u64 + 1)));
                            continue;
                        }
                        Err(re) => return Err(re),
                    }
                    match fs::rename(tmp, dst) {
                        Ok(()) => return Ok(()),
                        Err(re)
                            if re.kind() == std::io::ErrorKind::AlreadyExists
                                || is_transient(&re) =>
                        {
                            last_err = Some(re);
                            std::thread::sleep(Duration::from_millis(10 * (attempt as u64 + 1)));
                        }
                        Err(re) => return Err(re),
                    }
                }
                Err(e) if is_transient(&e) => {
                    last_err = Some(e);
                    std::thread::sleep(Duration::from_millis(10 * (attempt as u64 + 1)));
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or_else(|| std::io::Error::other("rename failed")))
    }
    #[cfg(not(windows))]
    {
        fs::rename(tmp, dst)
    }
}

pub const CACHE_FOOTER_MAGIC: [u8; 4] = *b"LDCB";
pub const CACHE_FOOTER_VER_FLAGS: u32 = 1;
pub const CACHE_FOOTER_SIZE: usize = 16;
pub const FLIGHT_LOCK_STRIPES: usize = 4096;
pub const DEFAULT_CACHE_BLOCK_SIZE: u64 = 256 * 1024; // 256 KiB

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CacheStatsSnapshot {
    pub cache_hit_bytes: u64,
    pub cache_miss_bytes: u64,
    pub remote_fetch_bytes: u64,
    pub coalesced_requests: u64,
    pub duplicate_fetches_prevented: u64,
    pub eviction_bytes: u64,
    pub cache_corrupt_evictions: u64,
}

#[derive(Default)]
pub struct CacheStats {
    pub cache_hit_bytes: AtomicU64,
    pub cache_miss_bytes: AtomicU64,
    pub remote_fetch_bytes: AtomicU64,
    pub coalesced_requests: AtomicU64,
    pub duplicate_fetches_prevented: AtomicU64,
    pub eviction_bytes: AtomicU64,
    pub cache_corrupt_evictions: AtomicU64,
}

impl CacheStats {
    pub fn snapshot(&self) -> CacheStatsSnapshot {
        CacheStatsSnapshot {
            cache_hit_bytes: self.cache_hit_bytes.load(Ordering::Relaxed),
            cache_miss_bytes: self.cache_miss_bytes.load(Ordering::Relaxed),
            remote_fetch_bytes: self.remote_fetch_bytes.load(Ordering::Relaxed),
            coalesced_requests: self.coalesced_requests.load(Ordering::Relaxed),
            duplicate_fetches_prevented: self.duplicate_fetches_prevented.load(Ordering::Relaxed),
            eviction_bytes: self.eviction_bytes.load(Ordering::Relaxed),
            cache_corrupt_evictions: self.cache_corrupt_evictions.load(Ordering::Relaxed),
        }
    }
}

#[cfg(not(target_os = "linux"))]
const NON_LINUX_LOCK_SHARDS: usize = 16;

/// Striped process-local fallback locks used alongside sharded `File::lock` on non-Linux hosts.
#[cfg(not(target_os = "linux"))]
fn local_stripe_mutexes() -> &'static [Mutex<()>] {
    static STRIPES: OnceLock<Vec<Mutex<()>>> = OnceLock::new();
    STRIPES.get_or_init(|| (0..NON_LINUX_LOCK_SHARDS).map(|_| Mutex::new(())).collect())
}

/// Guard holding one or more `flight.lock` stripes in strictly ascending `stripe_idx` order.
pub struct StripeLockGuard {
    #[cfg(target_os = "linux")]
    _fd: File,
    // Declare `_files` before `_guards`: Rust drops struct fields in declaration order, so
    // cross-process `flock` handles release BEFORE the in-process `MutexGuard`s (strict LIFO).
    #[cfg(not(target_os = "linux"))]
    _files: Vec<File>,
    #[cfg(not(target_os = "linux"))]
    _guards: Vec<std::sync::MutexGuard<'static, ()>>,
}

fn stripe_index(key_hash: &[u8; 16]) -> u16 {
    let v = u16::from_le_bytes([key_hash[0], key_hash[1]]);
    v & ((FLIGHT_LOCK_STRIPES as u16) - 1)
}

#[cfg(target_os = "linux")]
fn acquire_stripes(flight_lock_path: &Path, mut stripes: Vec<u16>) -> Ldv2Result<StripeLockGuard> {
    static JITTER_SEQ: AtomicU64 = AtomicU64::new(1);

    // Strictly ascending deduplicated stripe_idx ordering -> deadlock-free!
    stripes.sort_unstable();
    stripes.dedup();

    // Linux `libc::F_OFD_SETLK`: non-blocking open-file-description lock with jittered exponential
    // backoff (Contract 3 §2.1: avoids signal-interrupted kernel sleep queues while guaranteeing
    // kernel auto-release on close()/SIGKILL and full cross-thread + cross-process exclusion).
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(flight_lock_path)?;
    let fd = file.as_raw_fd();
    let seq = JITTER_SEQ.fetch_add(1, Ordering::Relaxed);
    let tid_seed = (std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ seq.wrapping_mul(0x94D0_49BB_1331_11EB);
    for stripe in stripes {
        let fl = libc::flock {
            l_type: libc::F_WRLCK as i16,
            l_whence: libc::SEEK_SET as i16,
            l_start: stripe as libc::off_t,
            l_len: 1,
            l_pid: 0, // MUST be 0 for F_OFD_SETLK
        };
        let mut backoff_us: u64 = 1_000; // 1 ms initial, capped at 50 ms
        let mut attempt: u64 = 0;
        loop {
            let rc = unsafe { libc::fcntl(fd, libc::F_OFD_SETLK, &fl) };
            if rc == 0 {
                break;
            }
            let err = std::io::Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::EINTR) => continue,
                Some(libc::EAGAIN) | Some(libc::EACCES) => {
                    attempt = attempt.wrapping_add(1);
                    let jitter_mix = tid_seed
                        .wrapping_add((stripe as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                        .wrapping_add(attempt.wrapping_mul(0x94D0_49BB_1331_11EB));
                    let jitter_us = jitter_mix % (backoff_us / 2).max(1);
                    std::thread::sleep(std::time::Duration::from_micros(backoff_us + jitter_us));
                    backoff_us = (backoff_us.saturating_mul(2)).min(50_000);
                }
                _ => return Err(Ldv2Error::Io(format!("F_OFD_SETLK failed: {err}"))),
            }
        }
    }
    Ok(StripeLockGuard { _fd: file })
}

#[cfg(not(target_os = "linux"))]
fn acquire_stripes(lock_dir: &Path, stripes: Vec<u16>) -> Ldv2Result<StripeLockGuard> {
    let mut shards: Vec<usize> = stripes
        .into_iter()
        .map(|s| (s as usize) % NON_LINUX_LOCK_SHARDS)
        .collect();
    shards.sort_unstable();
    shards.dedup();

    let table = local_stripe_mutexes();
    let mut guards = Vec::with_capacity(shards.len());
    let mut files = Vec::with_capacity(shards.len());
    for shard in shards {
        let g = table[shard].lock().unwrap_or_else(|e| e.into_inner());
        guards.push(g);
        let shard_path = lock_dir.join(format!("flight-{shard:02}.lock"));
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&shard_path)?;
        file.lock()
            .map_err(|e| Ldv2Error::Io(format!("sharded cache lock failed: {e}")))?;
        files.push(file);
    }
    Ok(StripeLockGuard {
        _files: files,
        _guards: guards,
    })
}

/// Crash-safe shared node-local cache instance for one dataset namespace.
pub struct NodeCache {
    root: PathBuf,
    flight_lock_path: PathBuf,
    pub block_size: u64,
    pub max_bytes: u64,
    pub stats: Arc<CacheStats>,
    approx_bytes: Arc<AtomicU64>,
    write_ops: AtomicU64,
    /// Packed `(owner_pid << 1) | in_flight` state guarding background eviction across threads and forks.
    evict_state: Arc<AtomicU64>,
}

impl NodeCache {
    /// Opens or initializes a `0o700` multi-tenant-isolated node-local cache directory.
    pub fn open(
        base_dir: &Path,
        canonical_scope: &str,
        block_size: u64,
        max_bytes: u64,
    ) -> Ldv2Result<Self> {
        check_not_fuse(base_dir)?;
        #[cfg(unix)]
        let user_tag = format!("u{}", unsafe { libc::geteuid() });
        #[cfg(not(unix))]
        let user_tag = std::env::var("USERNAME")
            .unwrap_or_else(|_| "user".into())
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect::<String>();
        let scope_hash = uuid_to_hex(&cache_key_hash16(canonical_scope.as_bytes()));
        let root = base_dir.join(format!("{user_tag}-{scope_hash}"));
        #[cfg(unix)]
        {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&root)?;
            fs::set_permissions(&root, fs::Permissions::from_mode(0o700))?;
        }
        #[cfg(not(unix))]
        fs::create_dir_all(&root)?;

        #[cfg(target_os = "linux")]
        let flight_lock_path = {
            let p = root.join("flight.lock");
            if !p.exists() {
                let f = OpenOptions::new()
                    .create(true)
                    .truncate(false)
                    .write(true)
                    .open(&p)?;
                f.set_len(FLIGHT_LOCK_STRIPES as u64)?;
                f.sync_all()?;
            }
            p
        };
        #[cfg(not(target_os = "linux"))]
        let flight_lock_path = {
            let p = root.join("locks");
            fs::create_dir_all(&p)?;
            p
        };

        Ok(Self {
            root,
            flight_lock_path,
            block_size: block_size.max(4096),
            max_bytes,
            stats: Arc::new(CacheStats::default()),
            approx_bytes: Arc::new(AtomicU64::new(0)),
            write_ops: AtomicU64::new(0),
            evict_state: Arc::new(AtomicU64::new((std::process::id() as u64) << 1)),
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn entry_path(&self, key_hash: &[u8; 16]) -> PathBuf {
        let hex = uuid_to_hex(key_hash);
        self.root.join(&hex[0..2]).join(format!("{hex}.ldcb"))
    }

    /// Reads and verifies a cached `.ldcb` file (trailing 16B `LDCB` + `xxHash3-64` footer).
    /// When `expected_len` is `Some(n)`, entries with a different payload length are treated as
    /// corrupt and evicted automatically.
    /// Returns `Ok(Some(payload))` on hit, `Ok(None)` on miss or corrupted entry.
    fn read_verified_entry(
        &self,
        path: &Path,
        expected_len: Option<usize>,
    ) -> Ldv2Result<Option<Vec<u8>>> {
        let mut f = match File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Ldv2Error::Io(e.to_string())),
        };
        let meta = f.metadata()?;
        let len = meta.len() as usize;
        if len < CACHE_FOOTER_SIZE {
            drop(f);
            let _ = fs::remove_file(path);
            self.stats
                .cache_corrupt_evictions
                .fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        let payload_len = len - CACHE_FOOTER_SIZE;
        if let Some(exp) = expected_len {
            if payload_len != exp {
                drop(f);
                let _ = fs::remove_file(path);
                self.stats
                    .cache_corrupt_evictions
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
        }
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)?;
        let mtime = meta.modified().ok();
        drop(f);
        let footer = &buf[payload_len..];
        let magic = &footer[0..4];
        let ver_flags = u32::from_le_bytes(footer[4..8].try_into().unwrap());
        let stored_hash = u64::from_le_bytes(footer[8..16].try_into().unwrap());
        if magic != CACHE_FOOTER_MAGIC
            || ver_flags != CACHE_FOOTER_VER_FLAGS
            || xxh3_64(&buf[..payload_len]) != stored_hash
        {
            let _ = fs::remove_file(path);
            self.stats
                .cache_corrupt_evictions
                .fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        // Best-effort LRU touch when entry mtime is older than 60s (avoids write amplification on hot hits).
        if let Some(mt) = mtime {
            let now = SystemTime::now();
            if now.duration_since(mt).unwrap_or_default() >= Duration::from_secs(60) {
                if let Ok(wf) = OpenOptions::new().write(true).open(path) {
                    let _ = wf.set_modified(now);
                }
            }
        }
        buf.truncate(payload_len);
        Ok(Some(buf))
    }

    /// Atomically publishes `payload` with trailing 16B `LDCB` `xxHash3-64` footer via `.tmp.<pid>.<nonce>` -> `rename()`.
    fn write_entry_atomic(&self, path: &Path, payload: &[u8]) -> Ldv2Result<()> {
        let entry_sz = (payload.len() + CACHE_FOOTER_SIZE) as u64;
        // Skip caching single objects larger than the entire cache budget (avoids write-then-self-evict thrash).
        if self.max_bytes > 0 && entry_sz > self.max_bytes {
            return Ok(());
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let nonce = uuid_to_hex(&generate_uuid_v4()?);
        let pid = std::process::id();
        let tmp_path = path.parent().unwrap().join(format!(".tmp.{pid}.{nonce}"));
        let hash = xxh3_64(payload);
        let write_res: Ldv2Result<()> = (|| {
            let mut f = File::create(&tmp_path)?;
            f.write_all(payload)?;
            f.write_all(&CACHE_FOOTER_MAGIC)?;
            f.write_all(&CACHE_FOOTER_VER_FLAGS.to_le_bytes())?;
            f.write_all(&hash.to_le_bytes())?;
            f.flush()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        if let Err(e) = atomic_rename_replace(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e.into());
        }
        let approx = self.approx_bytes.fetch_add(entry_sz, Ordering::Relaxed) + entry_sz;
        let ops = self.write_ops.fetch_add(1, Ordering::Relaxed) + 1;
        if self.max_bytes > 0 && (approx > self.max_bytes || ops.is_multiple_of(64)) {
            // For small test caches (< 1 MiB) or hard-cap 2x overrun, evict synchronously for deterministic bounds.
            // For normal production NVMe caches (>= 1 MiB), offload directory walking to a single coalesced
            // background thread so hot remote reads never stall on 256-shard readdir+stat!
            if self.max_bytes < 1024 * 1024 || approx > self.max_bytes.saturating_mul(2) {
                let _ = self.evict_preserving(None, Some(path));
            } else {
                let cur_pid = std::process::id() as u64;
                let running = (cur_pid << 1) | 1;
                let mut prev = self.evict_state.load(Ordering::Acquire);
                let acquired = loop {
                    let prev_pid = prev >> 1;
                    let in_flight = (prev & 1) != 0;
                    if prev_pid == cur_pid && in_flight {
                        break false;
                    }
                    match self.evict_state.compare_exchange_weak(
                        prev,
                        running,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break true,
                        Err(actual) => prev = actual,
                    }
                };
                if acquired {
                    struct EvictFlightGuard {
                        state: Arc<AtomicU64>,
                        expected: u64,
                    }
                    impl Drop for EvictFlightGuard {
                        fn drop(&mut self) {
                            let _ = self.state.compare_exchange(
                                self.expected,
                                self.expected & !1,
                                Ordering::Release,
                                Ordering::Relaxed,
                            );
                        }
                    }
                    let guard = EvictFlightGuard {
                        state: Arc::clone(&self.evict_state),
                        expected: running,
                    };
                    let root = self.root.clone();
                    let budget = self.max_bytes;
                    let preserve_owned = path.to_path_buf();
                    let approx_ref = Arc::clone(&self.approx_bytes);
                    let stats_ref = Arc::clone(&self.stats);
                    let spawned = std::thread::Builder::new()
                        .name("ldv2-cache-evict".into())
                        .spawn(move || {
                            let _guard = guard;
                            let _ = evict_dir_preserving(
                                &root,
                                budget,
                                Some(preserve_owned.as_path()),
                                &approx_ref,
                                &stats_ref,
                            );
                        });
                    if spawned.is_err() {
                        let _ = self.evict_preserving(None, Some(path));
                    }
                }
            }
        }
        Ok(())
    }

    /// Directly stores a verified payload into the cache under `cache_key` (used after remote
    /// integrity/AEAD verification succeeds so unverified bytes never poison the cache).
    pub fn put_verified_exact(&self, cache_key: &str, payload: &[u8]) -> Ldv2Result<()> {
        let key_hash = cache_key_hash16(cache_key.as_bytes());
        let path = self.entry_path(&key_hash);
        self.write_entry_atomic(&path, payload)
    }

    /// Removes a specific cached entry (e.g. if a zero-copy mmap read detects corruption).
    pub fn remove_exact(&self, cache_key: &str) {
        let key_hash = cache_key_hash16(cache_key.as_bytes());
        let path = self.entry_path(&key_hash);
        if fs::remove_file(&path).is_ok() {
            self.stats
                .cache_corrupt_evictions
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    #[cfg(unix)]
    fn try_mmap_entry_inner(
        &self,
        cache_key: &str,
        verify_xxh3: bool,
    ) -> Ldv2Result<Option<(Arc<Mmap>, usize, u64)>> {
        let key_hash = cache_key_hash16(cache_key.as_bytes());
        let path = self.entry_path(&key_hash);
        let f = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Ldv2Error::Io(e.to_string())),
        };
        let meta = f.metadata()?;
        let len = meta.len() as usize;
        if len < CACHE_FOOTER_SIZE {
            drop(f);
            let _ = fs::remove_file(&path);
            self.stats
                .cache_corrupt_evictions
                .fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        let payload_len = len - CACHE_FOOTER_SIZE;
        let mmap = unsafe { memmap2::MmapOptions::new().map(&f)? };
        if mmap.len() != len {
            drop(mmap);
            drop(f);
            let _ = fs::remove_file(&path);
            self.stats
                .cache_corrupt_evictions
                .fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        let footer = &mmap[payload_len..];
        let magic = &footer[0..4];
        let ver_flags = u32::from_le_bytes(footer[4..8].try_into().unwrap());
        let expected_hash = u64::from_le_bytes(footer[8..16].try_into().unwrap());
        let magic_ok = magic == CACHE_FOOTER_MAGIC && ver_flags == CACHE_FOOTER_VER_FLAGS;
        if !magic_ok || (verify_xxh3 && xxh3_64(&mmap[..payload_len]) != expected_hash) {
            drop(mmap);
            drop(f);
            let _ = fs::remove_file(&path);
            self.stats
                .cache_corrupt_evictions
                .fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        // Best-effort LRU touch when entry mtime is older than 60s.
        if let Ok(mt) = meta.modified() {
            let now = SystemTime::now();
            if now.duration_since(mt).unwrap_or_default() >= Duration::from_secs(60) {
                if let Ok(wf) = OpenOptions::new().write(true).open(&path) {
                    let _ = wf.set_modified(now);
                }
            }
        }
        self.stats
            .cache_hit_bytes
            .fetch_add(payload_len as u64, Ordering::Relaxed);
        Ok(Some((Arc::new(mmap), payload_len, expected_hash)))
    }

    /// Zero-copy `mmap` lookup for immutable full-chunk `.ldcb` entries.
    /// Verifies the trailing `LDCB` footer and `xxh3_64` digest directly over the mapped payload
    /// (evicting corrupt entries automatically) while avoiding a 64 MB heap allocation and copy.
    #[cfg(unix)]
    pub fn try_mmap_verified_entry(
        &self,
        cache_key: &str,
    ) -> Ldv2Result<Option<(Arc<Mmap>, usize)>> {
        Ok(self
            .try_mmap_entry_inner(cache_key, true)?
            .map(|(mmap, payload_len, _)| (mmap, payload_len)))
    }

    /// Fast zero-copy `mmap` lookup that validates the trailing `LDCB` magic/version footer and
    /// returns `(mmap, payload_len, expected_xxh3)` without sweeping the entire payload with
    /// `xxh3_64`. ONLY safe when the caller verifies LDV2 header/footer integrity immediately and
    /// either confirms every payload region is end-to-end CRC32C/AEAD-protected or falls back to
    /// verifying `xxh3_64(&mmap[..payload_len]) == expected_xxh3`.
    #[cfg(unix)]
    pub fn try_mmap_magic_checked(
        &self,
        cache_key: &str,
    ) -> Ldv2Result<Option<(Arc<Mmap>, usize, u64)>> {
        self.try_mmap_entry_inner(cache_key, false)
    }

    #[cfg(not(unix))]
    pub fn try_mmap_verified_entry(
        &self,
        _cache_key: &str,
    ) -> Ldv2Result<Option<(Arc<memmap2::Mmap>, usize)>> {
        Ok(None)
    }

    #[cfg(not(unix))]
    pub fn try_mmap_magic_checked(
        &self,
        _cache_key: &str,
    ) -> Ldv2Result<Option<(Arc<memmap2::Mmap>, usize, u64)>> {
        Ok(None)
    }

    /// Acquires the per-key single-flight lock to coalesce concurrent cold fetches across
    /// threads and processes.
    pub fn lock_single_flight(&self, cache_key: &str) -> Ldv2Result<StripeLockGuard> {
        let key_hash = cache_key_hash16(cache_key.as_bytes());
        acquire_stripes(&self.flight_lock_path, vec![stripe_index(&key_hash)])
    }

    /// Records a prevented duplicate fetch after winning a double-checked single-flight hit.
    pub fn record_duplicate_fetch_prevented(&self) {
        self.stats
            .duplicate_fetches_prevented
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Fast cached entry lookup that validates the 16-byte `LDCB` magic/version trailer and
    /// returns `(payload, expected_xxh3)` without computing `xxh3_64`. ONLY safe when the caller
    /// verifies every returned byte via CRC32C / BLAKE3 / AES-256-GCM or checks `expected_xxh3`
    /// on fallback, evicting and re-fetching on mismatch.
    pub fn try_get_magic_checked_with_hash(
        &self,
        cache_key: &str,
    ) -> Ldv2Result<Option<(Vec<u8>, u64)>> {
        let key_hash = cache_key_hash16(cache_key.as_bytes());
        let path = self.entry_path(&key_hash);
        let mut f = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Ldv2Error::Io(e.to_string())),
        };
        let meta = f.metadata()?;
        let len = meta.len() as usize;
        if len < CACHE_FOOTER_SIZE {
            drop(f);
            let _ = fs::remove_file(&path);
            self.stats
                .cache_corrupt_evictions
                .fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        let payload_len = len - CACHE_FOOTER_SIZE;
        let mut buf = vec![0u8; len];
        if f.read_exact(&mut buf).is_err() {
            drop(f);
            let _ = fs::remove_file(&path);
            self.stats
                .cache_corrupt_evictions
                .fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        drop(f);
        let footer = &buf[payload_len..];
        let magic = &footer[0..4];
        let ver_flags = u32::from_le_bytes(footer[4..8].try_into().unwrap());
        let expected_hash = u64::from_le_bytes(footer[8..16].try_into().unwrap());
        if magic != CACHE_FOOTER_MAGIC || ver_flags != CACHE_FOOTER_VER_FLAGS {
            let _ = fs::remove_file(&path);
            self.stats
                .cache_corrupt_evictions
                .fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        if let Ok(mt) = meta.modified() {
            let now = SystemTime::now();
            if now.duration_since(mt).unwrap_or_default() >= Duration::from_secs(60) {
                if let Ok(wf) = OpenOptions::new().write(true).open(&path) {
                    let _ = wf.set_modified(now);
                }
            }
        }
        buf.truncate(payload_len);
        self.stats
            .cache_hit_bytes
            .fetch_add(payload_len as u64, Ordering::Relaxed);
        Ok(Some((buf, expected_hash)))
    }

    /// Fast cached entry lookup that validates the 16-byte `LDCB` magic/version trailer but skips
    /// `xxh3_64` hashing. ONLY safe when the caller immediately verifies every returned byte
    /// against an authenticated LDV2 CRC32C / BLAKE3 / AES-256-GCM tag and evicts + re-fetches
    /// on mismatch.
    pub fn try_get_magic_checked(&self, cache_key: &str) -> Ldv2Result<Option<Vec<u8>>> {
        Ok(self
            .try_get_magic_checked_with_hash(cache_key)?
            .map(|(buf, _)| buf))
    }

    /// Lock-free verified lookup of a cached entry without fetching on miss.
    pub fn try_get_exact(&self, cache_key: &str) -> Ldv2Result<Option<Vec<u8>>> {
        let key_hash = cache_key_hash16(cache_key.as_bytes());
        let path = self.entry_path(&key_hash);
        if let Some(hit) = self.read_verified_entry(&path, None)? {
            self.stats
                .cache_hit_bytes
                .fetch_add(hit.len() as u64, Ordering::Relaxed);
            return Ok(Some(hit));
        }
        Ok(None)
    }

    /// Fetches a whole immutable object (e.g. `LDSM`, `LDPG`, `LDSV`) or exact small span with
    /// single-flight coalescing.
    pub fn get_or_fetch_exact<F>(&self, cache_key: &str, fetch_fn: F) -> Ldv2Result<Vec<u8>>
    where
        F: FnOnce() -> Ldv2Result<Vec<u8>>,
    {
        let key_hash = cache_key_hash16(cache_key.as_bytes());
        let path = self.entry_path(&key_hash);

        // Lock-free fast path
        if let Some(hit) = self.read_verified_entry(&path, None)? {
            self.stats
                .cache_hit_bytes
                .fetch_add(hit.len() as u64, Ordering::Relaxed);
            return Ok(hit);
        }

        // Single-flight stripe lock
        let _guard = acquire_stripes(&self.flight_lock_path, vec![stripe_index(&key_hash)])?;
        // Double-check after acquiring lock (another process/thread may have just populated it!)
        if let Some(hit) = self.read_verified_entry(&path, None)? {
            self.stats
                .duplicate_fetches_prevented
                .fetch_add(1, Ordering::Relaxed);
            self.stats
                .cache_hit_bytes
                .fetch_add(hit.len() as u64, Ordering::Relaxed);
            return Ok(hit);
        }

        let data = fetch_fn()?;
        self.stats
            .cache_miss_bytes
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        self.stats
            .remote_fetch_bytes
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        self.write_entry_atomic(&path, &data)?;
        Ok(data)
    }

    /// Fetches a byte range `[start..end)` of `obj_identity` (`<= total_len`) backed by fixed
    /// aligned blocks (`self.block_size`), acquiring stripe locks in strictly ascending order!
    pub fn get_or_fetch_blocks<F>(
        &self,
        obj_identity: &str,
        start: u64,
        end: u64,
        total_len: u64,
        mut fetch_range: F,
    ) -> Ldv2Result<Vec<u8>>
    where
        F: FnMut(u64, u64) -> Ldv2Result<Vec<u8>>,
    {
        let end = end.min(total_len);
        if start >= end {
            return Ok(Vec::new());
        }
        let bs = self.block_size;
        let first_blk = start / bs;
        let last_blk = (end - 1) / bs;
        let num_blks = (last_blk - first_blk + 1) as usize;

        let mut blk_keys = Vec::with_capacity(num_blks);
        let mut blk_hashes = Vec::with_capacity(num_blks);
        for b in first_blk..=last_blk {
            let k = format!("blk:{obj_identity}:{bs}:{b}");
            blk_hashes.push(cache_key_hash16(k.as_bytes()));
            blk_keys.push((b, k));
        }

        // Fast pass: check which blocks are missing (validate exact expected block length!)
        let mut results: Vec<Option<Vec<u8>>> = vec![None; num_blks];
        let mut missing_indices = Vec::new();
        for i in 0..num_blks {
            let b_start = blk_keys[i].0 * bs;
            let b_end = ((blk_keys[i].0 + 1) * bs).min(total_len);
            let exp_len = (b_end - b_start) as usize;
            let p = self.entry_path(&blk_hashes[i]);
            if let Some(bytes) = self.read_verified_entry(&p, Some(exp_len))? {
                self.stats
                    .cache_hit_bytes
                    .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                results[i] = Some(bytes);
            } else {
                missing_indices.push(i);
            }
        }

        if !missing_indices.is_empty() {
            // Acquire ALL missing stripes in strictly ascending stripe_idx order!
            let stripes: Vec<u16> = missing_indices
                .iter()
                .map(|&i| stripe_index(&blk_hashes[i]))
                .collect();
            let _guard = acquire_stripes(&self.flight_lock_path, stripes)?;

            // Re-check under lock and coalesce contiguous missing runs
            let mut still_missing = Vec::new();
            for &i in &missing_indices {
                let b_start = blk_keys[i].0 * bs;
                let b_end = ((blk_keys[i].0 + 1) * bs).min(total_len);
                let exp_len = (b_end - b_start) as usize;
                let p = self.entry_path(&blk_hashes[i]);
                if let Some(bytes) = self.read_verified_entry(&p, Some(exp_len))? {
                    self.stats
                        .duplicate_fetches_prevented
                        .fetch_add(1, Ordering::Relaxed);
                    self.stats
                        .cache_hit_bytes
                        .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                    results[i] = Some(bytes);
                } else {
                    still_missing.push(i);
                }
            }

            // Coalesce consecutive missing blocks into contiguous remote range fetches!
            let mut run_idx = 0;
            while run_idx < still_missing.len() {
                let run_start = still_missing[run_idx];
                let mut run_end = run_start;
                while run_idx + 1 < still_missing.len() && still_missing[run_idx + 1] == run_end + 1
                {
                    run_idx += 1;
                    run_end = still_missing[run_idx];
                }
                let byte_start = blk_keys[run_start].0 * bs;
                let byte_end = ((blk_keys[run_end].0 + 1) * bs).min(total_len);
                let fetched = fetch_range(byte_start, byte_end)?;
                self.stats
                    .coalesced_requests
                    .fetch_add(1, Ordering::Relaxed);
                self.stats
                    .remote_fetch_bytes
                    .fetch_add(fetched.len() as u64, Ordering::Relaxed);
                self.stats
                    .cache_miss_bytes
                    .fetch_add(fetched.len() as u64, Ordering::Relaxed);

                let mut off = 0usize;
                for idx in run_start..=run_end {
                    let b_start = blk_keys[idx].0 * bs;
                    let b_end = ((blk_keys[idx].0 + 1) * bs).min(total_len);
                    let b_len = (b_end - b_start) as usize;
                    if off + b_len > fetched.len() {
                        return Err(Ldv2Error::Io(
                            "short remote range read for cache block".into(),
                        ));
                    }
                    let slice = fetched[off..off + b_len].to_vec();
                    off += b_len;
                    let p = self.entry_path(&blk_hashes[idx]);
                    self.write_entry_atomic(&p, &slice)?;
                    results[idx] = Some(slice);
                }
                run_idx += 1;
            }
        }

        // Assemble exact `[start..end)` output slice
        let mut out = Vec::with_capacity((end - start) as usize);
        for (i, blk_opt) in results.into_iter().enumerate() {
            let blk = blk_opt.unwrap();
            let b_start = blk_keys[i].0 * bs;
            let slice_start = start.saturating_sub(b_start) as usize;
            let slice_end = (end - b_start).min(blk.len() as u64) as usize;
            if slice_start > slice_end || slice_end > blk.len() {
                return Err(Ldv2Error::Corruption(
                    "cached block length shorter than requested slice".into(),
                ));
            }
            out.extend_from_slice(&blk[slice_start..slice_end]);
        }
        Ok(out)
    }

    /// Crash-safe open-fd LRU/mtime eviction down to `self.max_bytes` (or explicit `target_bytes`).
    /// Never removes `.tmp.<pid>.*` files younger than 1 hour or owned by a live PID!
    pub fn evict(&self, target_bytes: Option<u64>) -> Ldv2Result<u64> {
        self.evict_preserving(target_bytes, None)
    }

    fn evict_preserving(
        &self,
        target_bytes: Option<u64>,
        preserve: Option<&Path>,
    ) -> Ldv2Result<u64> {
        let budget = target_bytes.unwrap_or(self.max_bytes);
        evict_dir_preserving(
            &self.root,
            budget,
            preserve,
            &self.approx_bytes,
            &self.stats,
        )
    }
}

fn evict_dir_preserving(
    root: &Path,
    budget: u64,
    preserve: Option<&Path>,
    approx_bytes: &AtomicU64,
    stats: &CacheStats,
) -> Ldv2Result<u64> {
    let now = SystemTime::now();
    let mut entries: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
    let mut total = 0u64;

    for shard in fs::read_dir(root)? {
        let shard = shard?;
        if !shard.file_type()?.is_dir() {
            continue;
        }
        for item in fs::read_dir(shard.path())? {
            let item = item?;
            let path = item.path();
            let name = item.file_name();
            let name_str = name.to_string_lossy();
            let meta = match item.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);

            // Clean up abandoned .tmp.<pid>.* only if > 1h old AND pid not alive
            if let Some(rest) = name_str.strip_prefix(".tmp.") {
                let age = now.duration_since(mtime).unwrap_or_default();
                #[cfg(unix)]
                let alive = rest
                    .split('.')
                    .next()
                    .and_then(|s| s.parse::<i32>().ok())
                    .filter(|&pid| pid > 0)
                    .is_some_and(|pid| {
                        let rc = unsafe { libc::kill(pid, 0) };
                        rc == 0
                            || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
                    });
                #[cfg(not(unix))]
                let alive = {
                    let _ = rest;
                    false
                };
                if age > Duration::from_secs(3600) && !alive {
                    let _ = fs::remove_file(&path);
                }
                continue;
            }

            if name_str.ends_with(".ldcb") {
                let sz = meta.len();
                total += sz;
                entries.push((path, sz, mtime));
            }
        }
    }

    if total <= budget {
        approx_bytes.store(total, Ordering::Relaxed);
        return Ok(0);
    }

    // Oldest mtime first (open-fd semantics guarantee active readers keep reading safely!)
    entries.sort_by_key(|(_, _, mtime)| *mtime);
    let mut evicted = 0u64;
    for (path, sz, _) in entries {
        if total <= budget {
            break;
        }
        if preserve.is_some_and(|p| p == path) {
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(sz);
            evicted += sz;
        }
    }
    approx_bytes.store(total, Ordering::Relaxed);
    stats.eviction_bytes.fetch_add(evicted, Ordering::Relaxed);
    Ok(evicted)
}
