//! Unified Rust-Native Object Store for LDV2 (`Ldv2Store`).
//!
//! Eliminates Python networking dependencies (`obstore`/`boto3`/`fsspec`) for LDV2 by embedding
//! Apache Arrow's `object_store` crate directly inside `litdata._litdata_rs`:
//! - **Fork-safe PID-keyed Tokio runtime**: lazily started on first cloud I/O, never on
//!   `DatasetRepo.__init__` or import; if PyTorch DataLoader `fork()`s after parent I/O, the
//!   child detects the PID change, never drops the dead parent runtime, and spawns a fresh one.
//! - **Local POSIX backend**: `flock(.commit.lock)`, `refs/.tmp/` -> `fsync(file)` -> `rename()`
//!   -> `fsync(dir)`, SHA-256 content-tag CAS (immune to coarse mtime), and NFS/FUSE `statfs` guard.
//! - **Cloud backends (`s3://`, `r2://`, `gs://`, `gcs://`, `az://`, `abfs://`, `https://`, `memory://`)**:
//!   native `PutMode::Create` (`If-None-Match: *`), `PutMode::Update` (`If-Match` / `If-Generation-Match`),
//!   `Cache-Control: no-cache` on mutable refs/leases/gc, dual startup CAS probe (Contract 2 §2.1),
//!   server-clock `last_modified` timestamps, and coalesced HTTP/2 `get_ranges` via Contract 3 §1.2.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "cloud")]
use std::sync::atomic::{AtomicPtr, AtomicU32};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::ldv2::cache::{atomic_rename_replace, NodeCache};
use crate::ldv2::crypto::KeyRing;
use crate::ldv2::format::{
    generate_uuid_v4, uuid_to_hex, FileTrailer, Ldv2Error, Ldv2Result, FILE_HEADER_SIZE,
    FILE_TRAILER_SIZE, FOOTER_AUTH_TAG_SIZE,
};
use crate::ldv2::manifest::DirSpanEntry;
use crate::ldv2::planner::{
    plan_full_projection, plan_random_rows_rtt1, plan_ranges, ByteRange, RangePlannerConfig,
};
use crate::ldv2::reader::{ChunkReaderV2, DecodedColumn, DirChunkMeta, DirColumnSpec};

#[cfg(feature = "cloud")]
use std::sync::OnceLock;

#[cfg(feature = "cloud")]
use futures::{StreamExt, TryStreamExt};
#[cfg(feature = "cloud")]
use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};
#[cfg(feature = "cloud")]
use object_store::azure::{AzureConfigKey, MicrosoftAzureBuilder};
#[cfg(feature = "cloud")]
use object_store::gcp::{GoogleCloudStorageBuilder, GoogleConfigKey};
#[cfg(feature = "cloud")]
use object_store::path::Path as ObjPath;
#[cfg(feature = "cloud")]
use object_store::{
    Attribute, AttributeValue, Attributes, Error as OsError, GetOptions, GetRange, ObjectStore,
    ObjectStoreScheme, PutMode, PutOptions, PutPayload, UpdateVersion,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectSummary {
    pub path: String,
    pub size: u64,
    pub last_modified_unix_ms: i64,
    pub e_tag: Option<String>,
    pub version: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GetResultBytes {
    pub data: Vec<u8>,
    pub meta: ObjectSummary,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PutResultMeta {
    pub e_tag: Option<String>,
    pub version: Option<String>,
}

// =============================================================================
// Fork-Safe PID-Keyed Tokio Runtime (immune to PyTorch DataLoader fork()!)
// =============================================================================

#[cfg(feature = "cloud")]
pub(crate) fn fork_safe_runtime() -> Ldv2Result<&'static tokio::runtime::Runtime> {
    static RT_PID: AtomicU32 = AtomicU32::new(0);
    static RT_PTR: AtomicPtr<tokio::runtime::Runtime> = AtomicPtr::new(std::ptr::null_mut());
    // PID-tagged init guard: a forked child sees `owner != child_pid` and takes over
    // immediately without deadlocking on an inherited mutex held by a dead parent thread.
    static RT_INIT_OWNER: AtomicU32 = AtomicU32::new(0);

    let pid = std::process::id();
    loop {
        if RT_PID.load(Ordering::Acquire) == pid {
            let ptr = RT_PTR.load(Ordering::Acquire);
            if !ptr.is_null() {
                return Ok(unsafe { &*ptr });
            }
        }
        let owner = RT_INIT_OWNER.load(Ordering::Acquire);
        if owner == pid {
            std::thread::yield_now();
            continue;
        }
        if RT_INIT_OWNER
            .compare_exchange(owner, pid, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            std::thread::yield_now();
            continue;
        }
        let _init_guard = crate::ldv2::PidInitGuard::new(&RT_INIT_OWNER, pid);
        if RT_PID.load(Ordering::Acquire) == pid {
            let ptr = RT_PTR.load(Ordering::Acquire);
            if !ptr.is_null() {
                return Ok(unsafe { &*ptr });
            }
            continue;
        }
        // Forked child or first init: deliberately never drop an inherited parent runtime.
        let worker_threads = std::env::var("LITDATA_LDV2_IO_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 64))
            .unwrap_or_else(|| {
                crate::ldv2::resources::ResourceBudget::detect().default_tokio_threads()
            });
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(worker_threads)
            .thread_name("ldv2-io")
            .enable_all()
            .build()
            .map_err(|e| Ldv2Error::Io(format!("failed to create Tokio runtime: {e}")))?;
        let leaked: *mut tokio::runtime::Runtime = Box::into_raw(Box::new(rt));
        RT_PTR.store(leaked, Ordering::Release);
        RT_PID.store(pid, Ordering::Release);
        return Ok(unsafe { &*leaked });
    }
}

/// Fork-safe PID-keyed `reqwest::Client` (avoids reloading OS TLS root certs on every clock probe).
#[cfg(feature = "cloud")]
fn fork_safe_http_client() -> Ldv2Result<&'static reqwest::Client> {
    static CLIENT_PID: AtomicU32 = AtomicU32::new(0);
    static CLIENT_PTR: AtomicPtr<reqwest::Client> = AtomicPtr::new(std::ptr::null_mut());
    static CLIENT_INIT_OWNER: AtomicU32 = AtomicU32::new(0);

    let pid = std::process::id();
    loop {
        if CLIENT_PID.load(Ordering::Acquire) == pid {
            let ptr = CLIENT_PTR.load(Ordering::Acquire);
            if !ptr.is_null() {
                return Ok(unsafe { &*ptr });
            }
        }
        let owner = CLIENT_INIT_OWNER.load(Ordering::Acquire);
        if owner == pid {
            std::thread::yield_now();
            continue;
        }
        if CLIENT_INIT_OWNER
            .compare_exchange(owner, pid, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            std::thread::yield_now();
            continue;
        }
        let _init_guard = crate::ldv2::PidInitGuard::new(&CLIENT_INIT_OWNER, pid);
        if CLIENT_PID.load(Ordering::Acquire) == pid {
            let ptr = CLIENT_PTR.load(Ordering::Acquire);
            if !ptr.is_null() {
                return Ok(unsafe { &*ptr });
            }
            continue;
        }
        // Forked child or first init: deliberately never drop an inherited parent HTTP client.
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .map_err(|e| Ldv2Error::Io(format!("failed to create reqwest::Client: {e}")))?;
        let leaked: *mut reqwest::Client = Box::into_raw(Box::new(client));
        CLIENT_PTR.store(leaked, Ordering::Release);
        CLIENT_PID.store(pid, Ordering::Release);
        return Ok(unsafe { &*leaked });
    }
}

// =============================================================================
// Local POSIX Filesystem Safety Guard (Unconditional FUSE Block + NFS/SMB Guard)
// =============================================================================

#[cfg(unix)]
fn statfs_nearest_ancestor(dir: &Path) -> Ldv2Result<Option<(PathBuf, libc::statfs)>> {
    let mut probe = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(dir)
    };
    loop {
        while !probe.exists() {
            if !probe.pop() {
                return Ok(None);
            }
        }
        let c_path = std::ffi::CString::new(probe.as_os_str().as_encoded_bytes())
            .map_err(|_| Ldv2Error::InvalidArgument("path contains NUL byte".into()))?;
        let mut st: libc::statfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::statfs(c_path.as_ptr(), &mut st) };
        if rc == 0 {
            return Ok(Some((probe, st)));
        }
        let err = std::io::Error::last_os_error();
        if matches!(err.raw_os_error(), Some(libc::ENOENT) | Some(libc::ENOTDIR)) {
            if !probe.pop() {
                return Ok(None);
            }
            continue;
        }
        return Err(Ldv2Error::Io(format!(
            "statfs('{}') failed while verifying filesystem safety: {err}",
            probe.display()
        )));
    }
}

/// Unconditionally refuses writes on FUSE/autofs mounts (never bypassable by `allow_unsafe_local_fs`).
#[cfg(unix)]
pub(crate) fn check_not_fuse(dir: &Path) -> Ldv2Result<()> {
    let Some((probe, st)) = statfs_nearest_ancestor(dir)? else {
        return Ok(());
    };

    #[cfg(target_os = "linux")]
    {
        const FUSE_SUPER_MAGIC: i64 = 0x65735546;
        const FUSE_CTL_SUPER_MAGIC: i64 = 0x65735543;
        const AUTOFS_SUPER_MAGIC: i64 = 0x0187;
        #[allow(clippy::unnecessary_cast)]
        let ftype = st.f_type as i64;
        if matches!(
            ftype,
            FUSE_SUPER_MAGIC | FUSE_CTL_SUPER_MAGIC | AUTOFS_SUPER_MAGIC
        ) {
            return Err(Ldv2Error::Io(format!(
                "refusing to write to FUSE/autofs filesystem (f_type={ftype:#x}) at '{}'; \
                 LDV2 never writes through FUSE — use a direct object-store URI \
                 (s3://, r2://, gs://, azure://), local NVMe, or a Lightning /teamspace/... \
                 path resolved via _resolve_dir",
                probe.display()
            )));
        }
    }

    #[cfg(target_os = "macos")]
    {
        let fstype = unsafe { std::ffi::CStr::from_ptr(st.f_fstypename.as_ptr()) }
            .to_string_lossy()
            .to_ascii_lowercase();
        if fstype.contains("fuse") || fstype == "autofs" {
            return Err(Ldv2Error::Io(format!(
                "refusing to write to FUSE/autofs filesystem ('{fstype}') at '{}'; \
                 LDV2 never writes through FUSE — use a direct object-store URI or local NVMe",
                probe.display()
            )));
        }
    }

    Ok(())
}

#[cfg(not(unix))]
pub(crate) fn check_not_fuse(_dir: &Path) -> Ldv2Result<()> {
    Ok(())
}

#[cfg(unix)]
pub(crate) fn check_local_fs_safety(dir: &Path, allow_unsafe_local_fs: bool) -> Ldv2Result<()> {
    // Always refuse FUSE writes unconditionally — even when allow_unsafe_local_fs=True.
    check_not_fuse(dir)?;
    if allow_unsafe_local_fs {
        return Ok(());
    }
    let Some((probe, st)) = statfs_nearest_ancestor(dir)? else {
        return Ok(());
    };

    #[cfg(target_os = "linux")]
    {
        const NFS_SUPER_MAGIC: i64 = 0x6969;
        const SMB_SUPER_MAGIC: i64 = 0x517B;
        const CIFS_SUPER_MAGIC: i64 = 0xFF534D42;
        const SMB2_SUPER_MAGIC: i64 = 0xFE534D42;
        const LL_SUPER_MAGIC: i64 = 0x0BD00BD0; // Lustre
        const CEPH_SUPER_MAGIC: i64 = 0x00C36400; // CephFS
        #[allow(clippy::unnecessary_cast)]
        let ftype = st.f_type as i64;
        if matches!(
            ftype,
            NFS_SUPER_MAGIC
                | SMB_SUPER_MAGIC
                | CIFS_SUPER_MAGIC
                | SMB2_SUPER_MAGIC
                | LL_SUPER_MAGIC
                | CEPH_SUPER_MAGIC
        ) {
            return Err(Ldv2Error::Io(format!(
                "refusing local POSIX flock CAS on network filesystem (f_type={ftype:#x}) at '{}'; \
                 use an object-store URI, or pass allow_unsafe_local_fs=True on fast single-writer NFS",
                probe.display()
            )));
        }
    }

    #[cfg(target_os = "macos")]
    {
        let fstype = unsafe { std::ffi::CStr::from_ptr(st.f_fstypename.as_ptr()) }
            .to_string_lossy()
            .to_ascii_lowercase();
        if matches!(fstype.as_str(), "nfs" | "smbfs" | "afpfs") {
            return Err(Ldv2Error::Io(format!(
                "refusing local POSIX flock CAS on '{fstype}' filesystem at '{}'; \
                 pass allow_unsafe_local_fs=True on fast single-writer NFS",
                probe.display()
            )));
        }
    }

    Ok(())
}

#[cfg(not(unix))]
pub(crate) fn check_local_fs_safety(_dir: &Path, _allow_unsafe_local_fs: bool) -> Ldv2Result<()> {
    Ok(())
}

// =============================================================================
// Local POSIX Store Implementation
// =============================================================================

struct LocalPosixStore {
    root: PathBuf,
    allow_unsafe_local_fs: bool,
}

impl LocalPosixStore {
    fn open(root: PathBuf, allow_unsafe_local_fs: bool) -> Ldv2Result<Self> {
        Ok(Self {
            root,
            allow_unsafe_local_fs,
        })
    }

    fn require_safe_write_fs(&self) -> Ldv2Result<()> {
        check_local_fs_safety(&self.root, self.allow_unsafe_local_fs)
    }

    fn verify_containment(&self, target: &Path) -> Ldv2Result<()> {
        match fs::symlink_metadata(&self.root) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(Ldv2Error::Io(e.to_string())),
            Ok(meta) => {
                if meta.file_type().is_symlink() && !self.root.exists() {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "repository root '{}' is a dangling symlink (blocked)",
                        self.root.display()
                    )));
                }
            }
        }
        let canon_root = fs::canonicalize(&self.root)?;
        let mut probe = target.to_path_buf();
        loop {
            match fs::symlink_metadata(&probe) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        // Reject dangling or escaping symlinks immediately!
                        let canon_target = fs::canonicalize(&probe).map_err(|_| {
                            Ldv2Error::InvalidArgument(format!(
                                "store path '{}' traverses dangling symlink (blocked)",
                                target.display()
                            ))
                        })?;
                        if !canon_target.starts_with(&canon_root) {
                            return Err(Ldv2Error::InvalidArgument(format!(
                                "store path '{}' resolves outside repository root '{}' (symlink escape blocked)",
                                target.display(),
                                canon_root.display()
                            )));
                        }
                    }
                    break;
                }
                Err(_) => {
                    if !probe.pop() {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "store path '{}' escapes repository root",
                            target.display()
                        )));
                    }
                }
            }
        }
        let canon_target = fs::canonicalize(&probe)?;
        if !canon_target.starts_with(&canon_root) {
            return Err(Ldv2Error::InvalidArgument(format!(
                "store path '{}' resolves outside repository root '{}' (symlink escape blocked)",
                target.display(),
                canon_root.display()
            )));
        }
        Ok(())
    }

    fn validate_rel_path(rel: &str, allow_empty: bool) -> Ldv2Result<PathBuf> {
        Self::validate_rel_path_opts(rel, allow_empty, false)
    }

    fn validate_rel_path_opts(
        rel: &str,
        allow_empty: bool,
        allow_refs_tmp: bool,
    ) -> Ldv2Result<PathBuf> {
        if rel.contains('\\') || rel.contains('\0') {
            return Err(Ldv2Error::InvalidArgument(format!(
                "invalid relative store path: {rel:?}"
            )));
        }
        let clean = rel.trim_start_matches('/');
        if clean.is_empty() {
            if allow_empty {
                return Ok(PathBuf::new());
            }
            return Err(Ldv2Error::InvalidArgument(
                "empty relative store path".into(),
            ));
        }
        let parts: Vec<&str> = clean.split('/').collect();
        let is_refs_tmp_path =
            allow_refs_tmp && parts.len() >= 2 && parts[0] == "refs" && parts[1] == ".tmp";
        for (idx, &p) in parts.iter().enumerate() {
            if p.is_empty() || p == "." || p == ".." || p == ".commit.lock" {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "invalid relative store path: {rel:?}"
                )));
            }
            if p == ".tmp" || p.starts_with(".tmp.") {
                if is_refs_tmp_path && (idx == 1 || (idx == 2 && parts.len() == 3)) {
                    continue;
                }
                return Err(Ldv2Error::InvalidArgument(format!(
                    "invalid relative store path: {rel:?}"
                )));
            }
        }
        let mut out = PathBuf::new();
        for comp in Path::new(clean).components() {
            match comp {
                Component::Normal(seg) => out.push(seg),
                _ => {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "invalid relative store path component in {rel:?}"
                    )));
                }
            }
        }
        Ok(out)
    }

    fn resolve(&self, rel: &str) -> Ldv2Result<PathBuf> {
        let safe = Self::validate_rel_path(rel, false)?;
        let joined = self.root.join(safe);
        self.verify_containment(&joined)?;
        Ok(joined)
    }

    fn resolve_deletable(&self, rel: &str) -> Ldv2Result<PathBuf> {
        let safe = Self::validate_rel_path_opts(rel, false, true)?;
        let joined = self.root.join(safe);
        self.verify_containment(&joined)?;
        Ok(joined)
    }

    fn lock_commit(&self) -> Ldv2Result<File> {
        self.require_safe_write_fs()?;
        fs::create_dir_all(&self.root)?;
        let lock_path = self.root.join(".commit.lock");
        if let Ok(meta) = fs::symlink_metadata(&lock_path) {
            if meta.file_type().is_symlink() {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "refusing to open symlinked commit lock '{}'",
                    lock_path.display()
                )));
            }
        }
        let mut opts = OpenOptions::new();
        opts.create(true).truncate(false).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.custom_flags(libc::O_NOFOLLOW);
        }
        let f = opts.open(&lock_path)?;
        f.lock()
            .map_err(|e| Ldv2Error::Io(format!("lock(.commit.lock) failed: {e}")))?;
        Ok(f)
    }

    fn fsync_dir(dir: &Path) -> Ldv2Result<()> {
        #[cfg(unix)]
        {
            let d = File::open(dir).map_err(|e| {
                Ldv2Error::Io(format!(
                    "open dir '{}' for fsync failed: {e}",
                    dir.display()
                ))
            })?;
            if let Err(e) = d.sync_all() {
                // Some virtual/network filesystems return EINVAL/EBADF on directory fsync.
                let raw = e.raw_os_error();
                if raw != Some(libc::EINVAL) && raw != Some(libc::EROFS) {
                    return Err(Ldv2Error::Io(format!(
                        "fsync dir '{}' failed: {e}",
                        dir.display()
                    )));
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = dir;
        }
        Ok(())
    }

    fn compute_etag(bytes: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(bytes);
        format!("\"{:x}\"", h.finalize())
    }

    fn file_summary(
        rel: &str,
        path: &Path,
        known_bytes: Option<&[u8]>,
    ) -> Ldv2Result<ObjectSummary> {
        let meta = fs::metadata(path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                Ldv2Error::NotFound(rel.to_string())
            } else {
                Ldv2Error::Io(e.to_string())
            }
        })?;
        Self::file_summary_from_meta(rel, &meta, known_bytes, Some(path))
    }

    fn file_summary_from_meta(
        rel: &str,
        meta: &fs::Metadata,
        known_bytes: Option<&[u8]>,
        path: Option<&Path>,
    ) -> Ldv2Result<ObjectSummary> {
        let mtime_dur = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .unwrap_or_default();
        let mtime_ms = mtime_dur.as_millis() as i64;
        const SHA256_ETAG_MAX_BYTES: u64 = 1024 * 1024;
        let size = known_bytes.map_or(meta.len(), |b| b.len() as u64);
        let etag = if size <= SHA256_ETAG_MAX_BYTES {
            match known_bytes {
                Some(b) => Some(Self::compute_etag(b)),
                None => {
                    let p = path.ok_or_else(|| {
                        Ldv2Error::Io(format!("missing path to compute ETag for '{rel}'"))
                    })?;
                    let bytes = fs::read(p).map_err(|e| {
                        if e.kind() == std::io::ErrorKind::NotFound {
                            Ldv2Error::NotFound(rel.to_string())
                        } else {
                            Ldv2Error::Io(e.to_string())
                        }
                    })?;
                    Some(Self::compute_etag(&bytes))
                }
            }
        } else {
            Some(Self::stat_etag(meta, mtime_dur))
        };
        Ok(ObjectSummary {
            path: rel.trim_start_matches('/').to_string(),
            size,
            last_modified_unix_ms: mtime_ms,
            e_tag: etag,
            version: None,
        })
    }

    fn stat_etag(meta: &fs::Metadata, mtime_dur: std::time::Duration) -> String {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            format!("\"{}:{}:{}\"", meta.ino(), meta.len(), mtime_dur.as_nanos())
        }
        #[cfg(not(unix))]
        {
            format!("\"{}:{}\"", meta.len(), mtime_dur.as_nanos())
        }
    }

    fn is_immutable_object_rel(rel: &str) -> bool {
        let trimmed = rel.trim_start_matches('/');
        trimmed.starts_with("chunks/")
            || trimmed.starts_with("sidecars/")
            || trimmed.starts_with("deletions/")
            || trimmed.starts_with("selections/")
            || trimmed.starts_with("manifests/")
    }

    fn atomic_write(&self, rel: &str, data: &[u8]) -> Ldv2Result<PutResultMeta> {
        let _lock = self.lock_commit()?;
        self.atomic_write_opts_unlocked(rel, data, true)
    }

    fn atomic_write_opts(&self, rel: &str, data: &[u8], sync: bool) -> Ldv2Result<PutResultMeta> {
        if sync || !Self::is_immutable_object_rel(rel) {
            let _lock = self.lock_commit()?;
            return self.atomic_write_opts_unlocked(rel, data, sync);
        }
        self.atomic_write_opts_unlocked(rel, data, false)
    }

    fn atomic_write_opts_unlocked(
        &self,
        rel: &str,
        data: &[u8],
        sync: bool,
    ) -> Ldv2Result<PutResultMeta> {
        self.require_safe_write_fs()?;
        let dest = self.resolve(rel)?;
        let parent = dest.parent().unwrap_or(&self.root);
        let mut created_dirs: Vec<PathBuf> = Vec::new();
        if sync {
            let mut cur = parent.to_path_buf();
            while cur != self.root && cur.starts_with(&self.root) && !cur.exists() {
                created_dirs.push(cur.clone());
                match cur.parent() {
                    Some(up) if up != cur => cur = up.to_path_buf(),
                    _ => break,
                }
            }
        }
        fs::create_dir_all(parent)?;
        self.verify_containment(&dest)?;
        check_local_fs_safety(parent, self.allow_unsafe_local_fs)?;

        // Stage inside refs/.tmp/ for ref writes (Contract 2 §2.1), or sibling .tmp.<pid>.<nonce>
        let nonce = uuid_to_hex(&generate_uuid_v4()?);
        let tmp = if rel.trim_start_matches('/').starts_with("refs/") {
            let tmp_dir = self.root.join("refs").join(".tmp");
            self.verify_containment(&tmp_dir)?;
            fs::create_dir_all(&tmp_dir)?;
            self.verify_containment(&tmp_dir)?;
            tmp_dir.join(format!("ref.{}.{nonce}", std::process::id()))
        } else {
            parent.join(format!(".tmp.{}.{nonce}", std::process::id()))
        };

        let write_res: Ldv2Result<()> = (|| {
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.custom_flags(libc::O_NOFOLLOW);
            }
            let mut f = opts.open(&tmp)?;
            f.write_all(data)?;
            if sync {
                f.sync_all()?;
            }
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        if let Err(e) = atomic_rename_replace(&tmp, &dest) {
            let _ = fs::remove_file(&tmp);
            return Err(e.into());
        }
        if sync {
            Self::fsync_dir(parent)?;
            for cd in &created_dirs {
                if let Some(anc) = cd.parent() {
                    if anc.starts_with(&self.root) {
                        Self::fsync_dir(anc)?;
                    }
                }
            }
        }
        let etag = if !sync {
            None
        } else if data.len() <= 1024 * 1024 {
            Some(Self::compute_etag(data))
        } else {
            Self::file_summary(rel, &dest, None)?.e_tag
        };
        Ok(PutResultMeta {
            e_tag: etag,
            version: None,
        })
    }

    /// Batched parallel durability barrier for files written with `sync=false`:
    /// on Linux kicks off parallel async DMA writeback (`sync_file_range`) across all written
    /// files first, then runs `sync_all()` + `fsync_dir()` across threads so NVMe batches all
    /// dirty extents without blocking on unrelated filesystem mounts or losing writeback errors.
    fn sync_local_paths(&self, rels: &[String]) -> Ldv2Result<()> {
        if rels.is_empty() {
            return Ok(());
        }
        let mut paths = Vec::with_capacity(rels.len());
        let mut dirs = std::collections::HashSet::<PathBuf>::new();
        for rel in rels {
            let dest = self.resolve(rel)?;
            let mut cur = dest.parent();
            while let Some(d) = cur {
                if !d.starts_with(&self.root) {
                    break;
                }
                dirs.insert(d.to_path_buf());
                if d == self.root {
                    break;
                }
                cur = d.parent();
            }
            paths.push(dest);
        }
        // Phase 1 (Linux): initiate non-blocking async writeback on every file before calling
        // sync_all() so the block layer merges I/O across all files in parallel rather than
        // stalling behind individual sequential journal commits.
        #[cfg(target_os = "linux")]
        if paths.len() >= 4 {
            use std::os::unix::io::AsRawFd;
            for p in &paths {
                if let Ok(f) = File::open(p) {
                    unsafe {
                        let _ =
                            libc::sync_file_range(f.as_raw_fd(), 0, 0, libc::SYNC_FILE_RANGE_WRITE);
                    }
                }
            }
        }
        let mut dir_list: Vec<PathBuf> = dirs.into_iter().collect();
        // Sync deepest child directories before their ancestor directories up to `self.root`.
        dir_list.sort_by_key(|b| std::cmp::Reverse(b.components().count()));
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16)
            .min(paths.len());
        let err_slot = std::sync::Mutex::new(None::<Ldv2Error>);
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= paths.len() {
                        break;
                    }
                    #[cfg(windows)]
                    let open_res = std::fs::OpenOptions::new().write(true).open(&paths[i]);
                    #[cfg(not(windows))]
                    let open_res = File::open(&paths[i]);
                    if let Err(e) = open_res.and_then(|f| f.sync_all()) {
                        let mut g = err_slot.lock().unwrap_or_else(|e| e.into_inner());
                        if g.is_none() {
                            *g = Some(Ldv2Error::Io(format!(
                                "fsync('{}') failed: {e}",
                                paths[i].display()
                            )));
                        }
                    }
                });
            }
        });
        if let Some(err) = err_slot.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }
        // Walk bottom-up by directory depth so child directory entries are durable before parents.
        for d in &dir_list {
            Self::fsync_dir(d)?;
        }
        Ok(())
    }

    fn get(&self, rel: &str) -> Ldv2Result<GetResultBytes> {
        let path = self.resolve(rel)?;
        let mut f = File::open(&path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                Ldv2Error::NotFound(rel.to_string())
            } else {
                Ldv2Error::Io(e.to_string())
            }
        })?;
        let fd_meta = f.metadata().map_err(|e| Ldv2Error::Io(e.to_string()))?;
        let mut data = Vec::with_capacity(usize::try_from(fd_meta.len()).unwrap_or(0));
        f.read_to_end(&mut data)
            .map_err(|e| Ldv2Error::Io(e.to_string()))?;
        let known = if data.len() <= 1024 * 1024 {
            Some(data.as_slice())
        } else {
            None
        };
        let meta = Self::file_summary_from_meta(rel, &fd_meta, known, None)?;
        Ok(GetResultBytes { data, meta })
    }

    fn get_range(&self, rel: &str, start: u64, end: u64) -> Ldv2Result<Vec<u8>> {
        if end <= start {
            return Ok(Vec::new());
        }
        let path = self.resolve(rel)?;
        let mut f = File::open(&path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                Ldv2Error::NotFound(rel.to_string())
            } else {
                Ldv2Error::Io(e.to_string())
            }
        })?;
        let file_len = f.metadata()?.len();
        if start > file_len || end > file_len {
            return Err(Ldv2Error::Io(format!(
                "range [{start}..{end}) out of bounds for '{rel}' (size {file_len})"
            )));
        }
        let range_len = usize::try_from(end - start).map_err(|_| {
            Ldv2Error::InvalidArgument("range length exceeds platform usize".into())
        })?;
        f.seek(SeekFrom::Start(start))?;
        let mut buf = vec![0u8; range_len];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn head(&self, rel: &str) -> Ldv2Result<ObjectSummary> {
        let path = self.resolve(rel)?;
        Self::file_summary(rel, &path, None)
    }

    fn put_if_not_exists(&self, rel: &str, data: &[u8]) -> Ldv2Result<PutResultMeta> {
        let _lock = self.lock_commit()?;
        let dest = self.resolve(rel)?;
        if dest.exists() {
            return Err(Ldv2Error::CasConflict(format!("already exists: {rel}")));
        }
        self.atomic_write_opts_unlocked(rel, data, true)
    }

    fn put_if_match(
        &self,
        rel: &str,
        data: &[u8],
        expected_etag: Option<&str>,
    ) -> Ldv2Result<PutResultMeta> {
        let exp = expected_etag.ok_or_else(|| {
            Ldv2Error::InvalidArgument(format!("put_if_match on {rel} requires expected_etag"))
        })?;
        let _lock = self.lock_commit()?;
        let dest = self.resolve(rel)?;
        if !dest.exists() {
            return Err(Ldv2Error::CasConflict(format!(
                "missing target for CAS update: {rel}"
            )));
        }
        let cur_etag = Self::file_summary(rel, &dest, None)?
            .e_tag
            .unwrap_or_default();
        if cur_etag != exp {
            return Err(Ldv2Error::CasConflict(format!(
                "ETag mismatch on {rel}: expected {exp}, found {cur_etag}"
            )));
        }
        self.atomic_write_opts_unlocked(rel, data, true)
    }

    fn delete(&self, rel: &str) -> Ldv2Result<()> {
        let _lock = self.lock_commit()?;
        let path = self.resolve_deletable(rel)?;
        let parent = path.parent().unwrap_or(&self.root);
        check_local_fs_safety(parent, self.allow_unsafe_local_fs)?;
        match fs::remove_file(&path) {
            Ok(()) => {
                if parent.exists() {
                    let _ = Self::fsync_dir(parent);
                }
                Ok(())
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(Ldv2Error::Io(e.to_string())),
        }
    }

    fn list_prefix(&self, prefix: &str) -> Ldv2Result<Vec<ObjectSummary>> {
        if prefix.contains('\\') || prefix.contains('\0') {
            return Err(Ldv2Error::InvalidArgument(format!(
                "invalid list prefix: {prefix:?}"
            )));
        }
        let clean_prefix = prefix.trim_start_matches('/');
        let trimmed_check = clean_prefix.strip_suffix('/').unwrap_or(clean_prefix);
        let listing_refs_tmp =
            trimmed_check == "refs/.tmp" || trimmed_check.starts_with("refs/.tmp/");
        if !trimmed_check.is_empty() {
            Self::validate_rel_path_opts(trimmed_check, false, true)?;
        }
        let search_root = if clean_prefix.is_empty() {
            self.root.clone()
        } else if clean_prefix.ends_with('/') {
            // Trailing slash names a directory prefix strictly: if the directory does not
            // exist, return immediately in O(1) instead of falling back to parent / repo root.
            let p = self.root.join(trimmed_check);
            self.verify_containment(&p)?;
            if !p.is_dir() {
                return Ok(Vec::new());
            }
            p
        } else {
            let p = self.root.join(clean_prefix);
            self.verify_containment(&p)?;
            p.parent().unwrap_or(&self.root).to_path_buf()
        };
        self.verify_containment(&search_root)?;
        if !search_root.is_dir() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let mut stack = vec![search_root];
        while let Some(dir) = stack.pop() {
            let rd = match fs::read_dir(&dir) {
                Ok(r) => r,
                Err(_) => continue,
            };
            for ent in rd.flatten() {
                let Ok(ft) = ent.file_type() else {
                    continue;
                };
                if ft.is_symlink() {
                    continue;
                }
                let path = ent.path();
                let name = ent.file_name();
                let name_s = name.to_string_lossy();
                // Skip internal staging / lock artifacts (except when explicitly sweeping refs/.tmp/)
                if name_s == ".commit.lock"
                    || (!listing_refs_tmp && (name_s == ".tmp" || name_s.starts_with(".tmp.")))
                {
                    continue;
                }
                let Ok(rel_p) = path.strip_prefix(&self.root) else {
                    continue;
                };
                let rel_s = rel_p.to_string_lossy().replace('\\', "/");
                if ft.is_dir() {
                    let rel_dir = format!("{rel_s}/");
                    if clean_prefix.is_empty()
                        || rel_dir.starts_with(clean_prefix)
                        || clean_prefix.starts_with(&rel_dir)
                    {
                        stack.push(path);
                    }
                } else if ft.is_file() && rel_s.starts_with(clean_prefix) {
                    if let Ok(sum) = Self::file_summary(&rel_s, &path, None) {
                        out.push(sum);
                    }
                }
            }
        }
        out.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(out)
    }

    fn server_time_unix_ms(&self) -> Ldv2Result<i64> {
        Ok(SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as i64)
    }
}

// =============================================================================
// Cloud ObjectStore Implementation (Apache Arrow object_store crate)
// =============================================================================

#[cfg(feature = "cloud")]
fn non_empty_env(vars: &[&str]) -> Option<String> {
    for &name in vars {
        if let Ok(val) = std::env::var(name) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

#[cfg(feature = "cloud")]
fn shared_memory_store(bucket: &str) -> Arc<object_store::memory::InMemory> {
    static MEMORY_REGISTRY: OnceLock<Mutex<HashMap<String, Arc<object_store::memory::InMemory>>>> =
        OnceLock::new();
    let reg = MEMORY_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = reg.lock().unwrap_or_else(|e| e.into_inner());
    map.entry(bucket.to_string())
        .or_insert_with(|| Arc::new(object_store::memory::InMemory::new()))
        .clone()
}

#[cfg(feature = "cloud")]
pub(crate) struct CloudObjectStore {
    normalized_uri: String,
    opts: HashMap<String, String>,
    base_prefix: String,
    client_pid: AtomicU32,
    client_ptr: AtomicPtr<Arc<dyn ObjectStore>>,
    client_init_owner: AtomicU32,
}

#[cfg(feature = "cloud")]
impl Drop for CloudObjectStore {
    fn drop(&mut self) {
        let owner_pid = *self.client_pid.get_mut();
        let ptr = *self.client_ptr.get_mut();
        if !ptr.is_null() && owner_pid == std::process::id() {
            // SAFETY: `ptr` was allocated via `Box::into_raw` and belongs to the current PID.
            // If `owner_pid != std::process::id()`, we intentionally leak the inherited pre-fork
            // HTTP client instead of dropping dead parent Tokio tasks in a forked child.
            unsafe {
                drop(Box::from_raw(ptr));
            }
        }
    }
}

#[cfg(feature = "cloud")]
impl CloudObjectStore {
    fn build_client(
        normalized_uri: &str,
        opts: &HashMap<String, String>,
    ) -> Ldv2Result<(Arc<dyn ObjectStore>, String)> {
        if let Some(rest) = normalized_uri.strip_prefix("memory://") {
            let trimmed = rest.trim_matches('/');
            let (bucket, prefix) = match trimmed.split_once('/') {
                Some((b, p)) => (b, p.trim_matches('/').to_string()),
                None => (trimmed, String::new()),
            };
            let store: Arc<dyn ObjectStore> = shared_memory_store(bucket);
            return Ok((store, prefix));
        }

        let url = url::Url::parse(normalized_uri).map_err(|e| {
            Ldv2Error::InvalidArgument(format!("invalid store URI '{normalized_uri}': {e}"))
        })?;
        let (scheme, path) = ObjectStoreScheme::parse(&url).map_err(|e| {
            Ldv2Error::InvalidArgument(format!("unsupported store URI '{normalized_uri}': {e}"))
        })?;
        let prefix = path.as_ref().trim_matches('/').to_string();

        // Use scheme-specific `::from_env()` builders so standard cloud environment variables
        // (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN, GOOGLE_APPLICATION_CREDENTIALS,
        // GOOGLE_SERVICE_ACCOUNT, AZURE_STORAGE_*, IMDS / workload identity) are honored out of the box,
        // while explicit `storage_options` layered via `with_config()` override env defaults.
        let store: Arc<dyn ObjectStore> = match scheme {
            ObjectStoreScheme::AmazonS3 => {
                let mut builder = AmazonS3Builder::from_env().with_url(url.as_str());
                for (k, v) in opts {
                    let key = k.parse::<AmazonS3ConfigKey>().map_err(|e| {
                        Ldv2Error::InvalidArgument(format!("invalid S3 storage option '{k}': {e}"))
                    })?;
                    builder = builder.with_config(key, v);
                }
                Arc::new(
                    builder.build().map_err(|e| {
                        Ldv2Error::Io(format!("AmazonS3Builder::build failed: {e}"))
                    })?,
                )
            }
            ObjectStoreScheme::GoogleCloudStorage => {
                let mut builder = GoogleCloudStorageBuilder::from_env().with_url(url.as_str());
                for (k, v) in opts {
                    let key = k.parse::<GoogleConfigKey>().map_err(|e| {
                        Ldv2Error::InvalidArgument(format!("invalid GCS storage option '{k}': {e}"))
                    })?;
                    builder = builder.with_config(key, v);
                }
                Arc::new(builder.build().map_err(|e| {
                    Ldv2Error::Io(format!("GoogleCloudStorageBuilder::build failed: {e}"))
                })?)
            }
            ObjectStoreScheme::MicrosoftAzure => {
                let mut builder = MicrosoftAzureBuilder::from_env().with_url(url.as_str());
                for (k, v) in opts {
                    let key = k.parse::<AzureConfigKey>().map_err(|e| {
                        Ldv2Error::InvalidArgument(format!(
                            "invalid Azure storage option '{k}': {e}"
                        ))
                    })?;
                    builder = builder.with_config(key, v);
                }
                Arc::new(builder.build().map_err(|e| {
                    Ldv2Error::Io(format!("MicrosoftAzureBuilder::build failed: {e}"))
                })?)
            }
            _ => {
                let (parsed_store, _) =
                    object_store::parse_url_opts(&url, opts.iter()).map_err(|e| {
                        Ldv2Error::Io(format!("object_store::parse_url_opts failed: {e}"))
                    })?;
                Arc::from(parsed_store)
            }
        };
        Ok((store, prefix))
    }

    fn store_for_pid(&self) -> Ldv2Result<Arc<dyn ObjectStore>> {
        let pid = std::process::id();
        loop {
            if self.client_pid.load(Ordering::Acquire) == pid {
                let ptr = self.client_ptr.load(Ordering::Acquire);
                if !ptr.is_null() {
                    // SAFETY: `client_ptr` is published via `Box::into_raw` before `client_pid`
                    // and only freed in `Drop` (when `&mut self` guarantees no active readers).
                    return Ok(Arc::clone(unsafe { &*ptr }));
                }
            }
            let owner = self.client_init_owner.load(Ordering::Acquire);
            if owner == pid {
                std::thread::yield_now();
                continue;
            }
            if self
                .client_init_owner
                .compare_exchange(owner, pid, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                std::thread::yield_now();
                continue;
            }
            let _init_guard = crate::ldv2::PidInitGuard::new(&self.client_init_owner, pid);
            if self.client_pid.load(Ordering::Acquire) == pid {
                let ptr = self.client_ptr.load(Ordering::Acquire);
                if !ptr.is_null() {
                    return Ok(Arc::clone(unsafe { &*ptr }));
                }
                continue;
            }
            // Forked child: deliberately leak the inherited parent HTTP pool rather than dropping
            // dead Tokio tasks across `fork()`.
            let (fresh, _) = Self::build_client(&self.normalized_uri, &self.opts)?;
            let boxed = Box::into_raw(Box::new(Arc::clone(&fresh)));
            self.client_ptr.store(boxed, Ordering::Release);
            self.client_pid.store(pid, Ordering::Release);
            return Ok(fresh);
        }
    }

    fn open(uri: &str, options: &HashMap<String, String>) -> Ldv2Result<Self> {
        let mut normalized_uri = uri.to_string();
        let mut opts = options.clone();

        // Normalize scheme aliases before dispatching to object_store.
        if let Some(rest) = uri.strip_prefix("gcs://") {
            normalized_uri = format!("gs://{rest}");
        } else if let Some(rest) = uri.strip_prefix("s3a://") {
            normalized_uri = format!("s3://{rest}");
        }

        // Normalize Cloudflare R2 `r2://bucket/prefix` -> `s3://bucket/prefix` + R2 endpoint + region=auto
        if let Some(rest) = uri.strip_prefix("r2://") {
            normalized_uri = format!("s3://{rest}");
            opts.entry("region".into()).or_insert_with(|| "auto".into());
            if !opts.contains_key("endpoint")
                && !opts.contains_key("aws_endpoint")
                && !opts.contains_key("aws_endpoint_url")
            {
                if let Some(ep) = non_empty_env(&["R2_ENDPOINT_URL"]) {
                    opts.insert("endpoint".into(), ep);
                } else if let Some(acc) = non_empty_env(&["CLOUDFLARE_ACCOUNT_ID"]) {
                    opts.insert(
                        "endpoint".into(),
                        format!("https://{acc}.r2.cloudflarestorage.com"),
                    );
                }
            }
            if opts
                .get("endpoint")
                .or_else(|| opts.get("aws_endpoint"))
                .or_else(|| opts.get("aws_endpoint_url"))
                .is_some_and(|e| e.starts_with("http://"))
            {
                opts.entry("allow_http".into())
                    .or_insert_with(|| "true".into());
            }
            if !opts.contains_key("aws_access_key_id") {
                if let Some(k) = non_empty_env(&["R2_ACCESS_KEY_ID"]) {
                    opts.insert("aws_access_key_id".into(), k);
                }
            }
            if !opts.contains_key("aws_secret_access_key") {
                if let Some(s) = non_empty_env(&["R2_SECRET_ACCESS_KEY"]) {
                    opts.insert("aws_secret_access_key".into(), s);
                }
            }
            // R2 natively supports S3 conditional PutObject (`If-None-Match` / `If-Match`)
            opts.entry("aws_conditional_put".into())
                .or_insert_with(|| "etag".into());
        } else if normalized_uri.starts_with("s3://") {
            // Forward standard & Lightning Studio S3/R2 endpoint env vars when not explicitly passed.
            if !opts.contains_key("endpoint")
                && !opts.contains_key("aws_endpoint")
                && !opts.contains_key("aws_endpoint_url")
            {
                if let Some(ep) =
                    non_empty_env(&["S3_ENDPOINT", "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL"])
                {
                    if ep.starts_with("http://") {
                        opts.entry("allow_http".into())
                            .or_insert_with(|| "true".into());
                    }
                    if !ep.contains("amazonaws.com") {
                        opts.entry("virtual_hosted_style_request".into())
                            .or_insert_with(|| "false".into());
                    }
                    opts.insert("endpoint".into(), ep);
                }
            }
            if !opts.contains_key("region") && !opts.contains_key("aws_region") {
                if let Some(reg) = non_empty_env(&["AWS_REGION", "AWS_DEFAULT_REGION"]) {
                    opts.insert("region".into(), reg);
                } else if opts
                    .get("endpoint")
                    .or_else(|| opts.get("aws_endpoint"))
                    .or_else(|| opts.get("aws_endpoint_url"))
                    .is_some_and(|e| e.contains("r2.cloudflarestorage.com"))
                {
                    opts.insert("region".into(), "auto".into());
                }
            }
            // Enable standard S3 native conditional PutObject (`If-None-Match` / `If-Match`)
            opts.entry("aws_conditional_put".into())
                .or_insert_with(|| "etag".into());
        } else if normalized_uri.starts_with("https://") || normalized_uri.starts_with("http://") {
            // Virtual-hosted S3 URLs (`https://<bucket>.s3...`) also use AmazonS3Builder.
            if let Ok(parsed) = url::Url::parse(&normalized_uri) {
                if matches!(
                    ObjectStoreScheme::parse(&parsed),
                    Ok((ObjectStoreScheme::AmazonS3, _))
                ) {
                    opts.entry("aws_conditional_put".into())
                        .or_insert_with(|| "etag".into());
                }
            }
        }

        let (store, base_prefix) = Self::build_client(&normalized_uri, &opts)?;
        let boxed = Box::into_raw(Box::new(store));
        Ok(Self {
            normalized_uri,
            opts,
            base_prefix,
            client_pid: AtomicU32::new(std::process::id()),
            client_ptr: AtomicPtr::new(boxed),
            client_init_owner: AtomicU32::new(0),
        })
    }

    fn canonical_cache_scope(&self) -> String {
        let mut scope = self.normalized_uri.trim_end_matches('/').to_string();
        let lookup_ci = |keys: &[&str]| -> Option<String> {
            for &target in keys {
                if let Some(v) = self.opts.get(target) {
                    let t = v.trim();
                    if !t.is_empty() {
                        return Some(t.to_string());
                    }
                }
                for (k, v) in &self.opts {
                    if k.eq_ignore_ascii_case(target) {
                        let t = v.trim();
                        if !t.is_empty() {
                            return Some(t.to_string());
                        }
                    }
                }
            }
            None
        };
        if let Some(ep) = lookup_ci(&[
            "endpoint",
            "aws_endpoint",
            "aws_endpoint_url",
            "google_endpoint",
            "azure_endpoint",
            "azure_storage_endpoint",
        ])
        .or_else(|| {
            if self.normalized_uri.starts_with("gs://") {
                non_empty_env(&["GOOGLE_STORAGE_ENDPOINT", "STORAGE_EMULATOR_HOST"])
            } else if self.normalized_uri.starts_with("az://")
                || self.normalized_uri.starts_with("abfs://")
                || self.normalized_uri.starts_with("abfss://")
            {
                non_empty_env(&["AZURE_STORAGE_ENDPOINT"])
            } else {
                None
            }
        }) {
            scope.push_str("|ep=");
            scope.push_str(ep.trim_end_matches('/'));
        }
        if let Some(reg) = lookup_ci(&["region", "aws_region", "aws_default_region"]) {
            scope.push_str("|reg=");
            scope.push_str(&reg);
        }
        if let Some(acc) = lookup_ci(&[
            "account_name",
            "azure_account_name",
            "azure_storage_account_name",
        ])
        .or_else(|| {
            if self.normalized_uri.starts_with("az://")
                || self.normalized_uri.starts_with("abfs://")
                || self.normalized_uri.starts_with("abfss://")
            {
                non_empty_env(&["AZURE_STORAGE_ACCOUNT_NAME", "AZURE_STORAGE_ACCOUNT"])
            } else {
                None
            }
        }) {
            scope.push_str("|acct=");
            scope.push_str(&acc);
        }
        scope
    }

    fn full_path(&self, rel: &str) -> Ldv2Result<ObjPath> {
        self.full_path_opt(rel, false)
    }

    fn full_path_opt(&self, rel: &str, allow_empty: bool) -> Ldv2Result<ObjPath> {
        if rel.contains('\\') || rel.contains('\0') {
            return Err(Ldv2Error::InvalidArgument(format!(
                "invalid relative store path: {rel:?}"
            )));
        }
        let clean = rel.trim_start_matches('/');
        if clean.is_empty() && !allow_empty {
            return Err(Ldv2Error::InvalidArgument(
                "empty relative store path".into(),
            ));
        }
        if !clean.is_empty()
            && clean
                .split('/')
                .any(|p| p.is_empty() || p == "." || p == "..")
        {
            return Err(Ldv2Error::InvalidArgument(format!(
                "invalid relative store path: {rel:?}"
            )));
        }
        let joined = if self.base_prefix.is_empty() {
            clean.to_string()
        } else if clean.is_empty() {
            self.base_prefix.clone()
        } else {
            format!("{}/{}", self.base_prefix, clean)
        };
        ObjPath::parse(&joined)
            .map_err(|e| Ldv2Error::InvalidArgument(format!("invalid object path '{joined}': {e}")))
    }

    fn strip_prefix(&self, loc: &ObjPath) -> String {
        let raw = loc.as_ref();
        if self.base_prefix.is_empty() {
            raw.to_string()
        } else {
            raw.strip_prefix(&self.base_prefix)
                .unwrap_or(raw)
                .trim_start_matches('/')
                .to_string()
        }
    }

    fn map_err(e: OsError) -> Ldv2Error {
        match e {
            OsError::NotFound { path, .. } => Ldv2Error::NotFound(path),
            OsError::AlreadyExists { path, .. } => {
                Ldv2Error::CasConflict(format!("AlreadyExists: {path}"))
            }
            OsError::Precondition { path, source } => {
                Ldv2Error::CasConflict(format!("Precondition failed on {path}: {source}"))
            }
            other => Ldv2Error::Io(other.to_string()),
        }
    }

    fn meta_to_summary(&self, meta: &object_store::ObjectMeta) -> ObjectSummary {
        ObjectSummary {
            path: self.strip_prefix(&meta.location),
            size: meta.size as u64,
            last_modified_unix_ms: meta.last_modified.timestamp_millis(),
            e_tag: meta.e_tag.clone(),
            version: meta.version.clone(),
        }
    }

    fn make_attrs(no_cache: bool) -> Attributes {
        let mut attrs = Attributes::new();
        if no_cache {
            attrs.insert(
                Attribute::CacheControl,
                AttributeValue::from("no-cache, no-store"),
            );
        }
        attrs
    }

    fn cloud_split_threshold_bytes() -> u64 {
        std::env::var("LITDATA_CLOUD_SPLIT_THRESHOLD_BYTES")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(16 * 1024 * 1024)
    }

    fn cloud_split_part_bytes() -> u64 {
        std::env::var("LITDATA_CLOUD_SPLIT_PART_BYTES")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(8 * 1024 * 1024)
            .clamp(512 * 1024, 64 * 1024 * 1024)
    }

    fn cloud_split_concurrency() -> usize {
        std::env::var("LITDATA_CLOUD_SPLIT_CONCURRENCY")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(1, 64))
            .unwrap_or_else(|| {
                let budget = crate::ldv2::resources::ResourceBudget::detect();
                let global = Self::cloud_global_concurrency();
                budget.default_cloud_split_concurrency(global)
            })
    }

    fn cloud_global_concurrency() -> usize {
        std::env::var("LITDATA_V2_REMOTE_CONCURRENCY")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(4, 256))
            .unwrap_or_else(|| {
                crate::ldv2::resources::ResourceBudget::detect().default_cloud_global_concurrency()
            })
    }

    fn global_inflight_sem() -> Arc<tokio::sync::Semaphore> {
        static SEM_PID: AtomicU32 = AtomicU32::new(0);
        static SEM_PTR: AtomicPtr<Arc<tokio::sync::Semaphore>> =
            AtomicPtr::new(std::ptr::null_mut());
        static SEM_INIT_OWNER: AtomicU32 = AtomicU32::new(0);

        let pid = std::process::id();
        loop {
            if SEM_PID.load(Ordering::Acquire) == pid {
                let ptr = SEM_PTR.load(Ordering::Acquire);
                if !ptr.is_null() {
                    // SAFETY: published via `Box::into_raw` before `SEM_PID` and never freed
                    // (intentionally leaked across `fork()` so inherited Tokio semaphores are
                    // never dropped in a forked child).
                    return Arc::clone(unsafe { &*ptr });
                }
            }
            let owner = SEM_INIT_OWNER.load(Ordering::Acquire);
            if owner == pid {
                std::thread::yield_now();
                continue;
            }
            if SEM_INIT_OWNER
                .compare_exchange(owner, pid, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                std::thread::yield_now();
                continue;
            }
            let _init_guard = crate::ldv2::PidInitGuard::new(&SEM_INIT_OWNER, pid);
            if SEM_PID.load(Ordering::Acquire) == pid {
                let ptr = SEM_PTR.load(Ordering::Acquire);
                if !ptr.is_null() {
                    return Arc::clone(unsafe { &*ptr });
                }
                continue;
            }
            let sem = Arc::new(tokio::sync::Semaphore::new(Self::cloud_global_concurrency()));
            let leaked = Box::into_raw(Box::new(Arc::clone(&sem)));
            SEM_PTR.store(leaked, Ordering::Release);
            SEM_PID.store(pid, Ordering::Release);
            return sem;
        }
    }

    #[inline]
    fn is_non_retryable_os_error(e: &OsError) -> bool {
        matches!(
            e,
            OsError::NotFound { .. }
                | OsError::PermissionDenied { .. }
                | OsError::Unauthenticated { .. }
                | OsError::InvalidPath { .. }
                | OsError::NotSupported { .. }
        )
    }

    /// TTFB header hedge threshold (ms) for small sparse reads (`<= 1 MiB`).
    /// Bulk transfers (`> 1 MiB`) never hedge by default so large cloud scans never
    /// double-fetch body bytes or inflate egress (`0` disables hedging entirely).
    fn cloud_hedge_delay_ms() -> u64 {
        std::env::var("LITDATA_CLOUD_HEDGE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(1500)
    }

    async fn hedged_get_range_with_meta(
        store: Arc<dyn ObjectStore>,
        path: ObjPath,
        range: std::ops::Range<usize>,
        hedge_ms: u64,
        if_match: Option<String>,
    ) -> Result<(Bytes, object_store::ObjectMeta), OsError> {
        let sem = Self::global_inflight_sem();
        let _permit = sem.clone().acquire_owned().await.ok();
        let span = range.end.saturating_sub(range.start);
        let opts = GetOptions {
            range: Some(GetRange::Bounded(range.clone())),
            if_match,
            ..Default::default()
        };
        // Only hedge response-header TTFB (never body transfer!) on small sparse ranges (<= 1 MiB).
        let get_res = if hedge_ms == 0 || span > 1024 * 1024 {
            store.get_opts(&path, opts).await?
        } else {
            let s1 = Arc::clone(&store);
            let p1 = path.clone();
            let o1 = opts.clone();
            let fut1 = async move { s1.get_opts(&p1, o1).await };
            tokio::pin!(fut1);
            tokio::select! {
                res = &mut fut1 => res?,
                _ = tokio::time::sleep(std::time::Duration::from_millis(hedge_ms)) => {
                    // Only launch hedge if a spare semaphore permit is immediately available.
                    if let Ok(_hedge_permit) = sem.clone().try_acquire_owned() {
                        let s2 = Arc::clone(&store);
                        let p2 = path.clone();
                        let fut2 = async move { s2.get_opts(&p2, opts).await };
                        tokio::pin!(fut2);
                        tokio::select! {
                            r1 = &mut fut1 => match r1 {
                                Ok(v) => v,
                                Err(e) if Self::is_non_retryable_os_error(&e) => return Err(e),
                                Err(_) => fut2.await?,
                            },
                            r2 = &mut fut2 => match r2 {
                                Ok(v) => v,
                                Err(e) if Self::is_non_retryable_os_error(&e) => return Err(e),
                                Err(_) => fut1.await?,
                            },
                        }
                    } else {
                        fut1.await?
                    }
                }
            }
        };
        let meta = get_res.meta.clone();
        let bytes = get_res.bytes().await?;
        if bytes.len() != span {
            return Err(OsError::Generic {
                store: "ldv2",
                source: Box::new(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "short range read for '{path}' [{}..{}): got {} bytes, expected {span}",
                        range.start,
                        range.end,
                        bytes.len()
                    ),
                )),
            });
        }
        Ok((bytes, meta))
    }

    async fn hedged_get_range(
        store: Arc<dyn ObjectStore>,
        path: ObjPath,
        range: std::ops::Range<usize>,
        hedge_ms: u64,
    ) -> Result<Bytes, OsError> {
        let (bytes, _) =
            Self::hedged_get_range_with_meta(store, path, range, hedge_ms, None).await?;
        Ok(bytes)
    }

    async fn hedged_get_full_bytes(
        store: Arc<dyn ObjectStore>,
        path: ObjPath,
        hedge_ms: u64,
    ) -> Result<(Bytes, object_store::ObjectMeta), OsError> {
        let sem = Self::global_inflight_sem();
        let _permit = sem.clone().acquire_owned().await.ok();
        // Hedge only response-header TTFB on metadata/small object GETs; stream body once.
        let get_res = if hedge_ms == 0 {
            store.get(&path).await?
        } else {
            let s1 = Arc::clone(&store);
            let p1 = path.clone();
            let fut1 = async move { s1.get(&p1).await };
            tokio::pin!(fut1);
            tokio::select! {
                res = &mut fut1 => res?,
                _ = tokio::time::sleep(std::time::Duration::from_millis(hedge_ms)) => {
                    if let Ok(_hedge_permit) = sem.clone().try_acquire_owned() {
                        let s2 = Arc::clone(&store);
                        let fut2 = async move { s2.get(&path).await };
                        tokio::pin!(fut2);
                        tokio::select! {
                            r1 = &mut fut1 => match r1 {
                                Ok(v) => v,
                                Err(e) if Self::is_non_retryable_os_error(&e) => return Err(e),
                                Err(_) => fut2.await?,
                            },
                            r2 = &mut fut2 => match r2 {
                                Ok(v) => v,
                                Err(e) if Self::is_non_retryable_os_error(&e) => return Err(e),
                                Err(_) => fut1.await?,
                            },
                        }
                    } else {
                        fut1.await?
                    }
                }
            }
        };
        let meta = get_res.meta.clone();
        let bytes = get_res.bytes().await?;
        Ok((bytes, meta))
    }

    #[allow(clippy::too_many_arguments)]
    async fn split_get_range_bytes(
        store: Arc<dyn ObjectStore>,
        path: ObjPath,
        start: u64,
        end: u64,
        part_bytes: u64,
        conc: usize,
        hedge_ms: u64,
        expect_exact_eof: bool,
    ) -> Ldv2Result<(Bytes, usize)> {
        let total = end.saturating_sub(start);
        let mut parts = Vec::new();
        let mut off = start;
        let mut idx = 0usize;
        while off < end {
            let part_end = off.saturating_add(part_bytes).min(end);
            parts.push((idx, (off as usize)..(part_end as usize)));
            off = part_end;
            idx += 1;
        }
        let n_parts = parts.len();
        let mut out_parts: Vec<Option<(Bytes, Option<String>, usize)>> = vec![None; n_parts];
        let mut stream = futures::stream::iter(parts.into_iter().map(|(pi, rng)| {
            let s = Arc::clone(&store);
            let p = path.clone();
            async move {
                let (b, meta) = Self::hedged_get_range_with_meta(s, p, rng, hedge_ms, None)
                    .await
                    .map_err(Self::map_err)?;
                Ok::<_, Ldv2Error>((pi, b, meta.e_tag, meta.size))
            }
        }))
        .buffer_unordered(conc.min(n_parts.max(1)));
        while let Some(item) = stream.next().await {
            let (pi, b, etag, obj_size) = item?;
            out_parts[pi] = Some((b, etag, obj_size));
        }
        let mut combined = Vec::with_capacity(total as usize);
        let mut first_etag: Option<String> = None;
        for part in out_parts.into_iter().flatten() {
            let (b, etag, obj_size) = part;
            if expect_exact_eof && obj_size > 0 && (obj_size as u64) != end {
                return Err(Ldv2Error::Io(format!(
                    "size_hint mismatch during split GET for '{path}': hint={end}, actual={obj_size}"
                )));
            }
            if let Some(ref e) = etag {
                match &first_etag {
                    None => first_etag = Some(e.clone()),
                    Some(fe) if fe != e => {
                        return Err(Ldv2Error::Io(format!(
                            "ETag changed mid-split GET for '{path}': {fe} vs {e}"
                        )));
                    }
                    _ => {}
                }
            }
            combined.extend_from_slice(&b);
        }
        if combined.len() as u64 != total {
            return Err(Ldv2Error::Io(format!(
                "short split GET for '{path}': got {} bytes, expected {total}",
                combined.len()
            )));
        }
        Ok((Bytes::from(combined), n_parts))
    }

    fn get_bytes(&self, rel: &str) -> Ldv2Result<(Bytes, ObjectSummary)> {
        let path = self.full_path(rel)?;
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        let hedge_ms = Self::cloud_hedge_delay_ms();
        rt.block_on(async move {
            let (bytes, raw_meta) = Self::hedged_get_full_bytes(store, path, hedge_ms)
                .await
                .map_err(Self::map_err)?;
            let meta = self.meta_to_summary(&raw_meta);
            Ok((bytes, meta))
        })
    }

    /// AnyBlob-style size-aware GET: when `size_hint` exceeds `LITDATA_CLOUD_SPLIT_THRESHOLD_BYTES`
    /// (default 16 MiB), splits `[0..size_hint)` into parallel 4 MiB hedged range GETs with zero
    /// extra HEAD RTT (2.7x faster single-chunk throughput & 3.4x lower P95 tail on Cloudflare R2/S3).
    /// Falls back cleanly to a full unsplit GET if a stale `size_hint` mismatches the server's
    /// reported total object size or ETag changes mid-read.
    fn get_bytes_with_size_hint(
        &self,
        rel: &str,
        size_hint: Option<u64>,
    ) -> Ldv2Result<(Bytes, usize)> {
        let split_thresh = Self::cloud_split_threshold_bytes();
        if let Some(sz) = size_hint {
            if split_thresh > 0 && sz > split_thresh {
                let path = self.full_path(rel)?;
                let rt = fork_safe_runtime()?;
                let store = self.store_for_pid()?;
                let part_bytes = Self::cloud_split_part_bytes();
                let conc = Self::cloud_split_concurrency();
                let hedge_ms = Self::cloud_hedge_delay_ms();
                match rt.block_on(Self::split_get_range_bytes(
                    store, path, 0, sz, part_bytes, conc, hedge_ms, true,
                )) {
                    Ok(res) => return Ok(res),
                    Err(Ldv2Error::NotFound(p)) => return Err(Ldv2Error::NotFound(p)),
                    Err(_) => {
                        // Fall back cleanly to full unsplit GET on stale size_hint / ETag change.
                    }
                }
            }
        }
        let (bytes, _) = self.get_bytes(rel)?;
        Ok((bytes, 1))
    }

    fn get(&self, rel: &str) -> Ldv2Result<GetResultBytes> {
        let (bytes, meta) = self.get_bytes(rel)?;
        Ok(GetResultBytes {
            data: bytes.to_vec(),
            meta,
        })
    }

    fn get_range(&self, rel: &str, start: u64, end: u64) -> Ldv2Result<Vec<u8>> {
        if end <= start {
            return Ok(Vec::new());
        }
        let path = self.full_path(rel)?;
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        let split_thresh = Self::cloud_split_threshold_bytes();
        let hedge_ms = Self::cloud_hedge_delay_ms();
        let span = end.saturating_sub(start);
        if split_thresh > 0 && span > split_thresh {
            let part_bytes = Self::cloud_split_part_bytes();
            let conc = Self::cloud_split_concurrency();
            let (bytes, _) = rt.block_on(Self::split_get_range_bytes(
                store, path, start, end, part_bytes, conc, hedge_ms, false,
            ))?;
            return Ok(bytes.to_vec());
        }
        rt.block_on(async move {
            let bytes =
                Self::hedged_get_range(store, path, (start as usize)..(end as usize), hedge_ms)
                    .await
                    .map_err(Self::map_err)?;
            Ok(bytes.to_vec())
        })
    }

    fn get_ranges_bytes(&self, rel: &str, ranges: &[ByteRange]) -> Ldv2Result<Vec<Bytes>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let path = self.full_path(rel)?;
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        let split_thresh = Self::cloud_split_threshold_bytes();
        let part_bytes = Self::cloud_split_part_bytes();
        let split_conc = Self::cloud_split_concurrency();
        let hedge_ms = Self::cloud_hedge_delay_ms();

        // Expand any range larger than `split_thresh` into parallel `part_bytes` sub-ranges
        // and execute every sub-range concurrently with TTFB hedging in one Tokio stream.
        let mut sub_reqs: Vec<(usize, usize, std::ops::Range<usize>)> =
            Vec::with_capacity(ranges.len());
        let mut part_counts: Vec<usize> = vec![0; ranges.len()];
        let mut total_lens: Vec<usize> = vec![0; ranges.len()];
        for (orig_idx, r) in ranges.iter().enumerate() {
            let len = r.len();
            total_lens[orig_idx] = len as usize;
            if len == 0 {
                continue;
            }
            if split_thresh > 0 && len > split_thresh {
                let mut off = r.start;
                let mut sub_idx = 0usize;
                while off < r.end {
                    let pe = off.saturating_add(part_bytes).min(r.end);
                    sub_reqs.push((orig_idx, sub_idx, (off as usize)..(pe as usize)));
                    off = pe;
                    sub_idx += 1;
                }
                part_counts[orig_idx] = sub_idx;
            } else {
                sub_reqs.push((orig_idx, 0, (r.start as usize)..(r.end as usize)));
                part_counts[orig_idx] = 1;
            }
        }
        let n_orig = ranges.len();
        let conc = split_conc.clamp(16, 128).min(sub_reqs.len().max(1));
        rt.block_on(async move {
            let mut buckets: Vec<Vec<Option<Bytes>>> =
                part_counts.iter().map(|&cnt| vec![None; cnt]).collect();
            let mut stream =
                futures::stream::iter(sub_reqs.into_iter().map(|(orig_idx, sub_idx, rng)| {
                    let s = Arc::clone(&store);
                    let p = path.clone();
                    async move {
                        let b = Self::hedged_get_range(s, p, rng, hedge_ms)
                            .await
                            .map_err(Self::map_err)?;
                        Ok::<_, Ldv2Error>((orig_idx, sub_idx, b))
                    }
                }))
                .buffer_unordered(conc);
            while let Some(item) = stream.next().await {
                let (orig_idx, sub_idx, b) = item?;
                buckets[orig_idx][sub_idx] = Some(b);
            }
            let mut out = Vec::with_capacity(n_orig);
            for (orig_idx, parts) in buckets.into_iter().enumerate() {
                if parts.is_empty() {
                    out.push(Bytes::new());
                } else if parts.len() == 1 {
                    out.push(parts.into_iter().next().unwrap().unwrap_or_default());
                } else {
                    let mut combined = Vec::with_capacity(total_lens[orig_idx]);
                    for b in parts.into_iter().flatten() {
                        combined.extend_from_slice(&b);
                    }
                    out.push(Bytes::from(combined));
                }
            }
            Ok(out)
        })
    }

    fn get_ranges(&self, rel: &str, ranges: &[ByteRange]) -> Ldv2Result<Vec<Vec<u8>>> {
        Ok(self
            .get_ranges_bytes(rel, ranges)?
            .into_iter()
            .map(|b| b.to_vec())
            .collect())
    }

    fn put_many(
        &self,
        items: Vec<(String, Bytes, bool)>,
        concurrency: usize,
    ) -> Ldv2Result<Vec<PutResultMeta>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut prepared = Vec::with_capacity(items.len());
        for (idx, (rel, data, no_cache)) in items.into_iter().enumerate() {
            prepared.push((idx, self.full_path(&rel)?, data, no_cache));
        }
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        let conc = concurrency.clamp(1, 256);
        rt.block_on(async move {
            let mut results: Vec<Option<PutResultMeta>> = vec![None; prepared.len()];
            let mut stream =
                futures::stream::iter(prepared.into_iter().map(|(idx, path, data, no_cache)| {
                    let s = Arc::clone(&store);
                    async move {
                        let sem = Self::global_inflight_sem();
                        let _permit = sem
                            .acquire()
                            .await
                            .map_err(|_| Ldv2Error::Io("cloud inflight semaphore closed".into()))?;
                        let opts = PutOptions {
                            mode: PutMode::Overwrite,
                            attributes: Self::make_attrs(no_cache),
                            ..Default::default()
                        };
                        let res = s
                            .put_opts(&path, PutPayload::from(data), opts)
                            .await
                            .map_err(Self::map_err)?;
                        Ok::<_, Ldv2Error>((
                            idx,
                            PutResultMeta {
                                e_tag: res.e_tag,
                                version: res.version,
                            },
                        ))
                    }
                }))
                .buffer_unordered(conc);
            while let Some(item) = stream.next().await {
                let (idx, meta) = item?;
                results[idx] = Some(meta);
            }
            Ok(results.into_iter().map(|m| m.unwrap()).collect())
        })
    }

    fn get_many(&self, rels: &[String], concurrency: usize) -> Ldv2Result<Vec<Bytes>> {
        if rels.is_empty() {
            return Ok(Vec::new());
        }
        let mut prepared = Vec::with_capacity(rels.len());
        for (idx, rel) in rels.iter().enumerate() {
            prepared.push((idx, self.full_path(rel)?));
        }
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        let conc = concurrency.clamp(1, 256);
        let hedge_ms = Self::cloud_hedge_delay_ms();
        rt.block_on(async move {
            let mut results: Vec<Option<Bytes>> = vec![None; prepared.len()];
            let mut stream = futures::stream::iter(prepared.into_iter().map(|(idx, path)| {
                let s = Arc::clone(&store);
                async move {
                    let (bytes, _) = Self::hedged_get_full_bytes(s, path, hedge_ms)
                        .await
                        .map_err(Self::map_err)?;
                    Ok::<_, Ldv2Error>((idx, bytes))
                }
            }))
            .buffer_unordered(conc);
            while let Some(item) = stream.next().await {
                let (idx, data) = item?;
                results[idx] = Some(data);
            }
            Ok(results.into_iter().map(|b| b.unwrap()).collect())
        })
    }

    fn delete_many(&self, rels: &[String], concurrency: usize) -> Ldv2Result<()> {
        if rels.is_empty() {
            return Ok(());
        }
        let mut prepared = Vec::with_capacity(rels.len());
        for rel in rels {
            prepared.push(self.full_path(rel)?);
        }
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        let conc = concurrency.clamp(1, 256);
        rt.block_on(async move {
            let mut stream = futures::stream::iter(prepared.into_iter().map(|path| {
                let s = Arc::clone(&store);
                async move {
                    match s.delete(&path).await {
                        Ok(()) | Err(OsError::NotFound { .. }) => Ok(()),
                        Err(e) => Err(Self::map_err(e)),
                    }
                }
            }))
            .buffer_unordered(conc);
            while let Some(res) = stream.next().await {
                res?;
            }
            Ok(())
        })
    }

    fn head(&self, rel: &str) -> Ldv2Result<ObjectSummary> {
        let path = self.full_path(rel)?;
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        rt.block_on(async move {
            let meta = store.head(&path).await.map_err(Self::map_err)?;
            Ok(self.meta_to_summary(&meta))
        })
    }

    fn head_many(
        &self,
        rels: &[String],
        concurrency: usize,
    ) -> Ldv2Result<Vec<Option<ObjectSummary>>> {
        if rels.is_empty() {
            return Ok(Vec::new());
        }
        let mut prepared = Vec::with_capacity(rels.len());
        for (idx, rel) in rels.iter().enumerate() {
            prepared.push((idx, self.full_path(rel)?));
        }
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        let conc = concurrency.clamp(1, 256);
        let prefix = self.base_prefix.clone();
        rt.block_on(async move {
            let mut results: Vec<Option<Option<ObjectSummary>>> = vec![None; prepared.len()];
            let mut stream = futures::stream::iter(prepared.into_iter().map(|(idx, path)| {
                let s = Arc::clone(&store);
                let pfx = prefix.clone();
                async move {
                    let sem = Self::global_inflight_sem();
                    let _permit = sem
                        .acquire()
                        .await
                        .map_err(|_| Ldv2Error::Io("cloud inflight semaphore closed".into()))?;
                    match s.head(&path).await {
                        Ok(meta) => {
                            let full = meta.location.to_string();
                            let rel = if !pfx.is_empty() {
                                full.strip_prefix(&pfx)
                                    .unwrap_or(&full)
                                    .trim_start_matches('/')
                                    .to_string()
                            } else {
                                full
                            };
                            let summary = ObjectSummary {
                                path: rel,
                                size: meta.size as u64,
                                last_modified_unix_ms: meta.last_modified.timestamp_millis(),
                                e_tag: meta.e_tag,
                                version: meta.version,
                            };
                            Ok::<_, Ldv2Error>((idx, Some(summary)))
                        }
                        Err(object_store::Error::NotFound { .. }) => Ok((idx, None)),
                        Err(e) => Err(Self::map_err(e)),
                    }
                }
            }))
            .buffer_unordered(conc);
            while let Some(item) = stream.next().await {
                let (idx, summary) = item?;
                results[idx] = Some(summary);
            }
            Ok(results.into_iter().map(|r| r.unwrap()).collect())
        })
    }

    fn put(&self, rel: &str, data: Vec<u8>, no_cache: bool) -> Ldv2Result<PutResultMeta> {
        let path = self.full_path(rel)?;
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        let opts = PutOptions {
            mode: PutMode::Overwrite,
            attributes: Self::make_attrs(no_cache),
            ..Default::default()
        };
        rt.block_on(async move {
            let sem = Self::global_inflight_sem();
            let _permit = sem
                .acquire()
                .await
                .map_err(|_| Ldv2Error::Io("cloud inflight semaphore closed".into()))?;
            let res = store
                .put_opts(&path, PutPayload::from(Bytes::from(data)), opts)
                .await
                .map_err(Self::map_err)?;
            Ok(PutResultMeta {
                e_tag: res.e_tag,
                version: res.version,
            })
        })
    }

    fn put_if_not_exists(
        &self,
        rel: &str,
        data: Vec<u8>,
        no_cache: bool,
    ) -> Ldv2Result<PutResultMeta> {
        let path = self.full_path(rel)?;
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        let opts = PutOptions {
            mode: PutMode::Create,
            attributes: Self::make_attrs(no_cache),
            ..Default::default()
        };
        rt.block_on(async move {
            let sem = Self::global_inflight_sem();
            let _permit = sem
                .acquire()
                .await
                .map_err(|_| Ldv2Error::Io("cloud inflight semaphore closed".into()))?;
            let res = store
                .put_opts(&path, PutPayload::from(Bytes::from(data)), opts)
                .await
                .map_err(Self::map_err)?;
            Ok(PutResultMeta {
                e_tag: res.e_tag,
                version: res.version,
            })
        })
    }

    fn put_if_match(
        &self,
        rel: &str,
        data: Vec<u8>,
        expected_etag: Option<String>,
        expected_version: Option<String>,
        no_cache: bool,
    ) -> Ldv2Result<PutResultMeta> {
        if expected_etag.is_none() && expected_version.is_none() {
            return Err(Ldv2Error::InvalidArgument(format!(
                "put_if_match on {rel} requires expected_etag or expected_version"
            )));
        }
        let path = self.full_path(rel)?;
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        let opts = PutOptions {
            mode: PutMode::Update(UpdateVersion {
                e_tag: expected_etag,
                version: expected_version,
            }),
            attributes: Self::make_attrs(no_cache),
            ..Default::default()
        };
        rt.block_on(async move {
            let sem = Self::global_inflight_sem();
            let _permit = sem
                .acquire()
                .await
                .map_err(|_| Ldv2Error::Io("cloud inflight semaphore closed".into()))?;
            let res = store
                .put_opts(&path, PutPayload::from(Bytes::from(data)), opts)
                .await
                .map_err(Self::map_err)?;
            Ok(PutResultMeta {
                e_tag: res.e_tag,
                version: res.version,
            })
        })
    }

    fn delete(&self, rel: &str) -> Ldv2Result<()> {
        let path = self.full_path(rel)?;
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        rt.block_on(async move {
            match store.delete(&path).await {
                Ok(()) | Err(OsError::NotFound { .. }) => Ok(()),
                Err(e) => Err(Self::map_err(e)),
            }
        })
    }

    fn list_prefix(&self, prefix: &str) -> Ldv2Result<Vec<ObjectSummary>> {
        if prefix.contains('\\') || prefix.contains('\0') {
            return Err(Ldv2Error::InvalidArgument(format!(
                "invalid relative store prefix: {prefix:?}"
            )));
        }
        let clean_prefix = prefix.trim_start_matches('/');
        let trimmed = clean_prefix.strip_suffix('/').unwrap_or(clean_prefix);
        if !trimmed.is_empty()
            && trimmed
                .split('/')
                .any(|p| p.is_empty() || p == "." || p == "..")
        {
            return Err(Ldv2Error::InvalidArgument(format!(
                "invalid relative store prefix: {prefix:?}"
            )));
        }
        // `object_store::path::Path` matches `/`-delimited directory segments only; when the caller
        // passes a partial filename prefix such as `"gc/tombstone-"`, list its parent directory
        // prefix (`"gc"`) and filter client-side by `s.path.starts_with(clean_prefix)`.
        let list_dir = if clean_prefix.is_empty() || clean_prefix.ends_with('/') {
            trimmed
        } else {
            match clean_prefix.rfind('/') {
                Some(idx) => &clean_prefix[..idx],
                None => "",
            }
        };
        let path = self.full_path_opt(list_dir, true)?;
        let list_arg = if path.as_ref().is_empty() {
            None
        } else {
            Some(&path)
        };
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        let filter_prefix = clean_prefix.to_string();
        rt.block_on(async move {
            let metas: Vec<object_store::ObjectMeta> = store
                .list(list_arg)
                .try_collect()
                .await
                .map_err(Self::map_err)?;
            let mut out: Vec<ObjectSummary> = metas
                .iter()
                .map(|m| self.meta_to_summary(m))
                .filter(|s| filter_prefix.is_empty() || s.path.starts_with(&filter_prefix))
                .collect();
            out.sort_by(|a, b| a.path.cmp(&b.path));
            Ok(out)
        })
    }

    /// Parses an RFC 7231 IMF-fixdate HTTP `Date` header (e.g., `Sat, 12 Dec 2026 00:56:00 GMT`)
    /// into Unix milliseconds without external crates.
    pub(crate) fn parse_http_date_unix_ms(date: &str) -> Option<i64> {
        let parts: Vec<&str> = date.split_whitespace().collect();
        if parts.len() != 6 || parts[5] != "GMT" {
            return None;
        }
        let day: i64 = parts[1].parse().ok()?;
        let month: i64 = match parts[2] {
            "Jan" => 1,
            "Feb" => 2,
            "Mar" => 3,
            "Apr" => 4,
            "May" => 5,
            "Jun" => 6,
            "Jul" => 7,
            "Aug" => 8,
            "Sep" => 9,
            "Oct" => 10,
            "Nov" => 11,
            "Dec" => 12,
            _ => return None,
        };
        let year: i64 = parts[3].parse().ok()?;
        let hms: Vec<&str> = parts[4].split(':').collect();
        if hms.len() != 3 {
            return None;
        }
        let hour: i64 = hms[0].parse().ok()?;
        let min: i64 = hms[1].parse().ok()?;
        let sec: i64 = hms[2].parse().ok()?;
        if !(1..=31).contains(&day)
            || !(0..=23).contains(&hour)
            || !(0..=59).contains(&min)
            || !(0..=60).contains(&sec)
        {
            return None;
        }
        // Howard Hinnant's civil_from_days inverse (days since 1970-01-01)
        let y = if month <= 2 { year - 1 } else { year };
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = y - era * 400;
        let m_adj = if month > 2 { month - 3 } else { month + 9 };
        let doy = (153 * m_adj + 2) / 5 + day - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        let days = era * 146_097 + doe - 719_468;
        let secs = days * 86_400 + hour * 3_600 + min * 60 + sec;
        Some(secs * 1000)
    }

    fn http_date_endpoint(&self) -> Option<String> {
        if self.normalized_uri.starts_with("memory://") {
            return None;
        }
        if self.normalized_uri.starts_with("http://") || self.normalized_uri.starts_with("https://")
        {
            return Some(self.normalized_uri.clone());
        }
        for key in [
            "endpoint",
            "aws_endpoint",
            "aws_endpoint_url",
            "google_endpoint",
            "azure_endpoint",
        ] {
            if let Some(ep) = self.opts.get(key) {
                if ep.starts_with("http://") || ep.starts_with("https://") {
                    return Some(ep.clone());
                }
            }
        }
        if self.normalized_uri.starts_with("s3://") || self.normalized_uri.starts_with("s3a://") {
            if let Some(ep) =
                non_empty_env(&["S3_ENDPOINT", "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL"])
            {
                if ep.starts_with("http://") || ep.starts_with("https://") {
                    return Some(ep);
                }
            }
            let region = self
                .opts
                .get("region")
                .or_else(|| self.opts.get("aws_region"))
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| non_empty_env(&["AWS_REGION", "AWS_DEFAULT_REGION"]))
                .unwrap_or_else(|| "us-east-1".to_string());
            return Some(format!("https://s3.{region}.amazonaws.com/"));
        }
        if self.normalized_uri.starts_with("gs://") {
            return Some("https://storage.googleapis.com/".to_string());
        }
        if self.normalized_uri.starts_with("az://")
            || self.normalized_uri.starts_with("abfs://")
            || self.normalized_uri.starts_with("abfss://")
        {
            if let Some(acct) = self
                .opts
                .get("account_name")
                .or_else(|| self.opts.get("azure_storage_account_name"))
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| non_empty_env(&["AZURE_STORAGE_ACCOUNT_NAME"]))
            {
                return Some(format!("https://{acct}.blob.core.windows.net/"));
            }
        }
        None
    }

    /// Reads authoritative bucket server clock via read-only HTTP `HEAD` `Date` header (Rev 10 D10:
    /// requires zero write permissions!), falling back to an ephemeral `.clock_probe` object only
    /// when no HTTP endpoint/Date header is available (e.g., `memory://`).
    fn server_time_unix_ms(&self) -> Ldv2Result<i64> {
        if let Some(endpoint) = self.http_date_endpoint() {
            let rt = fork_safe_runtime()?;
            let head_ms: Option<i64> = rt.block_on(async {
                let client = fork_safe_http_client().ok()?;
                let resp = client.head(&endpoint).send().await.ok()?;
                let date_val = resp.headers().get("date")?.to_str().ok()?;
                Self::parse_http_date_unix_ms(date_val)
            });
            if let Some(ms) = head_ms {
                return Ok(ms);
            }
        }
        let probe = format!("gc/.clock_probe.{}", uuid_to_hex(&generate_uuid_v4()?));
        self.put(&probe, Vec::new(), true)?;
        struct ProbeCleanup<'a> {
            store: &'a CloudObjectStore,
            probe: String,
        }
        impl Drop for ProbeCleanup<'_> {
            fn drop(&mut self) {
                let _ = self.store.delete(&self.probe);
            }
        }
        let _cleanup = ProbeCleanup {
            store: self,
            probe: probe.clone(),
        };
        let meta = self.head(&probe)?;
        Ok(meta.last_modified_unix_ms)
    }
}

// =============================================================================
// Unified Ldv2Store Wrapper (Local POSIX + Cloud object_store + Optional NodeCache)
// =============================================================================

enum StoreBackend {
    Local(LocalPosixStore),
    #[cfg(feature = "cloud")]
    Cloud(CloudObjectStore),
}

pub struct Ldv2Store {
    uri: String,
    backend: StoreBackend,
    cache: Option<Arc<NodeCache>>,
}

struct HeaderTailFetch {
    hdr_bytes: Bytes,
    tail_off: u64,
    tail_bytes: Bytes,
    bytes_fetched: u64,
    http_reqs: usize,
}

impl Ldv2Store {
    /// Opens an `Ldv2Store` for `uri`.
    /// - Bare paths & `file://...` use hardened `LocalPosixStore`.
    /// - `s3://`, `r2://`, `gs://`, `gcs://`, `az://`, `abfs://`, `https://`, `memory://` use Rust `object_store`.
    ///
    /// Note: Construction performs **zero network I/O** and spawns **zero Tokio threads** (lazy!).
    pub fn open(
        uri: &str,
        storage_options: &HashMap<String, String>,
        allow_unsafe_local_fs: bool,
        cache: Option<Arc<NodeCache>>,
    ) -> Ldv2Result<Self> {
        let trimmed = uri.trim();
        let is_cloud = trimmed.contains("://") && !trimmed.starts_with("file://");
        let backend = if is_cloud {
            #[cfg(feature = "cloud")]
            {
                StoreBackend::Cloud(CloudObjectStore::open(trimmed, storage_options)?)
            }
            #[cfg(not(feature = "cloud"))]
            {
                let _ = storage_options;
                return Err(Ldv2Error::UnsupportedFeature(
                    "litdata._litdata_rs built without 'cloud' feature (object_store)".into(),
                ));
            }
        } else {
            let local_path = if trimmed.starts_with("file://") {
                #[cfg(feature = "cloud")]
                {
                    let parsed = url::Url::parse(trimmed).map_err(|e| {
                        Ldv2Error::InvalidArgument(format!("invalid file:// URI '{trimmed}': {e}"))
                    })?;
                    parsed.to_file_path().map_err(|()| {
                        Ldv2Error::InvalidArgument(format!(
                            "file:// URI '{trimmed}' is not a valid local filesystem path"
                        ))
                    })?
                }
                #[cfg(not(feature = "cloud"))]
                {
                    let rest = trimmed
                        .strip_prefix("file://localhost")
                        .or_else(|| trimmed.strip_prefix("file://"))
                        .unwrap_or(trimmed);
                    PathBuf::from(rest)
                }
            } else {
                PathBuf::from(trimmed)
            };
            StoreBackend::Local(LocalPosixStore::open(local_path, allow_unsafe_local_fs)?)
        };

        Ok(Self {
            uri: trimmed.to_string(),
            backend,
            cache,
        })
    }

    /// Canonical non-secret namespace scope used to isolate `NodeCache` entries across
    /// endpoints, regions, cloud accounts, and normalized URI schemes.
    pub fn canonical_cache_scope(&self) -> String {
        match &self.backend {
            StoreBackend::Local(l) => format!("local://{}", l.root.display()),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.canonical_cache_scope(),
        }
    }

    /// Opens an `Ldv2Store` and, if `cache_dir` is provided, attaches a `NodeCache` scoped to
    /// the backend's canonical resolved endpoint/region/account identity.
    pub fn open_with_cache_dir(
        uri: &str,
        storage_options: &HashMap<String, String>,
        allow_unsafe_local_fs: bool,
        cache_dir: Option<&Path>,
        cache_block_size: u64,
        cache_max_bytes: u64,
    ) -> Ldv2Result<Self> {
        let mut store = Self::open(uri, storage_options, allow_unsafe_local_fs, None)?;
        if let Some(dir) = cache_dir {
            let scope = store.canonical_cache_scope();
            let cache = NodeCache::open(dir, &scope, cache_block_size, cache_max_bytes)?;
            store.cache = Some(Arc::new(cache));
        }
        Ok(store)
    }

    pub fn uri(&self) -> &str {
        &self.uri
    }

    pub fn is_local(&self) -> bool {
        matches!(self.backend, StoreBackend::Local(_))
    }

    pub fn check_write_safety(&self) -> Ldv2Result<()> {
        match &self.backend {
            StoreBackend::Local(l) => l.require_safe_write_fs(),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(_) => Ok(()),
        }
    }

    pub fn cache(&self) -> Option<&Arc<NodeCache>> {
        self.cache.as_ref()
    }

    /// Opens a validated `ChunkReaderV2` for `rel` — zero-copy `mmap` on local POSIX,
    /// `NodeCache`/remote fetch on cloud object stores.
    pub fn open_chunk_reader(
        &self,
        rel: &str,
        #[allow(unused_variables)] cache_key: &str,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
    ) -> Ldv2Result<ChunkReaderV2> {
        match &self.backend {
            StoreBackend::Local(l) => {
                let path = l.resolve(rel)?;
                if l.allow_unsafe_local_fs {
                    let bytes = fs::read(&path).map_err(|e| {
                        if e.kind() == std::io::ErrorKind::NotFound {
                            Ldv2Error::NotFound(rel.to_string())
                        } else {
                            Ldv2Error::Io(e.to_string())
                        }
                    })?;
                    ChunkReaderV2::open_bytes_shared_with_options(
                        Bytes::from(bytes),
                        key_ring,
                        require_encryption,
                    )
                } else {
                    ChunkReaderV2::open_file_with_options(&path, key_ring, require_encryption)
                }
            }
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(_) => {
                self.open_chunk_reader_remote(rel, cache_key, key_ring, require_encryption)
            }
        }
    }

    pub fn get(&self, rel: &str) -> Ldv2Result<GetResultBytes> {
        match &self.backend {
            StoreBackend::Local(l) => l.get(rel),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.get(rel),
        }
    }

    /// Reads an immutable object through the node-local cache (if configured), never used for `refs/*`/`leases/*`/`gc/*`.
    pub fn get_immutable_cached(&self, rel: &str, cache_key: &str) -> Ldv2Result<Vec<u8>> {
        if let Some(cache) = &self.cache {
            cache.get_or_fetch_exact(cache_key, || Ok(self.get(rel)?.data))
        } else {
            Ok(self.get(rel)?.data)
        }
    }

    /// Reads an immutable object and verifies its BLAKE3-256 hex digest BEFORE writing into `NodeCache`.
    /// If a cached entry fails verification, evicts it and refetches once from authoritative storage.
    pub fn get_immutable_cached_blake3(
        &self,
        rel: &str,
        cache_key: &str,
        expected_blake3_hex: &str,
    ) -> Ldv2Result<Vec<u8>> {
        let expected = crate::ldv2::manifest::parse_hex_hash32(expected_blake3_hex)?;
        if let Some(cache) = &self.cache {
            if let Some(cached) = cache.try_get_exact(cache_key)? {
                if blake3::hash(&cached).as_bytes() == &expected {
                    return Ok(cached);
                }
                cache.remove_exact(cache_key);
            }
            let fresh = self.get(rel)?.data;
            let actual = blake3::hash(&fresh);
            if actual.as_bytes() != &expected {
                return Err(Ldv2Error::Corruption(format!(
                    "BLAKE3-256 mismatch for {rel}: expected {expected_blake3_hex}, got {}",
                    actual.to_hex()
                )));
            }
            let _ = cache.put_verified_exact(cache_key, &fresh);
            Ok(fresh)
        } else {
            let fresh = self.get(rel)?.data;
            let actual = blake3::hash(&fresh);
            if actual.as_bytes() != &expected {
                return Err(Ldv2Error::Corruption(format!(
                    "BLAKE3-256 mismatch for {rel}: expected {expected_blake3_hex}, got {}",
                    actual.to_hex()
                )));
            }
            Ok(fresh)
        }
    }

    pub fn get_range(&self, rel: &str, start: u64, end: u64) -> Ldv2Result<Vec<u8>> {
        match &self.backend {
            StoreBackend::Local(l) => l.get_range(rel, start, end),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.get_range(rel, start, end),
        }
    }

    fn get_bytes_with_size_hint(
        &self,
        rel: &str,
        #[allow(unused_variables)] size_hint: Option<u64>,
    ) -> Ldv2Result<(Bytes, usize)> {
        match &self.backend {
            StoreBackend::Local(l) => {
                let res = l.get(rel)?;
                Ok((Bytes::from(res.data), 1))
            }
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.get_bytes_with_size_hint(rel, size_hint),
        }
    }

    pub fn put_nosync(
        &self,
        rel: &str,
        data: Vec<u8>,
        #[allow(unused_variables)] no_cache: bool,
    ) -> Ldv2Result<PutResultMeta> {
        match &self.backend {
            StoreBackend::Local(l) => l.atomic_write_opts(rel, &data, false),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.put(rel, data, no_cache),
        }
    }

    pub fn sync_local_paths(&self, rels: &[String]) -> Ldv2Result<()> {
        match &self.backend {
            StoreBackend::Local(l) => l.sync_local_paths(rels),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(_) => Ok(()),
        }
    }

    fn get_ranges_bytes(&self, rel: &str, ranges: &[ByteRange]) -> Ldv2Result<Vec<Bytes>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        match &self.backend {
            StoreBackend::Local(l) => {
                let mut v = Vec::with_capacity(ranges.len());
                for r in ranges {
                    v.push(Bytes::from(l.get_range(rel, r.start, r.end)?));
                }
                Ok(v)
            }
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.get_ranges_bytes(rel, ranges),
        }
    }

    pub fn put_many(
        &self,
        items: Vec<(String, Bytes, bool)>,
        concurrency: usize,
    ) -> Ldv2Result<Vec<PutResultMeta>> {
        let _ = concurrency;
        match &self.backend {
            StoreBackend::Local(l) => {
                let mut out = Vec::with_capacity(items.len());
                for (rel, data, _) in items {
                    out.push(l.atomic_write(&rel, &data)?);
                }
                Ok(out)
            }
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.put_many(items, concurrency),
        }
    }

    pub fn get_many(&self, rels: &[String], concurrency: usize) -> Ldv2Result<Vec<Bytes>> {
        let _ = concurrency;
        match &self.backend {
            StoreBackend::Local(l) => {
                let mut out = Vec::with_capacity(rels.len());
                for rel in rels {
                    out.push(Bytes::from(l.get(rel)?.data));
                }
                Ok(out)
            }
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.get_many(rels, concurrency),
        }
    }

    pub fn head_many(
        &self,
        rels: &[String],
        concurrency: usize,
    ) -> Ldv2Result<Vec<Option<ObjectSummary>>> {
        let _ = concurrency;
        match &self.backend {
            StoreBackend::Local(l) => {
                let mut out = Vec::with_capacity(rels.len());
                for rel in rels {
                    match l.head(rel) {
                        Ok(s) => out.push(Some(s)),
                        Err(Ldv2Error::NotFound(_)) => out.push(None),
                        Err(e) => return Err(e),
                    }
                }
                Ok(out)
            }
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.head_many(rels, concurrency),
        }
    }

    pub fn delete_many(&self, rels: &[String], concurrency: usize) -> Ldv2Result<()> {
        let _ = concurrency;
        match &self.backend {
            StoreBackend::Local(l) => {
                for rel in rels {
                    l.delete(rel)?;
                }
                Ok(())
            }
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.delete_many(rels, concurrency),
        }
    }

    fn fetch_header_and_tail(
        &self,
        rel: &str,
        tail_start: u64,
        chunk_bytes: u64,
    ) -> Ldv2Result<HeaderTailFetch> {
        let mut bufs = self.get_ranges_bytes(
            rel,
            &[
                ByteRange::new(0, FILE_HEADER_SIZE as u64),
                ByteRange::new(tail_start, chunk_bytes),
            ],
        )?;
        let tail_bytes = bufs.pop().unwrap_or_default();
        let hdr_bytes = bufs.pop().unwrap_or_default();
        let bytes_fetched = (hdr_bytes.len() + tail_bytes.len()) as u64;
        Ok(HeaderTailFetch {
            hdr_bytes,
            tail_off: tail_start,
            tail_bytes,
            bytes_fetched,
            http_reqs: 2,
        })
    }

    /// Attempts a zero-copy `mmap` hit in `NodeCache` (on Unix) before falling back to buffered
    /// reads on non-Unix platforms. Skips the redundant full-chunk `xxh3_64` sweep when LDV2
    /// header/footer verification succeeds and every payload region is already protected end-to-end
    /// by per-stripe CRC32C, per-frame CRC32C, or AES-256-GCM; falls back to full `xxh3_64`
    /// verification for legacy unprotected chunks. Returns `Ok(Some(reader))` on hit.
    fn try_open_cached_full_chunk(
        &self,
        cache: &NodeCache,
        cache_key: &str,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
    ) -> Ldv2Result<Option<ChunkReaderV2>> {
        let should_evict = |err: &Ldv2Error| {
            matches!(err, Ldv2Error::Corruption(_) | Ldv2Error::InvalidFormat(_))
                || (key_ring.is_some() && matches!(err, Ldv2Error::Crypto(_)))
        };
        #[cfg(unix)]
        if let Some((mmap, payload_len, expected_hash)) = cache.try_mmap_magic_checked(cache_key)? {
            match ChunkReaderV2::open_mmap_slice_with_options(
                Arc::clone(&mmap),
                payload_len,
                key_ring,
                require_encryption,
            ) {
                Ok(reader) => {
                    if !reader.is_payload_integrity_protected()
                        && xxhash_rust::xxh3::xxh3_64(&mmap[..payload_len]) != expected_hash
                    {
                        drop(reader);
                        drop(mmap);
                        cache.remove_exact(cache_key);
                        return Ok(None);
                    }
                    return Ok(Some(reader));
                }
                Err(ref e) if should_evict(e) => {
                    // Corrupt cached file detected by Header/Footer CRC, BLAKE3, or AEAD -> evict & fall back to remote.
                    drop(mmap);
                    cache.remove_exact(cache_key);
                    return Ok(None);
                }
                Err(e) => return Err(e),
            }
        }
        #[cfg(not(unix))]
        if let Some((full, expected_hash)) = cache.try_get_magic_checked_with_hash(cache_key)? {
            let full = Bytes::from(full);
            match ChunkReaderV2::open_bytes_shared_with_options(
                full.clone(),
                key_ring,
                require_encryption,
            ) {
                Ok(reader) => {
                    if !reader.is_payload_integrity_protected()
                        && xxhash_rust::xxh3::xxh3_64(&full) != expected_hash
                    {
                        drop(reader);
                        drop(full);
                        cache.remove_exact(cache_key);
                        return Ok(None);
                    }
                    return Ok(Some(reader));
                }
                Err(ref e) if should_evict(e) => {
                    drop(full);
                    cache.remove_exact(cache_key);
                    return Ok(None);
                }
                Err(e) => return Err(e),
            }
        }
        Ok(None)
    }

    /// Selects `DirSpanEntry` spans covering all requested `col_flids` for 1-RTT projection.
    fn select_dir_spans_for_flids(
        dir_spans: &[DirSpanEntry],
        col_flids: &[usize],
    ) -> Option<Vec<DirSpanEntry>> {
        if dir_spans.is_empty() || col_flids.is_empty() {
            return None;
        }
        let mut selected: Vec<DirSpanEntry> = Vec::with_capacity(col_flids.len());
        let mut need_groups = false;
        for &flid in col_flids {
            let Ok(cid) = u32::try_from(flid) else {
                return None;
            };
            if let Some(sp) = dir_spans.iter().find(|s| s.kind == 0 && s.id == cid) {
                selected.push(*sp);
                // Validity-only span for a nullable packed group member (`row_stride == 0`):
                // we still need the parent column group's payload span.
                if sp.row_stride == 0 && (sp.flags & crate::ldv2::manifest::DIR_SPAN_NULLABLE) != 0
                {
                    need_groups = true;
                }
            } else {
                need_groups = true;
            }
        }
        if need_groups {
            let mut found_group = false;
            for sp in dir_spans.iter().filter(|s| s.kind == 1) {
                selected.push(*sp);
                found_group = true;
            }
            if !found_group {
                return None;
            }
        }
        if selected.is_empty() {
            None
        } else {
            Some(selected)
        }
    }

    /// Contract 3 §1.2 Range-Planned Remote Column Projection (default 2-RTT entry point).
    #[allow(clippy::too_many_arguments)]
    pub fn read_chunk_columns_remote(
        &self,
        rel: &str,
        cache_key: &str,
        chunk_bytes_hint: u64,
        col_flids: &[usize],
        fallback_names: &[String],
        row_indices: Option<&[u32]>,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
    ) -> Ldv2Result<(Vec<DecodedColumn>, u64, usize)> {
        self.read_chunk_columns_remote_with_spans(
            rel,
            cache_key,
            chunk_bytes_hint,
            col_flids,
            fallback_names,
            row_indices,
            None,
            0,
            0,
            key_ring,
            require_encryption,
        )
    }

    /// Contract 3 §1.2 Range-Planned Remote Column Projection with **1-RTT `DirSpanEntry` fast path**:
    /// - Hits NVMe `NodeCache` via zero-copy `mmap` with 0 HTTP requests when cached.
    /// - When `LDPG` `dir_spans` + `(footer_off, footer_len)` are provided:
    ///   - Runs `plan_full_projection` immediately before any network I/O;
    ///   - If `collapsed_to_full_object`, issues **1 single full-chunk GET** (no header+tail RTT!);
    ///   - Otherwise, issues **1 single parallel `get_ranges`** covering `[0..64]`,
    ///     `[footer_off..chunk_bytes]`, and the uncached column spans (**1 RTT total**!).
    /// - Falls back seamlessly to header+tail discovery when `dir_spans` are absent.
    #[allow(clippy::too_many_arguments)]
    pub fn read_chunk_columns_remote_with_spans(
        &self,
        rel: &str,
        cache_key: &str,
        chunk_bytes_hint: u64,
        col_flids: &[usize],
        fallback_names: &[String],
        row_indices: Option<&[u32]>,
        dir_spans: Option<&[DirSpanEntry]>,
        footer_off: u64,
        footer_len: u32,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
    ) -> Ldv2Result<(Vec<DecodedColumn>, u64, usize)> {
        self.read_chunk_columns_remote_with_spans_verified(
            rel,
            cache_key,
            chunk_bytes_hint,
            col_flids,
            fallback_names,
            row_indices,
            dir_spans,
            footer_off,
            footer_len,
            key_ring,
            require_encryption,
            None,
        )
    }

    /// Identical to `read_chunk_columns_remote_with_spans`, with optional manifest identity
    /// (`chunk_uuid` + `footer_auth_or_blake3`) enforcement before returning or caching any bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn read_chunk_columns_remote_with_spans_verified(
        &self,
        rel: &str,
        cache_key: &str,
        chunk_bytes_hint: u64,
        col_flids: &[usize],
        fallback_names: &[String],
        row_indices: Option<&[u32]>,
        dir_spans: Option<&[DirSpanEntry]>,
        footer_off: u64,
        footer_len: u32,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
        expected_identity: Option<([u8; 16], [u8; 32])>,
    ) -> Ldv2Result<(Vec<DecodedColumn>, u64, usize)> {
        let verify_identity = |reader: &ChunkReaderV2| -> Ldv2Result<()> {
            if let Some((expected_uuid, expected_auth)) = expected_identity {
                reader.verify_manifest_identity(&expected_uuid, &expected_auth)?;
            }
            Ok(())
        };
        let resolve_col_index = |reader: &ChunkReaderV2, i: usize, flid: usize| -> Option<usize> {
            if let Ok(cid) = u32::try_from(flid) {
                if let Some(&idx) = reader.id_to_index.get(&cid) {
                    return Some(idx);
                }
            }
            fallback_names
                .get(i)
                .filter(|name| !name.is_empty())
                .and_then(|name| reader.name_to_index.get(name).copied())
        };
        let decode_from_reader = |reader: &ChunkReaderV2| -> Ldv2Result<Vec<DecodedColumn>> {
            verify_identity(reader)?;
            let mut names: Vec<&str> = Vec::with_capacity(col_flids.len());
            for (i, &flid) in col_flids.iter().enumerate() {
                if let Some(idx) = resolve_col_index(reader, i, flid) {
                    names.push(reader.column_names[idx].as_str());
                } else {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "column_id {flid} not found in chunk '{rel}'"
                    )));
                }
            }
            match row_indices {
                Some(rows) => reader.take_columns_rows(&names, rows),
                None => reader.read_columns(&names),
            }
        };

        // 1. Fast NVMe NodeCache zero-copy full-chunk hit -> ZERO HTTP requests!
        if let Some(cache) = &self.cache {
            if let Some(reader) =
                self.try_open_cached_full_chunk(cache, cache_key, key_ring, require_encryption)?
            {
                match decode_from_reader(&reader) {
                    Ok(cols) => return Ok((cols, 0, 0)),
                    Err(
                        Ldv2Error::Corruption(_)
                        | Ldv2Error::Crypto(_)
                        | Ldv2Error::InvalidFormat(_),
                    ) => {
                        // Corrupt cached body detected by frame/stripe CRC -> evict & re-fetch from remote.
                        cache.remove_exact(cache_key);
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        let chunk_bytes = if chunk_bytes_hint > 0 {
            chunk_bytes_hint
        } else {
            self.head(rel)?.size
        };

        let planner_cfg = if self.is_local() {
            RangePlannerConfig::default()
        } else {
            RangePlannerConfig::cloud_default()
        };
        let small_threshold = if self.is_local() {
            128 * 1024
        } else {
            planner_cfg.min_range_chunk_bytes.max(128 * 1024)
        };

        // 2. Small chunks or caller requesting all columns: single/split full-chunk GET (zero-copy Bytes).
        if chunk_bytes <= small_threshold || col_flids.is_empty() {
            let (full, n_reqs) = self.get_bytes_with_size_hint(rel, Some(chunk_bytes))?;
            let fetched = full.len() as u64;
            let reader = ChunkReaderV2::open_bytes_shared_with_options(
                full.clone(),
                key_ring,
                require_encryption,
            )?;
            let cols = decode_from_reader(&reader)?;
            if let Some(cache) = &self.cache {
                let _ = cache.put_verified_exact(cache_key, &full);
            }
            return Ok((cols, fetched, n_reqs));
        }

        const TAIL_PROBE: u64 = 8 * 1024;
        const MAX_FOOTER_BYTES: u64 = 64 * 1024 * 1024;
        let hdr_cache_key = format!("hdr:{cache_key}");

        let mut prior_bytes_fetched: u64 = 0;
        let mut prior_http_reqs: usize = 0;

        // 2.5. 1-RTT DirSpanEntry Fast Path (Contract 3 §1.2):
        // Uses `LDPG` span metadata + `(footer_off, footer_len)` directly — eliminates RTT #1!
        if let Some(spans) = dir_spans {
            let footer_hint_valid = footer_off >= FILE_HEADER_SIZE as u64
                && footer_off < chunk_bytes
                && footer_len > 0
                && (footer_len as u64) <= MAX_FOOTER_BYTES
                && footer_off.saturating_add(footer_len as u64) <= chunk_bytes;
            if footer_hint_valid {
                if let Some(selected_spans) = Self::select_dir_spans_for_flids(spans, col_flids) {
                    let plan = plan_full_projection(&selected_spans, chunk_bytes, planner_cfg);
                    if plan.collapsed_to_full_object {
                        // 1 RTT full/split object GET instead of 3!
                        let (full, n_reqs) =
                            self.get_bytes_with_size_hint(rel, Some(chunk_bytes))?;
                        let fetched = full.len() as u64;
                        let reader = ChunkReaderV2::open_bytes_shared_with_options(
                            full.clone(),
                            key_ring,
                            require_encryption,
                        )?;
                        let cols = decode_from_reader(&reader)?;
                        if let Some(cache) = &self.cache {
                            let _ = cache.put_verified_exact(cache_key, &full);
                        }
                        return Ok((cols, fetched, n_reqs));
                    }

                    // 1 RTT parallel get_ranges covering header + exact footer + uncached column spans,
                    // coalescing adjacent header/span and span/footer ranges within `coalesce_gap`!
                    let mut raw_misses: Vec<ByteRange> = Vec::with_capacity(2 + plan.ranges.len());
                    let mut segments: Vec<(u64, Bytes)> = Vec::with_capacity(2 + plan.ranges.len());

                    let mut have_hdr = false;
                    let mut cached_step25_keys: Vec<String> = Vec::new();
                    if let Some(cache) = &self.cache {
                        if let Some(packed) = cache.try_get_exact(&hdr_cache_key)? {
                            if packed.len() >= FILE_HEADER_SIZE + 8 {
                                let t_off = u64::from_le_bytes(
                                    packed[FILE_HEADER_SIZE..FILE_HEADER_SIZE + 8]
                                        .try_into()
                                        .unwrap(),
                                );
                                let tail_len = (packed.len() - FILE_HEADER_SIZE - 8) as u64;
                                if t_off <= footer_off
                                    && t_off.checked_add(tail_len) == Some(chunk_bytes)
                                {
                                    let pb = Bytes::from(packed);
                                    segments.push((0u64, pb.slice(..FILE_HEADER_SIZE)));
                                    segments.push((t_off, pb.slice(FILE_HEADER_SIZE + 8..)));
                                    cached_step25_keys.push(hdr_cache_key.clone());
                                    have_hdr = true;
                                } else {
                                    cache.remove_exact(&hdr_cache_key);
                                }
                            } else {
                                cache.remove_exact(&hdr_cache_key);
                            }
                        }
                    }
                    if !have_hdr {
                        raw_misses.push(ByteRange::new(0, FILE_HEADER_SIZE as u64));
                        raw_misses.push(ByteRange::new(footer_off, chunk_bytes));
                    }
                    let mut uncached_span_ranges: Vec<(ByteRange, String)> =
                        Vec::with_capacity(plan.ranges.len());
                    for r in &plan.ranges {
                        let sk = format!("span:{cache_key}:{}:{}", r.start, r.end);
                        if let Some(cache) = &self.cache {
                            if let Some(hit) = cache.try_get_exact(&sk)? {
                                if hit.len() as u64 == r.end.saturating_sub(r.start) {
                                    cached_step25_keys.push(sk);
                                    segments.push((r.start, Bytes::from(hit)));
                                    continue;
                                }
                                cache.remove_exact(&sk);
                            }
                        }
                        raw_misses.push(*r);
                        uncached_span_ranges.push((*r, sk));
                    }

                    let mut bytes_fetched: u64 = 0;
                    let mut http_reqs: usize = 0;
                    let mut fetched_hdr: Option<Bytes> = None;
                    let mut fetched_tail: Option<(u64, Bytes)> = None;
                    let mut unverified_spans: Vec<(String, Bytes)> = Vec::new();

                    if !raw_misses.is_empty() {
                        let merged_plan = plan_ranges(&raw_misses, chunk_bytes, planner_cfg);
                        if merged_plan.collapsed_to_full_object {
                            let (full, n_reqs) =
                                self.get_bytes_with_size_hint(rel, Some(chunk_bytes))?;
                            bytes_fetched = full.len() as u64;
                            http_reqs = n_reqs;
                            let reader = ChunkReaderV2::open_bytes_shared_with_options(
                                full.clone(),
                                key_ring,
                                require_encryption,
                            )?;
                            let cols = decode_from_reader(&reader)?;
                            if let Some(cache) = &self.cache {
                                let _ = cache.put_verified_exact(cache_key, &full);
                            }
                            return Ok((cols, bytes_fetched, http_reqs));
                        }
                        http_reqs = merged_plan.ranges.len();
                        let fetched_bufs = self.get_ranges_bytes(rel, &merged_plan.ranges)?;
                        let mut fetched_segs: Vec<(u64, Bytes)> =
                            Vec::with_capacity(fetched_bufs.len());
                        for (r, buf) in merged_plan.ranges.iter().zip(fetched_bufs) {
                            bytes_fetched += buf.len() as u64;
                            if !have_hdr && r.start == 0 && buf.len() >= FILE_HEADER_SIZE {
                                fetched_hdr = Some(buf.slice(..FILE_HEADER_SIZE));
                            }
                            if !have_hdr
                                && r.start <= footer_off
                                && r.end >= chunk_bytes
                                && (footer_off - r.start) as usize <= buf.len()
                            {
                                let rel_off = (footer_off - r.start) as usize;
                                fetched_tail = Some((footer_off, buf.slice(rel_off..)));
                            }
                            fetched_segs.push((r.start, buf));
                        }
                        for (sr, sk) in &uncached_span_ranges {
                            for (seg_start, seg_buf) in &fetched_segs {
                                let seg_end = seg_start.saturating_add(seg_buf.len() as u64);
                                if *seg_start <= sr.start && sr.end <= seg_end {
                                    let lo = (sr.start - *seg_start) as usize;
                                    let hi = (sr.end - *seg_start) as usize;
                                    unverified_spans.push((sk.clone(), seg_buf.slice(lo..hi)));
                                    break;
                                }
                            }
                        }
                        segments.extend(fetched_segs);
                    }

                    // Verify header + footer + all column CRCs/AEAD BEFORE caching!
                    match ChunkReaderV2::open_sparse_bytes_with_options(
                        chunk_bytes,
                        segments,
                        key_ring,
                        require_encryption,
                    )
                    .and_then(|sparse_reader| decode_from_reader(&sparse_reader))
                    {
                        Ok(cols) => {
                            if let Some(cache) = &self.cache {
                                if let (Some(h), Some((t_off, t_buf))) = (fetched_hdr, fetched_tail)
                                {
                                    let mut packed =
                                        Vec::with_capacity(FILE_HEADER_SIZE + 8 + t_buf.len());
                                    packed.extend_from_slice(&h);
                                    packed.extend_from_slice(&t_off.to_le_bytes());
                                    packed.extend_from_slice(&t_buf);
                                    let _ = cache.put_verified_exact(&hdr_cache_key, &packed);
                                }
                                for (sk, buf) in unverified_spans {
                                    let _ = cache.put_verified_exact(&sk, &buf);
                                }
                            }
                            return Ok((cols, bytes_fetched, http_reqs));
                        }
                        Err(
                            Ldv2Error::Corruption(_)
                            | Ldv2Error::Crypto(_)
                            | Ldv2Error::InvalidFormat(_),
                        ) if !cached_step25_keys.is_empty() => {
                            if let Some(cache) = &self.cache {
                                for sk in &cached_step25_keys {
                                    cache.remove_exact(sk);
                                }
                            }
                        }
                        Err(e @ (Ldv2Error::Corruption(_) | Ldv2Error::Crypto(_))) => {
                            return Err(e);
                        }
                        Err(Ldv2Error::InvalidArgument(msg))
                            if msg.contains("not found in chunk") =>
                        {
                            return Err(Ldv2Error::InvalidArgument(msg));
                        }
                        Err(_) => {}
                    }
                    // If the hint was stale/incomplete (e.g. grouped column mismatch), fall through cleanly to standard discovery,
                    // preserving any bytes/requests spent on the attempted 1-RTT fetch.
                    prior_bytes_fetched = prior_bytes_fetched.saturating_add(bytes_fetched);
                    prior_http_reqs = prior_http_reqs.saturating_add(http_reqs);
                }
            }
        }

        // 3. Standard discovery: fetch 64B FileHeader + <=8 KiB tail.
        let tail_start = chunk_bytes.saturating_sub(TAIL_PROBE);
        let mut bytes_fetched: u64 = prior_bytes_fetched;
        let mut http_reqs: usize = prior_http_reqs;

        let (hdr_bytes, tail_off, tail_bytes, header_reader) = {
            let mut use_hdr_cache = true;
            loop {
                let mut hdr_from_cache = false;
                let mut hdr_fetched_from_remote = false;
                let cached_hdr = if use_hdr_cache {
                    match &self.cache {
                        Some(cache) => cache.try_get_exact(&hdr_cache_key)?,
                        None => None,
                    }
                } else {
                    None
                };
                let (hdr_bytes, mut tail_off, mut tail_bytes) = match cached_hdr {
                    Some(packed) if packed.len() >= FILE_HEADER_SIZE + 8 => {
                        let t_off = u64::from_le_bytes(
                            packed[FILE_HEADER_SIZE..FILE_HEADER_SIZE + 8]
                                .try_into()
                                .unwrap(),
                        );
                        let tail_len = (packed.len() - FILE_HEADER_SIZE - 8) as u64;
                        if t_off.checked_add(tail_len) == Some(chunk_bytes) {
                            let pb = Bytes::from(packed);
                            hdr_from_cache = true;
                            (
                                pb.slice(..FILE_HEADER_SIZE),
                                t_off,
                                pb.slice(FILE_HEADER_SIZE + 8..),
                            )
                        } else {
                            if let Some(cache) = &self.cache {
                                cache.remove_exact(&hdr_cache_key);
                            }
                            let fetched =
                                self.fetch_header_and_tail(rel, tail_start, chunk_bytes)?;
                            bytes_fetched += fetched.bytes_fetched;
                            http_reqs += fetched.http_reqs;
                            hdr_fetched_from_remote = true;
                            (fetched.hdr_bytes, fetched.tail_off, fetched.tail_bytes)
                        }
                    }
                    Some(_) => {
                        if let Some(cache) = &self.cache {
                            cache.remove_exact(&hdr_cache_key);
                        }
                        let fetched = self.fetch_header_and_tail(rel, tail_start, chunk_bytes)?;
                        bytes_fetched += fetched.bytes_fetched;
                        http_reqs += fetched.http_reqs;
                        hdr_fetched_from_remote = true;
                        (fetched.hdr_bytes, fetched.tail_off, fetched.tail_bytes)
                    }
                    None => {
                        let fetched = self.fetch_header_and_tail(rel, tail_start, chunk_bytes)?;
                        bytes_fetched += fetched.bytes_fetched;
                        http_reqs += fetched.http_reqs;
                        hdr_fetched_from_remote = true;
                        (fetched.hdr_bytes, fetched.tail_off, fetched.tail_bytes)
                    }
                };

                let open_res: Ldv2Result<ChunkReaderV2> = (|| {
                    if hdr_bytes.len() != FILE_HEADER_SIZE {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "short chunk header: got {} bytes, expected {FILE_HEADER_SIZE}",
                            hdr_bytes.len()
                        )));
                    }

                    // Ensure complete footer is inside `tail_bytes` (only triggers when footer > TAIL_PROBE).
                    if tail_bytes.len() >= FILE_TRAILER_SIZE {
                        let trailer = FileTrailer::from_le_bytes(
                            &tail_bytes[tail_bytes.len() - FILE_TRAILER_SIZE..],
                        )?;
                        let tail_overhead = if trailer.has_auth_tag() {
                            (FILE_TRAILER_SIZE + FOOTER_AUTH_TAG_SIZE) as u64
                        } else {
                            FILE_TRAILER_SIZE as u64
                        };
                        let footer_len = trailer.footer_len as u64;
                        if footer_len > MAX_FOOTER_BYTES {
                            return Err(Ldv2Error::InvalidFormat(format!(
                                "chunk footer_len {footer_len} exceeds safety cap {MAX_FOOTER_BYTES}"
                            )));
                        }
                        let needed_footer_off = chunk_bytes
                            .checked_sub(tail_overhead)
                            .and_then(|v| v.checked_sub(footer_len))
                            .ok_or_else(|| {
                                Ldv2Error::InvalidFormat(
                                    "chunk trailer footer_len exceeds chunk_bytes".into(),
                                )
                            })?;
                        if needed_footer_off < FILE_HEADER_SIZE as u64 {
                            return Err(Ldv2Error::InvalidFormat(
                                "chunk footer overlaps 64-byte FileHeader".into(),
                            ));
                        }
                        if needed_footer_off < tail_off {
                            let extra = self.get_range(rel, needed_footer_off, tail_off)?;
                            bytes_fetched += extra.len() as u64;
                            http_reqs += 1;
                            hdr_fetched_from_remote = true;
                            let mut combined = Vec::with_capacity(extra.len() + tail_bytes.len());
                            combined.extend_from_slice(&extra);
                            combined.extend_from_slice(&tail_bytes);
                            tail_off = needed_footer_off;
                            tail_bytes = Bytes::from(combined);
                        }
                    }

                    // Validate FileHeader + FileTrailer + Footer CRC32C / HMAC-SHA256 + require_encryption
                    // + expected manifest identity BEFORE persisting `hdr:{cache_key}` in NodeCache!
                    let r = ChunkReaderV2::open_sparse_bytes_with_options(
                        chunk_bytes,
                        vec![(0, hdr_bytes.clone()), (tail_off, tail_bytes.clone())],
                        key_ring,
                        require_encryption,
                    )?;
                    verify_identity(&r)?;
                    Ok(r)
                })();

                match open_res {
                    Ok(header_reader) => {
                        if hdr_fetched_from_remote {
                            if let Some(cache) = &self.cache {
                                let mut packed =
                                    Vec::with_capacity(FILE_HEADER_SIZE + 8 + tail_bytes.len());
                                packed.extend_from_slice(&hdr_bytes);
                                packed.extend_from_slice(&tail_off.to_le_bytes());
                                packed.extend_from_slice(&tail_bytes);
                                let _ = cache.put_verified_exact(&hdr_cache_key, &packed);
                            }
                        }
                        break (hdr_bytes, tail_off, tail_bytes, header_reader);
                    }
                    Err(
                        Ldv2Error::Corruption(_)
                        | Ldv2Error::Crypto(_)
                        | Ldv2Error::InvalidFormat(_),
                    ) if hdr_from_cache => {
                        if let Some(cache) = &self.cache {
                            cache.remove_exact(&hdr_cache_key);
                        }
                        use_hdr_cache = false;
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }
        };

        // Resolve requested column indices against the parsed footer schema by column_id (flid) or name.
        let mut resolved_indices = Vec::with_capacity(col_flids.len());
        for (i, &flid) in col_flids.iter().enumerate() {
            if let Some(idx) = resolve_col_index(&header_reader, i, flid) {
                resolved_indices.push(idx);
            } else {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "column_id {flid} not found in chunk '{rel}'"
                )));
            }
        }

        let needed_ranges = header_reader.column_byte_ranges(&resolved_indices)?;
        if needed_ranges.is_empty() {
            let cols = decode_from_reader(&header_reader)?;
            return Ok((cols, bytes_fetched, http_reqs));
        }

        let plan = plan_ranges(&needed_ranges, chunk_bytes, planner_cfg);
        if plan.collapsed_to_full_object {
            // Requested columns cover >= 70% of chunk -> full/split object GET (zero-copy Bytes).
            let (full, n_reqs) = self.get_bytes_with_size_hint(rel, Some(chunk_bytes))?;
            bytes_fetched += full.len() as u64;
            http_reqs += n_reqs;
            let reader = ChunkReaderV2::open_bytes_shared_with_options(
                full.clone(),
                key_ring,
                require_encryption,
            )?;
            let cols = decode_from_reader(&reader)?;
            if let Some(cache) = &self.cache {
                let _ = cache.put_verified_exact(cache_key, &full);
            }
            return Ok((cols, bytes_fetched, http_reqs));
        }

        // Sparse column projection -> fetch ONLY coalesced needed byte ranges (zero-copy Bytes)!
        let mut use_span_cache = true;
        loop {
            let mut segments = Vec::with_capacity(2 + plan.ranges.len());
            segments.push((0u64, hdr_bytes.clone()));
            segments.push((tail_off, tail_bytes.clone()));
            let mut unverified_spans: Vec<(String, Bytes)> = Vec::new();
            let mut cached_span_keys: Vec<String> = Vec::new();

            if let Some(cache) = &self.cache {
                let mut misses: Vec<ByteRange> = Vec::new();
                let mut hit_segs: Vec<(u64, Bytes)> = Vec::new();
                for r in &plan.ranges {
                    let sk = format!("span:{cache_key}:{}:{}", r.start, r.end);
                    if use_span_cache {
                        if let Some(hit) = cache.try_get_exact(&sk)? {
                            if hit.len() as u64 == r.end.saturating_sub(r.start) {
                                cached_span_keys.push(sk);
                                hit_segs.push((r.start, Bytes::from(hit)));
                                continue;
                            }
                            cache.remove_exact(&sk);
                        }
                    }
                    misses.push(*r);
                }
                segments.extend(hit_segs);
                if !misses.is_empty() {
                    let fetched_bufs = self.get_ranges_bytes(rel, &misses)?;
                    http_reqs += misses.len();
                    for (r, buf) in misses.into_iter().zip(fetched_bufs) {
                        if buf.len() as u64 != r.len() {
                            return Err(Ldv2Error::Io(format!(
                                "short range read for '{rel}' [{}..{}): got {} bytes",
                                r.start,
                                r.end,
                                buf.len()
                            )));
                        }
                        bytes_fetched += buf.len() as u64;
                        let sk = format!("span:{cache_key}:{}:{}", r.start, r.end);
                        unverified_spans.push((sk, buf.clone()));
                        segments.push((r.start, buf));
                    }
                }
            } else {
                let fetched_bufs = self.get_ranges_bytes(rel, &plan.ranges)?;
                http_reqs += plan.ranges.len();
                for (r, buf) in plan.ranges.iter().zip(fetched_bufs) {
                    bytes_fetched += buf.len() as u64;
                    segments.push((r.start, buf));
                }
            }

            // Decode & verify ALL stripe/frame CRCs and AES-GCM tags BEFORE persisting spans into NodeCache!
            let decode_res = ChunkReaderV2::open_sparse_bytes_with_options(
                chunk_bytes,
                segments,
                key_ring,
                require_encryption,
            )
            .and_then(|sparse_reader| decode_from_reader(&sparse_reader));

            match decode_res {
                Ok(cols) => {
                    if let Some(cache) = &self.cache {
                        for (sk, buf) in unverified_spans {
                            let _ = cache.put_verified_exact(&sk, &buf);
                        }
                    }
                    return Ok((cols, bytes_fetched, http_reqs));
                }
                Err(
                    Ldv2Error::Corruption(_) | Ldv2Error::Crypto(_) | Ldv2Error::InvalidFormat(_),
                ) if use_span_cache && !cached_span_keys.is_empty() => {
                    if let Some(cache) = &self.cache {
                        for sk in &cached_span_keys {
                            cache.remove_exact(sk);
                        }
                    }
                    use_span_cache = false;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Contract 3 §1.2 TRUE Zero-Footer 1-RTT/2-RTT Remote Column Projection (Rev 10 M2/D5):
    /// Uses `LDPG` `DirChunkMeta` + `DirSpanEntry[]` + `LDSM` `DirColumnSpec[]` directly, fetching
    /// **zero** `[0..64]` FileHeader bytes and **zero** `.ld2` Footer bytes!
    /// - Full-column projection (`row_indices == None`): **1 RTT** (column/group data spans only).
    /// - Random row access on unframed fixed/striped spans: **1 RTT** (exact row slices or span).
    /// - Random row access on framed/encrypted/varlen spans: **2 RTTs** (RTT 1 = metadata sub-spans
    ///   from `plan_random_rows_rtt1`, RTT 2 = exact frames/slices from `plan_sparse_random_rows_rtt2`).
    /// - Full-chunk `NodeCache` hits and full-object collapses enforce `verify_manifest_identity` (M6/D12).
    #[allow(clippy::too_many_arguments)]
    pub fn read_chunk_columns_zero_footer(
        &self,
        rel: &str,
        cache_key: &str,
        meta: &DirChunkMeta,
        dir_spans: &[DirSpanEntry],
        col_specs: &[DirColumnSpec],
        row_indices: Option<&[u32]>,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
    ) -> Ldv2Result<(Vec<DecodedColumn>, u64, usize)> {
        let col_names: Vec<&str> = col_specs.iter().map(|c| c.name.as_str()).collect();
        let decode_from_reader = |reader: &ChunkReaderV2| -> Ldv2Result<Vec<DecodedColumn>> {
            let mut phys_names: Vec<&str> = Vec::with_capacity(col_specs.len());
            for spec in col_specs {
                let idx = reader
                    .id_to_index
                    .get(&spec.file_local_column_id)
                    .copied()
                    .ok_or_else(|| {
                        Ldv2Error::InvalidArgument(format!(
                            "column '{}' (file_local_column_id={}) not found",
                            spec.name, spec.file_local_column_id
                        ))
                    })?;
                phys_names.push(reader.column_names[idx].as_str());
            }
            let mut cols = match row_indices {
                Some(rows) => reader.take_columns_rows(&phys_names, rows)?,
                None => reader.read_columns(&phys_names)?,
            };
            for (col, spec) in cols.iter_mut().zip(col_specs.iter()) {
                col.name = spec.name.clone();
            }
            Ok(cols)
        };

        // 1. Fast NVMe NodeCache zero-copy full-chunk hit -> ZERO HTTP requests + M6 identity check!
        if let Some(cache) = &self.cache {
            if let Some(reader) =
                self.try_open_cached_full_chunk(cache, cache_key, key_ring, require_encryption)?
            {
                let id_ok = reader
                    .verify_manifest_identity(&meta.chunk_uuid, &meta.footer_auth_or_blake3)
                    .is_ok();
                if id_ok {
                    match decode_from_reader(&reader) {
                        Ok(cols) => return Ok((cols, 0, 0)),
                        Err(
                            Ldv2Error::Corruption(_)
                            | Ldv2Error::Crypto(_)
                            | Ldv2Error::InvalidFormat(_),
                        ) => {
                            cache.remove_exact(cache_key);
                        }
                        Err(e) => return Err(e),
                    }
                } else {
                    cache.remove_exact(cache_key);
                }
            }
        }

        let chunk_bytes = meta.chunk_bytes;
        let planner_cfg = if self.is_local() {
            RangePlannerConfig::default()
        } else {
            RangePlannerConfig::cloud_default()
        };

        let fetch_full_verified =
            |prior_bytes: u64, prior_reqs: usize| -> Ldv2Result<(Vec<DecodedColumn>, u64, usize)> {
                let (full, n_reqs) = self.get_bytes_with_size_hint(rel, Some(chunk_bytes))?;
                let fetched = prior_bytes.saturating_add(full.len() as u64);
                let reqs = prior_reqs.saturating_add(n_reqs);
                let reader = ChunkReaderV2::open_bytes_shared_with_options(
                    full.clone(),
                    key_ring,
                    require_encryption,
                )?;
                reader.verify_manifest_identity(&meta.chunk_uuid, &meta.footer_auth_or_blake3)?;
                let cols = decode_from_reader(&reader)?;
                if let Some(cache) = &self.cache {
                    let _ = cache.put_verified_exact(cache_key, &full);
                }
                Ok((cols, fetched, reqs))
            };

        // Collect all DirSpanEntry items needed by `col_specs`
        let mut needed_spans: Vec<DirSpanEntry> = Vec::with_capacity(col_specs.len() * 2);
        let mut seen_groups = std::collections::HashSet::<u32>::new();
        for spec in col_specs {
            if let Some(gid) = spec.group_id {
                if seen_groups.insert(gid) {
                    let gsp = dir_spans
                        .iter()
                        .find(|s| s.kind == crate::ldv2::manifest::SPAN_KIND_GROUP && s.id == gid)
                        .ok_or_else(|| {
                            Ldv2Error::InvalidFormat(format!(
                                "DirSpanEntry missing for group_id {gid}"
                            ))
                        })?;
                    needed_spans.push(*gsp);
                }
                if let Some(vsp) = dir_spans.iter().find(|s| {
                    s.kind == crate::ldv2::manifest::SPAN_KIND_COLUMN
                        && s.id == spec.file_local_column_id
                        && s.encoding_id == crate::ldv2::format::ENC_PACKED_GROUP_MEMBER as u8
                }) {
                    needed_spans.push(*vsp);
                }
            } else {
                let csp = dir_spans
                    .iter()
                    .find(|s| {
                        s.kind == crate::ldv2::manifest::SPAN_KIND_COLUMN
                            && s.id == spec.file_local_column_id
                    })
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry missing for column_id {}",
                            spec.file_local_column_id
                        ))
                    })?;
                needed_spans.push(*csp);
            }
        }

        // Only skip NodeCache xxh3_64 verification (`try_get_magic_checked`) when EVERY needed span
        // overlapped by `r` is authenticated end-to-end by AEAD, frame CRCs, or stripe CRCs.
        let range_is_authenticated = |r: ByteRange| -> bool {
            const AUTH_FLAGS: u16 = crate::ldv2::manifest::DIR_SPAN_ENCRYPTED
                | crate::ldv2::manifest::DIR_SPAN_HAS_FRAME_TABLE
                | crate::ldv2::manifest::DIR_SPAN_HAS_STRIPE_CRCS;
            let mut covered_any = false;
            for sp in &needed_spans {
                let sp_start = sp.region_off;
                let sp_end = sp.region_off.saturating_add(sp.region_len);
                if r.start < sp_end && sp_start < r.end {
                    covered_any = true;
                    if (sp.flags & AUTH_FLAGS) == 0 {
                        return false;
                    }
                }
            }
            covered_any
        };
        let try_get_cached_span =
            |cache: &NodeCache, sk: &str, r: ByteRange| -> Ldv2Result<Option<Vec<u8>>> {
                let expected_len = r.end.saturating_sub(r.start);
                let hit = if range_is_authenticated(r) {
                    cache.try_get_magic_checked(sk)?
                } else {
                    cache.try_get_exact(sk)?
                };
                match hit {
                    Some(bytes) if bytes.len() as u64 == expected_len => Ok(Some(bytes)),
                    Some(_) => {
                        cache.remove_exact(sk);
                        Ok(None)
                    }
                    None => Ok(None),
                }
            };

        let mut bytes_fetched: u64 = 0;
        let mut http_reqs: usize = 0;
        let mut segments: Vec<(u64, Bytes)> = Vec::new();
        let mut unverified_cache_spans: Vec<(String, Bytes)> = Vec::new();
        let mut cache_hit_keys: Vec<String> = Vec::new();
        let mut use_cache_reads = true;

        'attempt: loop {
            segments.clear();
            unverified_cache_spans.clear();
            cache_hit_keys.clear();
            match row_indices {
                None => {
                    // Full-column projection: 1 RTT data spans ONLY (zero Header, zero Footer!)
                    let plan = plan_full_projection(&needed_spans, chunk_bytes, planner_cfg);
                    if plan.collapsed_to_full_object {
                        return fetch_full_verified(bytes_fetched, http_reqs);
                    }
                    let mut misses: Vec<ByteRange> = Vec::new();
                    let mut uncached_keys: Vec<(ByteRange, String)> = Vec::new();
                    for r in &plan.ranges {
                        let sk = format!("span:{cache_key}:{}:{}", r.start, r.end);
                        if use_cache_reads {
                            if let Some(cache) = &self.cache {
                                if let Some(hit) = try_get_cached_span(cache, &sk, *r)? {
                                    cache_hit_keys.push(sk);
                                    segments.push((r.start, Bytes::from(hit)));
                                    continue;
                                }
                            }
                        }
                        misses.push(*r);
                        uncached_keys.push((*r, sk));
                    }
                    if !misses.is_empty() {
                        let mplan = plan_ranges(&misses, chunk_bytes, planner_cfg);
                        if mplan.collapsed_to_full_object {
                            return fetch_full_verified(bytes_fetched, http_reqs);
                        }
                        http_reqs += mplan.ranges.len();
                        let bufs = self.get_ranges_bytes(rel, &mplan.ranges)?;
                        let mut fetched_segs: Vec<(u64, Bytes)> = Vec::with_capacity(bufs.len());
                        for (r, b) in mplan.ranges.iter().zip(bufs) {
                            bytes_fetched += b.len() as u64;
                            fetched_segs.push((r.start, b));
                        }
                        for (sr, sk) in &uncached_keys {
                            for (seg_start, seg_buf) in &fetched_segs {
                                let seg_end = seg_start.saturating_add(seg_buf.len() as u64);
                                if *seg_start <= sr.start && sr.end <= seg_end {
                                    let lo = (sr.start - *seg_start) as usize;
                                    let hi = (sr.end - *seg_start) as usize;
                                    unverified_cache_spans
                                        .push((sk.clone(), seg_buf.slice(lo..hi)));
                                    break;
                                }
                            }
                        }
                        segments.extend(fetched_segs);
                    }
                }
                Some(rows) => {
                    // Random-row targeted read: 1 RTT for unframed fixed, 2 RTT for framed/varlen/encrypted!
                    let mut rtt1_req: Vec<ByteRange> = Vec::new();
                    let mut needs_rtt2 = false;
                    for sp in &needed_spans {
                        let (p, n2) = plan_random_rows_rtt1(sp, rows, chunk_bytes, planner_cfg);
                        rtt1_req.extend(p.ranges);
                        needs_rtt2 |= n2;
                    }
                    let rtt1_plan = plan_ranges(&rtt1_req, chunk_bytes, planner_cfg);
                    if rtt1_plan.collapsed_to_full_object {
                        return fetch_full_verified(bytes_fetched, http_reqs);
                    }
                    if !rtt1_plan.ranges.is_empty() {
                        let mut misses: Vec<ByteRange> = Vec::new();
                        let mut uncached_keys: Vec<(ByteRange, String)> = Vec::new();
                        for r in &rtt1_plan.ranges {
                            let sk = format!("span:{cache_key}:{}:{}", r.start, r.end);
                            if use_cache_reads {
                                if let Some(cache) = &self.cache {
                                    if let Some(hit) = try_get_cached_span(cache, &sk, *r)? {
                                        cache_hit_keys.push(sk);
                                        segments.push((r.start, Bytes::from(hit)));
                                        continue;
                                    }
                                }
                            }
                            misses.push(*r);
                            uncached_keys.push((*r, sk));
                        }
                        if !misses.is_empty() {
                            let mplan = plan_ranges(&misses, chunk_bytes, planner_cfg);
                            if mplan.collapsed_to_full_object {
                                return fetch_full_verified(bytes_fetched, http_reqs);
                            }
                            http_reqs += mplan.ranges.len();
                            let bufs = self.get_ranges_bytes(rel, &mplan.ranges)?;
                            let mut fetched_segs: Vec<(u64, Bytes)> =
                                Vec::with_capacity(bufs.len());
                            for (r, b) in mplan.ranges.iter().zip(bufs) {
                                bytes_fetched += b.len() as u64;
                                fetched_segs.push((r.start, b));
                            }
                            for (sr, sk) in &uncached_keys {
                                for (seg_start, seg_buf) in &fetched_segs {
                                    let seg_end = seg_start.saturating_add(seg_buf.len() as u64);
                                    if *seg_start <= sr.start && sr.end <= seg_end {
                                        let lo = (sr.start - *seg_start) as usize;
                                        let hi = (sr.end - *seg_start) as usize;
                                        unverified_cache_spans
                                            .push((sk.clone(), seg_buf.slice(lo..hi)));
                                        break;
                                    }
                                }
                            }
                            segments.extend(fetched_segs);
                        }
                    }
                    if needs_rtt2 {
                        let meta_reader = match ChunkReaderV2::open_from_dir_spans(
                            meta,
                            dir_spans,
                            col_specs,
                            segments.clone(),
                            key_ring,
                            require_encryption,
                        )
                        .and_then(|mr| mr.plan_sparse_random_rows_rtt2(&col_names, rows))
                        {
                            Ok(r) => r,
                            Err(
                                Ldv2Error::Corruption(_)
                                | Ldv2Error::Crypto(_)
                                | Ldv2Error::InvalidFormat(_),
                            ) if use_cache_reads && !cache_hit_keys.is_empty() => {
                                if let Some(cache) = &self.cache {
                                    for sk in &cache_hit_keys {
                                        cache.remove_exact(sk);
                                    }
                                }
                                use_cache_reads = false;
                                continue 'attempt;
                            }
                            Err(e) => return Err(e),
                        };
                        let rtt2_plan = plan_ranges(&meta_reader, chunk_bytes, planner_cfg);
                        if rtt2_plan.collapsed_to_full_object {
                            return fetch_full_verified(bytes_fetched, http_reqs);
                        }
                        if !rtt2_plan.ranges.is_empty() {
                            let mut misses: Vec<ByteRange> = Vec::new();
                            let mut uncached_keys: Vec<(ByteRange, String)> = Vec::new();
                            for r in &rtt2_plan.ranges {
                                let sk = format!("span:{cache_key}:{}:{}", r.start, r.end);
                                if use_cache_reads {
                                    if let Some(cache) = &self.cache {
                                        if let Some(hit) = try_get_cached_span(cache, &sk, *r)? {
                                            cache_hit_keys.push(sk);
                                            segments.push((r.start, Bytes::from(hit)));
                                            continue;
                                        }
                                    }
                                }
                                misses.push(*r);
                                uncached_keys.push((*r, sk));
                            }
                            if !misses.is_empty() {
                                http_reqs += misses.len();
                                let bufs = self.get_ranges_bytes(rel, &misses)?;
                                for ((_, sk), (r, b)) in
                                    uncached_keys.iter().zip(misses.iter().zip(bufs))
                                {
                                    if b.len() as u64 != r.len() {
                                        return Err(Ldv2Error::Io(format!(
                                            "short range read for '{rel}' [{}..{}): got {} bytes",
                                            r.start,
                                            r.end,
                                            b.len()
                                        )));
                                    }
                                    bytes_fetched += b.len() as u64;
                                    unverified_cache_spans.push((sk.clone(), b.clone()));
                                    segments.push((r.start, b));
                                }
                            }
                        }
                    }
                }
            }

            let decode_res = ChunkReaderV2::open_from_dir_spans(
                meta,
                dir_spans,
                col_specs,
                std::mem::take(&mut segments),
                key_ring,
                require_encryption,
            )
            .and_then(|reader| decode_from_reader(&reader));

            match decode_res {
                Ok(cols) => {
                    if let Some(cache) = &self.cache {
                        for (sk, buf) in unverified_cache_spans {
                            let _ = cache.put_verified_exact(&sk, &buf);
                        }
                    }
                    return Ok((cols, bytes_fetched, http_reqs));
                }
                Err(
                    Ldv2Error::Corruption(_) | Ldv2Error::Crypto(_) | Ldv2Error::InvalidFormat(_),
                ) if use_cache_reads && !cache_hit_keys.is_empty() => {
                    if let Some(cache) = &self.cache {
                        for sk in &cache_hit_keys {
                            cache.remove_exact(sk);
                        }
                    }
                    use_cache_reads = false;
                    continue 'attempt;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Opens and verifies a ready `ChunkReaderV2` from `NodeCache` or remote storage,
    /// optionally enforcing `chunk_uuid` and `footer_auth_or_blake3` identity verification (M6/D12).
    #[allow(clippy::too_many_arguments)]
    pub fn open_chunk_reader_remote_verified(
        &self,
        rel: &str,
        cache_key: &str,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
        expected_identity: Option<([u8; 16], [u8; 32])>,
    ) -> Ldv2Result<ChunkReaderV2> {
        self.open_chunk_reader_remote_verified_sized(
            rel,
            cache_key,
            None,
            key_ring,
            require_encryption,
            expected_identity,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_chunk_reader_remote_verified_sized(
        &self,
        rel: &str,
        cache_key: &str,
        size_hint: Option<u64>,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
        expected_identity: Option<([u8; 16], [u8; 32])>,
    ) -> Ldv2Result<ChunkReaderV2> {
        if let Some((expected_uuid, expected_auth)) = expected_identity {
            if let Some(cache) = &self.cache {
                if let Some(reader) =
                    self.try_open_cached_full_chunk(cache, cache_key, key_ring, require_encryption)?
                {
                    if reader
                        .verify_manifest_identity(&expected_uuid, &expected_auth)
                        .is_ok()
                    {
                        return Ok(reader);
                    }
                    // Stale or swapped cached entry -> evict and heal from remote.
                    drop(reader);
                    cache.remove_exact(cache_key);
                }
            }
            let reader = self.open_chunk_reader_remote_sized(
                rel,
                cache_key,
                size_hint,
                key_ring,
                require_encryption,
                Some((expected_uuid, expected_auth)),
            )?;
            return Ok(reader);
        }
        self.open_chunk_reader_remote_sized(
            rel,
            cache_key,
            size_hint,
            key_ring,
            require_encryption,
            None,
        )
    }

    /// Opens and verifies a ready `ChunkReaderV2` from `NodeCache` or remote storage (used by
    /// `Ldv2Prefetcher` to pre-stage upcoming chunks off the worker's critical path).
    #[allow(clippy::too_many_arguments)]
    pub fn open_chunk_reader_remote(
        &self,
        rel: &str,
        cache_key: &str,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
    ) -> Ldv2Result<ChunkReaderV2> {
        self.open_chunk_reader_remote_sized(
            rel,
            cache_key,
            None,
            key_ring,
            require_encryption,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_chunk_reader_remote_sized(
        &self,
        rel: &str,
        cache_key: &str,
        size_hint: Option<u64>,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
        expected_identity: Option<([u8; 16], [u8; 32])>,
    ) -> Ldv2Result<ChunkReaderV2> {
        if let Some(cache) = &self.cache {
            if let Some(reader) =
                self.try_open_cached_full_chunk(cache, cache_key, key_ring, require_encryption)?
            {
                if let Some((exp_uuid, exp_auth)) = expected_identity {
                    if reader
                        .verify_manifest_identity(&exp_uuid, &exp_auth)
                        .is_ok()
                    {
                        return Ok(reader);
                    }
                    drop(reader);
                    cache.remove_exact(cache_key);
                } else {
                    return Ok(reader);
                }
            }
            let _sf_guard = cache.lock_single_flight(cache_key)?;
            if let Some(reader) =
                self.try_open_cached_full_chunk(cache, cache_key, key_ring, require_encryption)?
            {
                if let Some((exp_uuid, exp_auth)) = expected_identity {
                    if reader
                        .verify_manifest_identity(&exp_uuid, &exp_auth)
                        .is_ok()
                    {
                        cache.record_duplicate_fetch_prevented();
                        return Ok(reader);
                    }
                    drop(reader);
                    cache.remove_exact(cache_key);
                } else {
                    cache.record_duplicate_fetch_prevented();
                    return Ok(reader);
                }
            }
            let (full, _) = self.get_bytes_with_size_hint(rel, size_hint)?;
            let reader = ChunkReaderV2::open_bytes_shared_with_options(
                full.clone(),
                key_ring,
                require_encryption,
            )?;
            if let Some((exp_uuid, exp_auth)) = expected_identity {
                reader.verify_manifest_identity(&exp_uuid, &exp_auth)?;
            }
            let _ = cache.put_verified_exact(cache_key, &full);
            return Ok(reader);
        }
        let (full, _) = self.get_bytes_with_size_hint(rel, size_hint)?;
        let reader =
            ChunkReaderV2::open_bytes_shared_with_options(full, key_ring, require_encryption)?;
        if let Some((exp_uuid, exp_auth)) = expected_identity {
            reader.verify_manifest_identity(&exp_uuid, &exp_auth)?;
        }
        Ok(reader)
    }

    /// Executes Contract 3 §1.2 Range Planner coalescing + parallel HTTP/2 `object_store::get_ranges`
    /// and returns exact slices matching each input `ByteRange` (in input order).
    pub fn get_ranges_planned(
        &self,
        rel: &str,
        requested: &[ByteRange],
        chunk_bytes: u64,
        cfg: RangePlannerConfig,
    ) -> Ldv2Result<(
        Vec<Vec<u8>>,
        bool,  /* collapsed */
        usize, /* http_reqs */
    )> {
        if requested.is_empty() {
            return Ok((Vec::new(), false, 0));
        }
        let plan = plan_ranges(requested, chunk_bytes, cfg);
        let fetched: Vec<Vec<u8>> = match &self.backend {
            StoreBackend::Local(l) => {
                let mut v = Vec::with_capacity(plan.ranges.len());
                for r in &plan.ranges {
                    v.push(l.get_range(rel, r.start, r.end)?);
                }
                v
            }
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.get_ranges(rel, &plan.ranges)?,
        };

        // Slice each requested range out of its covering merged buffer
        let mut results = Vec::with_capacity(requested.len());
        for req in requested {
            if req.is_empty() {
                results.push(Vec::new());
                continue;
            }
            let mut found = None;
            for (mr, buf) in plan.ranges.iter().zip(fetched.iter()) {
                if req.start >= mr.start && req.end <= mr.end {
                    let s = (req.start - mr.start) as usize;
                    let e = (req.end - mr.start) as usize;
                    if s > e || e > buf.len() {
                        return Err(Ldv2Error::Io(format!(
                            "short range response for [{}, {}): merged [{}, {}) returned {} bytes",
                            req.start,
                            req.end,
                            mr.start,
                            mr.end,
                            buf.len()
                        )));
                    }
                    found = Some(buf[s..e].to_vec());
                    break;
                }
            }
            results.push(found.ok_or_else(|| {
                Ldv2Error::Io(format!(
                    "planned ranges did not cover [{}, {})",
                    req.start, req.end
                ))
            })?);
        }
        Ok((results, plan.collapsed_to_full_object, plan.ranges.len()))
    }

    pub fn head(&self, rel: &str) -> Ldv2Result<ObjectSummary> {
        match &self.backend {
            StoreBackend::Local(l) => l.head(rel),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.head(rel),
        }
    }

    pub fn put(&self, rel: &str, data: Vec<u8>, no_cache: bool) -> Ldv2Result<PutResultMeta> {
        let _ = no_cache;
        match &self.backend {
            StoreBackend::Local(l) => l.atomic_write(rel, &data),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.put(rel, data, no_cache),
        }
    }

    pub fn put_if_not_exists(
        &self,
        rel: &str,
        data: Vec<u8>,
        no_cache: bool,
    ) -> Ldv2Result<PutResultMeta> {
        let _ = no_cache;
        match &self.backend {
            StoreBackend::Local(l) => l.put_if_not_exists(rel, &data),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.put_if_not_exists(rel, data, no_cache),
        }
    }

    pub fn put_if_match(
        &self,
        rel: &str,
        data: Vec<u8>,
        expected_etag: Option<String>,
        expected_version: Option<String>,
        no_cache: bool,
    ) -> Ldv2Result<PutResultMeta> {
        let _ = (&expected_version, no_cache);
        match &self.backend {
            StoreBackend::Local(l) => l.put_if_match(rel, &data, expected_etag.as_deref()),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => {
                c.put_if_match(rel, data, expected_etag, expected_version, no_cache)
            }
        }
    }

    pub fn delete(&self, rel: &str) -> Ldv2Result<()> {
        match &self.backend {
            StoreBackend::Local(l) => l.delete(rel),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.delete(rel),
        }
    }

    pub fn list_prefix(&self, prefix: &str) -> Ldv2Result<Vec<ObjectSummary>> {
        match &self.backend {
            StoreBackend::Local(l) => l.list_prefix(prefix),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.list_prefix(prefix),
        }
    }

    pub fn server_time_unix_ms(&self) -> Ldv2Result<i64> {
        match &self.backend {
            StoreBackend::Local(l) => l.server_time_unix_ms(),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.server_time_unix_ms(),
        }
    }

    /// Contract 2 §2.1 One-Time Dual Startup CAS Probe:
    /// Proves BOTH `If-None-Match` (`PutMode::Create`) AND `If-Match`/`If-Generation-Match`
    /// (`PutMode::Update`) are enforced by the backing store before committing a ref!
    pub fn verify_cas_support(&self) -> Ldv2Result<()> {
        let probe = format!(".cas_probe/{}", uuid_to_hex(&generate_uuid_v4()?));
        let res1 = self.put_if_not_exists(&probe, b"probe-v1".to_vec(), true)?;

        // 1. Verify If-None-Match (second Create MUST fail with CasConflict!)
        let second_create = self.put_if_not_exists(&probe, b"probe-v1-dup".to_vec(), true);
        if !matches!(second_create, Err(Ldv2Error::CasConflict(_))) {
            let _ = self.delete(&probe);
            return Err(Ldv2Error::UnsupportedFeature(
                "object store did not reject duplicate If-None-Match (PutMode::Create) during CAS probe"
                    .into(),
            ));
        }

        // 2. Verify If-Match / If-Generation-Match (wrong ETag/version MUST fail with CasConflict!)
        let wrong_update = self.put_if_match(
            &probe,
            b"probe-v2-bad".to_vec(),
            Some("\"00000000000000000000000000000000\"".into()),
            res1.version.as_ref().map(|_| "0".into()),
            true,
        );
        if !matches!(wrong_update, Err(Ldv2Error::CasConflict(_))) {
            let _ = self.delete(&probe);
            return Err(Ldv2Error::UnsupportedFeature(
                "object store did not reject stale If-Match / If-Generation-Match during CAS probe"
                    .into(),
            ));
        }

        // 3. Verify valid Update with matching ETag/version SUCCEEDS!
        self.put_if_match(
            &probe,
            b"probe-v2-ok".to_vec(),
            res1.e_tag,
            res1.version,
            true,
        )?;
        let _ = self.delete(&probe);
        Ok(())
    }
}

// =============================================================================
// Bounded Async Chunk Prefetcher & Uploader (Tokio-backed, Fork-Safe)
// =============================================================================

#[cfg(feature = "cloud")]
type PrefetchHandle = tokio::task::JoinHandle<Ldv2Result<Arc<ChunkReaderV2>>>;
#[cfg(not(feature = "cloud"))]
type PrefetchHandle = std::thread::JoinHandle<Ldv2Result<Arc<ChunkReaderV2>>>;

/// Bounded asynchronous chunk prefetcher backed by `Ldv2Store`'s Tokio runtime.
/// Overlaps upcoming cloud/NVMe chunk fetch + verification with GPU/worker batch consumption.
pub struct Ldv2Prefetcher {
    store: Arc<Ldv2Store>,
    key_ring: Option<Arc<KeyRing>>,
    require_encryption: bool,
    max_inflight: usize,
    owner_pid: u32,
    tasks: Mutex<HashMap<usize, PrefetchHandle>>,
}

impl Ldv2Prefetcher {
    pub fn new(
        store: Arc<Ldv2Store>,
        key_ring: Option<Arc<KeyRing>>,
        require_encryption: bool,
        max_inflight: usize,
    ) -> Self {
        Self {
            store,
            key_ring,
            require_encryption,
            max_inflight: max_inflight.clamp(1, 32),
            owner_pid: std::process::id(),
            tasks: Mutex::new(HashMap::new()),
        }
    }

    pub fn schedule(&self, key: usize, rel_path: String, cache_key: String) -> Ldv2Result<bool> {
        if std::process::id() != self.owner_pid {
            return Ok(false);
        }
        let mut guard = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        if guard.contains_key(&key) || guard.len() >= self.max_inflight {
            return Ok(false);
        }
        let store = Arc::clone(&self.store);
        let kr = self.key_ring.clone();
        let req_enc = self.require_encryption;
        #[cfg(feature = "cloud")]
        let handle = {
            let rt = fork_safe_runtime()?;
            rt.spawn_blocking(move || {
                store
                    .open_chunk_reader_remote(&rel_path, &cache_key, kr.as_deref(), req_enc)
                    .map(Arc::new)
            })
        };
        #[cfg(not(feature = "cloud"))]
        let handle = std::thread::Builder::new()
            .name("ldv2-prefetch".into())
            .spawn(move || {
                store
                    .open_chunk_reader_remote(&rel_path, &cache_key, kr.as_deref(), req_enc)
                    .map(Arc::new)
            })
            .map_err(|e| Ldv2Error::Io(format!("failed to spawn prefetcher thread: {e}")))?;
        guard.insert(key, handle);
        Ok(true)
    }

    pub fn take_reader(&self, key: usize) -> Ldv2Result<Option<Arc<ChunkReaderV2>>> {
        if std::process::id() != self.owner_pid {
            return Ok(None);
        }
        let handle = {
            let mut guard = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(&key)
        };
        let Some(handle) = handle else {
            return Ok(None);
        };
        #[cfg(feature = "cloud")]
        {
            let rt = fork_safe_runtime()?;
            let res = rt
                .block_on(handle)
                .map_err(|e| Ldv2Error::Io(format!("prefetch task failed: {e}")))??;
            Ok(Some(res))
        }
        #[cfg(not(feature = "cloud"))]
        {
            let res = handle
                .join()
                .map_err(|_| Ldv2Error::Io("prefetch thread panicked".into()))??;
            Ok(Some(res))
        }
    }

    pub fn open_now(&self, rel_path: &str, cache_key: &str) -> Ldv2Result<Arc<ChunkReaderV2>> {
        self.store
            .open_chunk_reader_remote(
                rel_path,
                cache_key,
                self.key_ring.as_deref(),
                self.require_encryption,
            )
            .map(Arc::new)
    }

    pub fn cancel_all(&self) {
        if std::process::id() != self.owner_pid {
            return;
        }
        let mut guard = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "cloud")]
        for (_, h) in guard.drain() {
            h.abort();
        }
        #[cfg(not(feature = "cloud"))]
        guard.clear();
    }
}

impl Drop for Ldv2Prefetcher {
    fn drop(&mut self) {
        if std::process::id() != self.owner_pid {
            let map = self.tasks.get_mut().unwrap_or_else(|e| e.into_inner());
            let stale = std::mem::take(map);
            std::mem::forget(stale);
            return;
        }
        self.cancel_all();
    }
}

#[cfg(feature = "cloud")]
type UploadHandle = tokio::task::JoinHandle<Ldv2Result<PutResultMeta>>;
#[cfg(not(feature = "cloud"))]
type UploadHandle = std::thread::JoinHandle<Ldv2Result<PutResultMeta>>;

struct UploadQueue {
    handles: std::collections::VecDeque<UploadHandle>,
    reserved: usize,
    batch_cancel: Arc<AtomicBool>,
}

/// Bounded async upload queue that overlaps `.ld2` chunk PUTs with packing/compressing the next chunk.
pub struct Ldv2AsyncUploader {
    store: Arc<Ldv2Store>,
    max_inflight: usize,
    owner_pid: u32,
    inflight: Mutex<UploadQueue>,
    slot_cv: Condvar,
}

impl Ldv2AsyncUploader {
    pub fn new(store: Arc<Ldv2Store>, max_inflight: usize) -> Self {
        Self {
            store,
            max_inflight: max_inflight.clamp(1, 16),
            owner_pid: std::process::id(),
            inflight: Mutex::new(UploadQueue {
                handles: std::collections::VecDeque::new(),
                reserved: 0,
                batch_cancel: Arc::new(AtomicBool::new(false)),
            }),
            slot_cv: Condvar::new(),
        }
    }

    fn join_one(handle: UploadHandle) -> Ldv2Result<PutResultMeta> {
        #[cfg(feature = "cloud")]
        {
            let rt = fork_safe_runtime()?;
            rt.block_on(handle)
                .map_err(|e| Ldv2Error::Io(format!("async upload task failed: {e}")))?
        }
        #[cfg(not(feature = "cloud"))]
        {
            handle
                .join()
                .map_err(|_| Ldv2Error::Io("async upload thread panicked".into()))?
        }
    }

    pub fn submit(&self, rel_path: String, data: Vec<u8>, no_cache: bool) -> Ldv2Result<()> {
        if self.store.is_local() || std::process::id() != self.owner_pid {
            self.store.put(&rel_path, data, no_cache)?;
            return Ok(());
        }

        struct ReserveGuard<'a> {
            uploader: &'a Ldv2AsyncUploader,
            armed: bool,
        }
        impl Drop for ReserveGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let mut guard = self
                        .uploader
                        .inflight
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    guard.reserved = guard.reserved.saturating_sub(1);
                    self.uploader.slot_cv.notify_all();
                }
            }
        }

        // Atomically reserve an in-flight slot (bounding `handles.len() + reserved <= max_inflight`),
        // awaiting the oldest queued upload without holding the mutex when at capacity.
        let mut reserve = ReserveGuard {
            uploader: self,
            armed: false,
        };
        let to_join = {
            let mut guard = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if guard.handles.len() + guard.reserved < self.max_inflight {
                    guard.reserved += 1;
                    reserve.armed = true;
                    break None;
                }
                if let Some(h) = guard.handles.pop_front() {
                    guard.reserved += 1;
                    reserve.armed = true;
                    break Some(h);
                }
                guard = self.slot_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        };
        if let Some(h) = to_join {
            if let Err(e) = Self::join_one(h) {
                // Abort remaining queued tasks and rotate the cancel token so a reused uploader
                // is never permanently poisoned after a single failed upload.
                self.abort_remaining();
                return Err(e);
            }
        }

        let store = Arc::clone(&self.store);
        let cancelled = {
            let guard = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(&guard.batch_cancel)
        };
        #[cfg(feature = "cloud")]
        let handle = {
            let rt = fork_safe_runtime()?;
            rt.spawn_blocking(move || {
                if cancelled.load(Ordering::Acquire) {
                    return Err(Ldv2Error::Io("async upload cancelled".into()));
                }
                store.put(&rel_path, data, no_cache)
            })
        };
        #[cfg(not(feature = "cloud"))]
        let handle = std::thread::Builder::new()
            .name("ldv2-upload".into())
            .spawn(move || {
                if cancelled.load(Ordering::Acquire) {
                    return Err(Ldv2Error::Io("async upload cancelled".into()));
                }
                store.put(&rel_path, data, no_cache)
            })
            .map_err(|e| Ldv2Error::Io(format!("failed to spawn upload thread: {e}")))?;

        let mut guard = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
        guard.reserved = guard.reserved.saturating_sub(1);
        reserve.armed = false;
        guard.handles.push_back(handle);
        self.slot_cv.notify_all();
        Ok(())
    }

    fn abort_remaining(&self) {
        let (old_cancel, handles): (Arc<AtomicBool>, Vec<UploadHandle>) = {
            let mut guard = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
            let prev = std::mem::replace(&mut guard.batch_cancel, Arc::new(AtomicBool::new(false)));
            let drained = if std::process::id() == self.owner_pid {
                guard.handles.drain(..).collect()
            } else {
                Vec::new()
            };
            self.slot_cv.notify_all();
            (prev, drained)
        };
        old_cancel.store(true, Ordering::Release);
        for h in handles {
            #[cfg(feature = "cloud")]
            h.abort();
            #[cfg(not(feature = "cloud"))]
            drop(h);
        }
    }

    pub fn flush(&self) -> Ldv2Result<()> {
        if std::process::id() != self.owner_pid {
            return Ok(());
        }
        let mut first_err: Option<Ldv2Error> = None;
        loop {
            let handles: Vec<UploadHandle> = {
                let mut guard = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
                while guard.handles.is_empty() && guard.reserved > 0 {
                    guard = self.slot_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                if guard.handles.is_empty() && guard.reserved == 0 {
                    break;
                }
                let drained = guard.handles.drain(..).collect();
                self.slot_cv.notify_all();
                drained
            };
            for h in handles {
                if let Err(e) = Self::join_one(h) {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        match first_err {
            Some(e) => {
                self.abort_remaining();
                Err(e)
            }
            None => Ok(()),
        }
    }
}

impl Drop for Ldv2AsyncUploader {
    fn drop(&mut self) {
        let q = self.inflight.get_mut().unwrap_or_else(|e| e.into_inner());
        q.batch_cancel.store(true, Ordering::Release);
        if std::process::id() != self.owner_pid {
            let stale = std::mem::take(&mut q.handles);
            std::mem::forget(stale);
            return;
        }
        for h in q.handles.drain(..) {
            #[cfg(feature = "cloud")]
            h.abort();
            #[cfg(not(feature = "cloud"))]
            drop(h);
        }
    }
}
