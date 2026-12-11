//! Unified Rust-Native Object Store for LDV2 (`Ldv2Store`).
//!
//! Eliminates Python networking dependencies (`obstore`/`boto3`/`fsspec`) for LDV2 by embedding
//! Apache Arrow's `object_store` crate directly inside `litdata-rs`:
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
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::ldv2::cache::NodeCache;
use crate::ldv2::crypto::KeyRing;
use crate::ldv2::format::{
    generate_uuid_v4, uuid_to_hex, FileTrailer, Ldv2Error, Ldv2Result, FILE_HEADER_SIZE,
    FILE_TRAILER_SIZE, FOOTER_AUTH_TAG_SIZE,
};
use crate::ldv2::planner::{plan_ranges, ByteRange, RangePlannerConfig};
use crate::ldv2::reader::{ChunkReaderV2, DecodedColumn};

#[cfg(feature = "cloud")]
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "cloud")]
use bytes::Bytes;
#[cfg(feature = "cloud")]
use futures::TryStreamExt;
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
    Attribute, AttributeValue, Attributes, Error as OsError, ObjectStore, ObjectStoreScheme,
    PutMode, PutOptions, PutPayload, UpdateVersion,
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
fn fork_safe_runtime() -> Ldv2Result<&'static tokio::runtime::Runtime> {
    static RT_STATE: Mutex<Option<(u32, &'static tokio::runtime::Runtime)>> = Mutex::new(None);
    let pid = std::process::id();
    let mut guard = RT_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((owner_pid, rt)) = *guard {
        if owner_pid == pid {
            return Ok(rt);
        }
        // Forked child! Deliberately DO NOT drop the parent's dead Tokio runtime
        // (dropping it in a forked child would deadlock waiting on dead threads).
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_name("ldv2-io")
        .enable_all()
        .build()
        .map_err(|e| Ldv2Error::Io(format!("failed to create Tokio runtime: {e}")))?;
    let leaked: &'static tokio::runtime::Runtime = Box::leak(Box::new(rt));
    *guard = Some((pid, leaked));
    Ok(leaked)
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
        if !self.root.exists() {
            return Ok(());
        }
        let canon_root = fs::canonicalize(&self.root)?;
        let mut probe = target.to_path_buf();
        while !probe.exists() {
            if !probe.pop() {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "store path '{}' escapes repository root",
                    target.display()
                )));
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
        if clean
            .split('/')
            .any(|p| p.is_empty() || p == "." || p == "..")
        {
            return Err(Ldv2Error::InvalidArgument(format!(
                "invalid relative store path: {rel:?}"
            )));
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

    fn lock_commit(&self) -> Ldv2Result<File> {
        self.require_safe_write_fs()?;
        fs::create_dir_all(&self.root)?;
        let lock_path = self.root.join(".commit.lock");
        let f = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)?;
        f.lock()
            .map_err(|e| Ldv2Error::Io(format!("lock(.commit.lock) failed: {e}")))?;
        Ok(f)
    }

    fn fsync_dir(dir: &Path) -> Ldv2Result<()> {
        if let Ok(d) = File::open(dir) {
            let _ = d.sync_all();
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
        let mtime_dur = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .unwrap_or_default();
        let mtime_ms = mtime_dur.as_millis() as i64;
        const SHA256_ETAG_MAX_BYTES: u64 = 1024 * 1024;
        let etag = if meta.len() <= SHA256_ETAG_MAX_BYTES {
            match known_bytes {
                Some(b) => Some(Self::compute_etag(b)),
                None => fs::read(path).ok().map(|b| Self::compute_etag(&b)),
            }
        } else {
            Some(Self::stat_etag(&meta, mtime_dur))
        };
        Ok(ObjectSummary {
            path: rel.trim_start_matches('/').to_string(),
            size: meta.len(),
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

    fn atomic_write(&self, rel: &str, data: &[u8]) -> Ldv2Result<PutResultMeta> {
        self.require_safe_write_fs()?;
        let dest = self.resolve(rel)?;
        let parent = dest.parent().unwrap_or(&self.root);
        fs::create_dir_all(parent)?;
        self.verify_containment(&dest)?;
        check_local_fs_safety(parent, self.allow_unsafe_local_fs)?;

        // Stage inside refs/.tmp/ for ref writes (Contract 2 §2.1), or sibling .tmp.<pid>.<nonce>
        let nonce = uuid_to_hex(&generate_uuid_v4()?);
        let tmp = if rel.trim_start_matches('/').starts_with("refs/") {
            let tmp_dir = self.root.join("refs").join(".tmp");
            fs::create_dir_all(&tmp_dir)?;
            tmp_dir.join(format!("ref.{}.{nonce}", std::process::id()))
        } else {
            parent.join(format!(".tmp.{}.{nonce}", std::process::id()))
        };

        let write_res: Ldv2Result<()> = (|| {
            let mut f = File::create(&tmp)?;
            f.write_all(data)?;
            f.sync_all()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        let rename_res = {
            #[cfg(windows)]
            {
                let mut last_err = None;
                let mut ok = false;
                for attempt in 0..8u32 {
                    match fs::rename(&tmp, &dest) {
                        Ok(()) => {
                            ok = true;
                            break;
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                            last_err = Some(e);
                            std::thread::sleep(std::time::Duration::from_millis(
                                10 * (attempt as u64 + 1),
                            ));
                        }
                        Err(e) => {
                            last_err = Some(e);
                            break;
                        }
                    }
                }
                if ok {
                    Ok(())
                } else {
                    Err(last_err.unwrap_or_else(|| std::io::Error::other("rename failed")))
                }
            }
            #[cfg(not(windows))]
            {
                fs::rename(&tmp, &dest)
            }
        };
        if let Err(e) = rename_res {
            let _ = fs::remove_file(&tmp);
            return Err(e.into());
        }
        Self::fsync_dir(parent)?;
        let etag = if data.len() <= 1024 * 1024 {
            Some(Self::compute_etag(data))
        } else {
            Self::file_summary(rel, &dest, None)?.e_tag
        };
        Ok(PutResultMeta {
            e_tag: etag,
            version: None,
        })
    }

    fn get(&self, rel: &str) -> Ldv2Result<GetResultBytes> {
        let path = self.resolve(rel)?;
        let data = fs::read(&path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                Ldv2Error::NotFound(rel.to_string())
            } else {
                Ldv2Error::Io(e.to_string())
            }
        })?;
        let known = if data.len() <= 1024 * 1024 {
            Some(data.as_slice())
        } else {
            None
        };
        let meta = Self::file_summary(rel, &path, known)?;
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
        self.atomic_write(rel, data)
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
        self.atomic_write(rel, data)
    }

    fn delete(&self, rel: &str) -> Ldv2Result<()> {
        let _lock = self.lock_commit()?;
        let path = self.resolve(rel)?;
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
        let trimmed_check = clean_prefix.trim_end_matches('/');
        if !trimmed_check.is_empty() {
            Self::validate_rel_path(trimmed_check, false)?;
        }
        let search_root = if clean_prefix.is_empty() {
            self.root.clone()
        } else if clean_prefix.ends_with('/') {
            // Trailing slash names a directory prefix strictly: if the directory does not
            // exist, return immediately in O(1) instead of falling back to parent / repo root.
            let p = self.root.join(trimmed_check);
            if !p.is_dir() {
                return Ok(Vec::new());
            }
            p
        } else {
            let p = self.root.join(clean_prefix);
            if p.is_dir() {
                p
            } else {
                p.parent().unwrap_or(&self.root).to_path_buf()
            }
        };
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
                let path = ent.path();
                let name = ent.file_name();
                let name_s = name.to_string_lossy();
                // Skip internal staging / lock artifacts
                if name_s == ".commit.lock" || name_s == ".tmp" || name_s.starts_with(".tmp.") {
                    continue;
                }
                let Ok(rel_p) = path.strip_prefix(&self.root) else {
                    continue;
                };
                let rel_s = rel_p.to_string_lossy().replace('\\', "/");
                if path.is_dir() {
                    let rel_dir = format!("{rel_s}/");
                    if clean_prefix.is_empty()
                        || rel_dir.starts_with(clean_prefix)
                        || clean_prefix.starts_with(&rel_dir)
                    {
                        stack.push(path);
                    }
                } else if path.is_file() && rel_s.starts_with(clean_prefix) {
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
struct CloudObjectStore {
    normalized_uri: String,
    opts: HashMap<String, String>,
    base_prefix: String,
    client: Mutex<Option<(u32, Arc<dyn ObjectStore>)>>,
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
        let mut guard = self.client.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((owner_pid, store)) = guard.as_ref() {
            if *owner_pid == pid {
                return Ok(Arc::clone(store));
            }
        }
        // Forked child: leak the inherited parent HTTP pool rather than dropping dead Tokio tasks.
        if let Some((_, stale)) = guard.take() {
            std::mem::forget(stale);
        }
        let (fresh, _) = Self::build_client(&self.normalized_uri, &self.opts)?;
        *guard = Some((pid, Arc::clone(&fresh)));
        Ok(fresh)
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
            if !opts.contains_key("endpoint") && !opts.contains_key("aws_endpoint") {
                if let Ok(ep) = std::env::var("R2_ENDPOINT_URL").map(|s| s.trim().to_string()) {
                    if !ep.is_empty() {
                        opts.insert("endpoint".into(), ep);
                    }
                } else if let Ok(acc) =
                    std::env::var("CLOUDFLARE_ACCOUNT_ID").map(|s| s.trim().to_string())
                {
                    if !acc.is_empty() {
                        opts.insert(
                            "endpoint".into(),
                            format!("https://{acc}.r2.cloudflarestorage.com"),
                        );
                    }
                }
            }
            if opts
                .get("endpoint")
                .or_else(|| opts.get("aws_endpoint"))
                .is_some_and(|e| e.starts_with("http://"))
            {
                opts.entry("allow_http".into())
                    .or_insert_with(|| "true".into());
            }
            if !opts.contains_key("aws_access_key_id") {
                if let Ok(k) = std::env::var("R2_ACCESS_KEY_ID").map(|s| s.trim().to_string()) {
                    if !k.is_empty() {
                        opts.insert("aws_access_key_id".into(), k);
                    }
                }
            }
            if !opts.contains_key("aws_secret_access_key") {
                if let Ok(s) = std::env::var("R2_SECRET_ACCESS_KEY").map(|s| s.trim().to_string()) {
                    if !s.is_empty() {
                        opts.insert("aws_secret_access_key".into(), s);
                    }
                }
            }
            // R2 natively supports S3 conditional PutObject (`If-None-Match` / `If-Match`)
            opts.entry("aws_conditional_put".into())
                .or_insert_with(|| "etag".into());
        } else if normalized_uri.starts_with("s3://") {
            // Forward standard & Lightning Studio S3/R2 endpoint env vars when not explicitly passed.
            if !opts.contains_key("endpoint") && !opts.contains_key("aws_endpoint") {
                if let Ok(ep) = std::env::var("S3_ENDPOINT")
                    .or_else(|_| std::env::var("AWS_ENDPOINT_URL_S3"))
                    .or_else(|_| std::env::var("AWS_ENDPOINT_URL"))
                {
                    let ep = ep.trim().to_string();
                    if !ep.is_empty() {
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
            }
            if !opts.contains_key("region") && !opts.contains_key("aws_region") {
                if let Ok(reg) =
                    std::env::var("AWS_REGION").or_else(|_| std::env::var("AWS_DEFAULT_REGION"))
                {
                    let reg = reg.trim().to_string();
                    if !reg.is_empty() {
                        opts.insert("region".into(), reg);
                    }
                } else if opts
                    .get("endpoint")
                    .or_else(|| opts.get("aws_endpoint"))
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
        Ok(Self {
            normalized_uri,
            opts,
            base_prefix,
            client: Mutex::new(Some((std::process::id(), store))),
        })
    }

    fn full_path(&self, rel: &str) -> Ldv2Result<ObjPath> {
        let clean = rel.trim_start_matches('/');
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

    fn get(&self, rel: &str) -> Ldv2Result<GetResultBytes> {
        let path = self.full_path(rel)?;
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        rt.block_on(async move {
            let res = store.get(&path).await.map_err(Self::map_err)?;
            let meta = self.meta_to_summary(&res.meta);
            let bytes = res.bytes().await.map_err(Self::map_err)?;
            Ok(GetResultBytes {
                data: bytes.to_vec(),
                meta,
            })
        })
    }

    fn get_range(&self, rel: &str, start: u64, end: u64) -> Ldv2Result<Vec<u8>> {
        if end <= start {
            return Ok(Vec::new());
        }
        let path = self.full_path(rel)?;
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        rt.block_on(async move {
            let bytes = store
                .get_range(&path, (start as usize)..(end as usize))
                .await
                .map_err(Self::map_err)?;
            Ok(bytes.to_vec())
        })
    }

    fn get_ranges(&self, rel: &str, ranges: &[ByteRange]) -> Ldv2Result<Vec<Vec<u8>>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let path = self.full_path(rel)?;
        let std_ranges: Vec<std::ops::Range<usize>> = ranges
            .iter()
            .map(|r| (r.start as usize)..(r.end as usize))
            .collect();
        let rt = fork_safe_runtime()?;
        let store = self.store_for_pid()?;
        rt.block_on(async move {
            let res = store
                .get_ranges(&path, &std_ranges)
                .await
                .map_err(Self::map_err)?;
            Ok(res.into_iter().map(|b| b.to_vec()).collect())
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
        let clean_prefix = prefix.trim_start_matches('/');
        // `object_store::path::Path` matches `/`-delimited directory segments only; when the caller
        // passes a partial filename prefix such as `"gc/tombstone-"`, list its parent directory
        // prefix (`"gc/"`) and filter client-side by `s.path.starts_with(clean_prefix)`.
        let list_dir = if clean_prefix.is_empty() || clean_prefix.ends_with('/') {
            clean_prefix
        } else {
            match clean_prefix.rfind('/') {
                Some(idx) => &clean_prefix[..=idx],
                None => "",
            }
        };
        let path = self.full_path(list_dir)?;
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

    /// Reads authoritative bucket server clock by writing & deleting a tiny probe object
    /// and inspecting its server-assigned `ObjectMeta.last_modified` (zero host clock skew!).
    fn server_time_unix_ms(&self) -> Ldv2Result<i64> {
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
    hdr_bytes: Vec<u8>,
    tail_off: u64,
    tail_bytes: Vec<u8>,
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
                return Err(Ldv2Error::UnsupportedFeature(
                    "litdata-rs built without 'cloud' feature (object_store)".into(),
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

    pub fn get_range(&self, rel: &str, start: u64, end: u64) -> Ldv2Result<Vec<u8>> {
        match &self.backend {
            StoreBackend::Local(l) => l.get_range(rel, start, end),
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.get_range(rel, start, end),
        }
    }

    fn get_ranges_raw(&self, rel: &str, ranges: &[ByteRange]) -> Ldv2Result<Vec<Vec<u8>>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        match &self.backend {
            StoreBackend::Local(l) => {
                let mut v = Vec::with_capacity(ranges.len());
                for r in ranges {
                    v.push(l.get_range(rel, r.start, r.end)?);
                }
                Ok(v)
            }
            #[cfg(feature = "cloud")]
            StoreBackend::Cloud(c) => c.get_ranges(rel, ranges),
        }
    }

    fn fetch_header_and_tail(
        &self,
        rel: &str,
        tail_start: u64,
        chunk_bytes: u64,
    ) -> Ldv2Result<HeaderTailFetch> {
        let bufs = self.get_ranges_raw(
            rel,
            &[
                ByteRange::new(0, FILE_HEADER_SIZE as u64),
                ByteRange::new(tail_start, chunk_bytes),
            ],
        )?;
        let bytes_fetched = (bufs[0].len() + bufs[1].len()) as u64;
        Ok(HeaderTailFetch {
            hdr_bytes: bufs[0].clone(),
            tail_off: tail_start,
            tail_bytes: bufs[1].clone(),
            bytes_fetched,
            http_reqs: 2,
        })
    }

    /// Contract 3 §1.2 Range-Planned Remote Column Projection:
    /// - Hits NVMe `NodeCache` with 0 HTTP requests if the full chunk is already cached.
    /// - For chunks above the small-chunk threshold, fetches only the 64B header + tail footer
    ///   (1 coalesced HTTP/2 call), plans exact column byte ranges via `plan_ranges`, and:
    ///   - if requested columns cover `< 70%` of the chunk, fetches ONLY the needed column byte
    ///     ranges over parallel HTTP/2 `Range:` GETs (skipping unused columns completely!);
    ///   - if `>= 70%`, collapses to 1 full-chunk GET (populating `NodeCache` if configured).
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
        let resolve_col_index = |reader: &ChunkReaderV2, i: usize, flid: usize| -> Option<usize> {
            if let Ok(cid) = u32::try_from(flid) {
                if let Some(&idx) = reader.id_to_index.get(&cid) {
                    return Some(idx);
                }
            }
            fallback_names
                .get(i)
                .and_then(|name| reader.name_to_index.get(name).copied())
        };
        let decode_from_reader = |reader: &ChunkReaderV2| -> Ldv2Result<Vec<DecodedColumn>> {
            let names: Vec<&str> = col_flids
                .iter()
                .enumerate()
                .map(|(i, &flid)| {
                    if let Some(idx) = resolve_col_index(reader, i, flid) {
                        reader.column_names[idx].as_str()
                    } else {
                        fallback_names.get(i).map(|s| s.as_str()).unwrap_or("")
                    }
                })
                .collect();
            match row_indices {
                Some(rows) => reader.take_columns_rows(&names, rows),
                None => reader.read_columns(&names),
            }
        };

        // 1. Fast NVMe NodeCache full-chunk hit -> ZERO HTTP requests!
        if let Some(cache) = &self.cache {
            if let Some(full) = cache.try_get_exact(cache_key)? {
                let reader =
                    ChunkReaderV2::open_bytes_with_options(full, key_ring, require_encryption)?;
                let cols = decode_from_reader(&reader)?;
                return Ok((cols, 0, 0));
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

        // 2. Small chunks or caller requesting all columns: single full-chunk GET.
        // Validate chunk integrity / AEAD / require_encryption BEFORE caching in NodeCache!
        if chunk_bytes <= small_threshold || col_flids.is_empty() {
            let (full, from_cache) = match &self.cache {
                Some(cache) => match cache.try_get_exact(cache_key)? {
                    Some(hit) => (hit, true),
                    None => (self.get(rel)?.data, false),
                },
                None => (self.get(rel)?.data, false),
            };
            let fetched = if from_cache { 0 } else { full.len() as u64 };
            let reqs = usize::from(!from_cache);
            let reader =
                ChunkReaderV2::open_bytes_with_options(full.clone(), key_ring, require_encryption)?;
            let cols = decode_from_reader(&reader)?;
            if !from_cache {
                if let Some(cache) = &self.cache {
                    let _ = cache.put_verified_exact(cache_key, &full);
                }
            }
            return Ok((cols, fetched, reqs));
        }

        // 3. Fetch 64B FileHeader + <=8 KiB tail (typical LDV2 footer is ~1-2 KiB; larger footers fetch remainder).
        const TAIL_PROBE: u64 = 8 * 1024;
        const MAX_FOOTER_BYTES: u64 = 64 * 1024 * 1024;
        let tail_start = chunk_bytes.saturating_sub(TAIL_PROBE);
        let hdr_cache_key = format!("hdr:{cache_key}");
        let mut bytes_fetched: u64 = 0;
        let mut http_reqs: usize = 0;

        let cached_hdr = match &self.cache {
            Some(cache) => cache.try_get_exact(&hdr_cache_key)?,
            None => None,
        };
        let (hdr_bytes, mut tail_off, mut tail_bytes) = match cached_hdr {
            Some(packed) if packed.len() >= FILE_HEADER_SIZE + 8 => {
                let h = packed[..FILE_HEADER_SIZE].to_vec();
                let t_off = u64::from_le_bytes(
                    packed[FILE_HEADER_SIZE..FILE_HEADER_SIZE + 8]
                        .try_into()
                        .unwrap(),
                );
                let t_buf = packed[FILE_HEADER_SIZE + 8..].to_vec();
                (h, t_off, t_buf)
            }
            _ => {
                let fetched = self.fetch_header_and_tail(rel, tail_start, chunk_bytes)?;
                bytes_fetched += fetched.bytes_fetched;
                http_reqs += fetched.http_reqs;
                (fetched.hdr_bytes, fetched.tail_off, fetched.tail_bytes)
            }
        };

        if hdr_bytes.len() != FILE_HEADER_SIZE {
            return Err(Ldv2Error::InvalidFormat(format!(
                "short chunk header: got {} bytes, expected {FILE_HEADER_SIZE}",
                hdr_bytes.len()
            )));
        }

        // Ensure complete footer is inside `tail_bytes` (only triggers when footer > TAIL_PROBE).
        if tail_bytes.len() >= FILE_TRAILER_SIZE {
            let trailer =
                FileTrailer::from_le_bytes(&tail_bytes[tail_bytes.len() - FILE_TRAILER_SIZE..])?;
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
                    Ldv2Error::InvalidFormat("chunk trailer footer_len exceeds chunk_bytes".into())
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
                let mut combined = Vec::with_capacity(extra.len() + tail_bytes.len());
                combined.extend_from_slice(&extra);
                combined.extend_from_slice(&tail_bytes);
                tail_off = needed_footer_off;
                tail_bytes = combined;
            }
        }

        // Validate FileHeader + FileTrailer + Footer CRC32C / HMAC-SHA256 + require_encryption
        // BEFORE persisting `hdr:{cache_key}` in NodeCache (prevents remote cache poisoning!).
        let header_reader = ChunkReaderV2::open_sparse_with_options(
            chunk_bytes,
            vec![(0, hdr_bytes.clone()), (tail_off, tail_bytes.clone())],
            key_ring,
            require_encryption,
        )?;

        if bytes_fetched > 0 {
            if let Some(cache) = &self.cache {
                let mut packed = Vec::with_capacity(FILE_HEADER_SIZE + 8 + tail_bytes.len());
                packed.extend_from_slice(&hdr_bytes);
                packed.extend_from_slice(&tail_off.to_le_bytes());
                packed.extend_from_slice(&tail_bytes);
                let _ = cache.put_verified_exact(&hdr_cache_key, &packed);
            }
        }

        // Resolve requested column indices against the parsed footer schema by column_id (flid) or name.
        let mut resolved_indices = Vec::with_capacity(col_flids.len());
        for (i, &flid) in col_flids.iter().enumerate() {
            if let Some(idx) = resolve_col_index(&header_reader, i, flid) {
                resolved_indices.push(idx);
            }
        }

        let needed_ranges = header_reader.column_byte_ranges(&resolved_indices)?;
        if needed_ranges.is_empty() {
            let cols = decode_from_reader(&header_reader)?;
            return Ok((cols, bytes_fetched, http_reqs));
        }

        let plan = plan_ranges(&needed_ranges, chunk_bytes, planner_cfg);
        if plan.collapsed_to_full_object {
            // Requested columns cover >= 70% of chunk -> single full-chunk GET; verify BEFORE caching.
            let (full, from_cache) = match &self.cache {
                Some(cache) => match cache.try_get_exact(cache_key)? {
                    Some(hit) => (hit, true),
                    None => (self.get(rel)?.data, false),
                },
                None => (self.get(rel)?.data, false),
            };
            if !from_cache {
                bytes_fetched += full.len() as u64;
                http_reqs += 1;
            }
            let reader =
                ChunkReaderV2::open_bytes_with_options(full.clone(), key_ring, require_encryption)?;
            let cols = decode_from_reader(&reader)?;
            if !from_cache {
                if let Some(cache) = &self.cache {
                    let _ = cache.put_verified_exact(cache_key, &full);
                }
            }
            return Ok((cols, bytes_fetched, http_reqs));
        }

        // Sparse column projection -> fetch ONLY coalesced needed byte ranges!
        let mut segments = Vec::with_capacity(2 + plan.ranges.len());
        segments.push((0u64, hdr_bytes));
        segments.push((tail_off, tail_bytes));
        let mut unverified_spans: Vec<(String, Vec<u8>)> = Vec::new();

        if let Some(cache) = &self.cache {
            let mut misses: Vec<ByteRange> = Vec::new();
            let mut hit_segs: Vec<(u64, Vec<u8>)> = Vec::new();
            for r in &plan.ranges {
                let sk = format!("span:{cache_key}:{}:{}", r.start, r.end);
                if let Some(hit) = cache.try_get_exact(&sk)? {
                    hit_segs.push((r.start, hit));
                } else {
                    misses.push(*r);
                }
            }
            segments.extend(hit_segs);
            if !misses.is_empty() {
                let fetched_bufs = self.get_ranges_raw(rel, &misses)?;
                http_reqs += misses.len();
                for (r, buf) in misses.into_iter().zip(fetched_bufs) {
                    bytes_fetched += buf.len() as u64;
                    let sk = format!("span:{cache_key}:{}:{}", r.start, r.end);
                    unverified_spans.push((sk, buf.clone()));
                    segments.push((r.start, buf));
                }
            }
        } else {
            let fetched_bufs = self.get_ranges_raw(rel, &plan.ranges)?;
            http_reqs += plan.ranges.len();
            for (r, buf) in plan.ranges.into_iter().zip(fetched_bufs) {
                bytes_fetched += buf.len() as u64;
                segments.push((r.start, buf));
            }
        }

        let sparse_reader = ChunkReaderV2::open_sparse_with_options(
            chunk_bytes,
            segments,
            key_ring,
            require_encryption,
        )?;
        // Decode & verify ALL stripe/frame CRCs and AES-GCM tags BEFORE persisting spans into NodeCache!
        let cols = decode_from_reader(&sparse_reader)?;
        if let Some(cache) = &self.cache {
            for (sk, buf) in unverified_spans {
                let _ = cache.put_verified_exact(&sk, &buf);
            }
        }
        Ok((cols, bytes_fetched, http_reqs))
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
