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
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::ldv2::cache::NodeCache;
use crate::ldv2::format::{generate_uuid_v4, uuid_to_hex, Ldv2Error, Ldv2Result};
use crate::ldv2::planner::{plan_ranges, ByteRange, RangePlannerConfig};

#[cfg(feature = "cloud")]
use std::sync::Mutex;

#[cfg(feature = "cloud")]
use bytes::Bytes;
#[cfg(feature = "cloud")]
use futures::TryStreamExt;
#[cfg(feature = "cloud")]
use object_store::path::Path as ObjPath;
#[cfg(feature = "cloud")]
use object_store::{
    Attribute, AttributeValue, Attributes, Error as OsError, ObjectStore, PutMode, PutOptions,
    PutPayload, UpdateVersion,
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
// Local POSIX Filesystem Safety Guard (NFS / FUSE / SMB statfs detection)
// =============================================================================

#[cfg(unix)]
fn check_local_fs_safety(dir: &Path, allow_unsafe_local_fs: bool) -> Ldv2Result<()> {
    if allow_unsafe_local_fs {
        return Ok(());
    }
    // Walk up to the nearest existing ancestor so statfs works even before the directory is created.
    let mut probe = dir.to_path_buf();
    while !probe.exists() {
        if !probe.pop() {
            return Ok(());
        }
    }
    let c_path = std::ffi::CString::new(probe.as_os_str().as_encoded_bytes())
        .map_err(|_| Ldv2Error::InvalidArgument("path contains NUL byte".into()))?;
    let mut st: libc::statfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statfs(c_path.as_ptr(), &mut st) };
    if rc != 0 {
        return Ok(()); // best-effort when statfs unavailable
    }

    #[cfg(target_os = "linux")]
    {
        const NFS_SUPER_MAGIC: i64 = 0x6969;
        const FUSE_SUPER_MAGIC: i64 = 0x65735546;
        const SMB_SUPER_MAGIC: i64 = 0x517B;
        const CIFS_SUPER_MAGIC: i64 = 0xFF534D42;
        const SMB2_SUPER_MAGIC: i64 = 0xFE534D42;
        let ftype = st.f_type as i64;
        if matches!(
            ftype,
            NFS_SUPER_MAGIC
                | FUSE_SUPER_MAGIC
                | SMB_SUPER_MAGIC
                | CIFS_SUPER_MAGIC
                | SMB2_SUPER_MAGIC
        ) {
            return Err(Ldv2Error::Io(format!(
                "refusing local POSIX flock CAS on network/FUSE filesystem (f_type={ftype:#x}) at '{}'; \
                 use an object-store URI or pass allow_unsafe_local_fs=True",
                probe.display()
            )));
        }
    }

    #[cfg(target_os = "macos")]
    {
        let fstype = unsafe { std::ffi::CStr::from_ptr(st.f_fstypename.as_ptr()) }
            .to_string_lossy()
            .to_ascii_lowercase();
        if matches!(
            fstype.as_str(),
            "nfs" | "smbfs" | "afpfs" | "osxfuse" | "macfuse" | "fusefs"
        ) {
            return Err(Ldv2Error::Io(format!(
                "refusing local POSIX flock CAS on '{fstype}' filesystem at '{}'; \
                 pass allow_unsafe_local_fs=True if single-writer",
                probe.display()
            )));
        }
    }

    Ok(())
}

#[cfg(not(unix))]
fn check_local_fs_safety(_dir: &Path, _allow_unsafe_local_fs: bool) -> Ldv2Result<()> {
    Ok(())
}

// =============================================================================
// Local POSIX Store Implementation
// =============================================================================

struct LocalPosixStore {
    root: PathBuf,
}

impl LocalPosixStore {
    fn open(root: PathBuf, allow_unsafe_local_fs: bool) -> Ldv2Result<Self> {
        check_local_fs_safety(&root, allow_unsafe_local_fs)?;
        Ok(Self { root })
    }

    fn resolve(&self, rel: &str) -> Ldv2Result<PathBuf> {
        let clean = rel.trim_start_matches('/');
        if clean.split('/').any(|p| p == ".." || p.is_empty()) && !clean.is_empty() {
            return Err(Ldv2Error::InvalidArgument(format!(
                "invalid relative store path: {rel:?}"
            )));
        }
        Ok(self.root.join(clean))
    }

    fn lock_commit(&self) -> Ldv2Result<File> {
        fs::create_dir_all(&self.root)?;
        let lock_path = self.root.join(".commit.lock");
        let f = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)?;
        #[cfg(unix)]
        {
            let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) };
            if rc != 0 {
                return Err(Ldv2Error::Io(format!(
                    "flock(.commit.lock) failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
        }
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
        let mtime_ms = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        let etag = match known_bytes {
            Some(b) => Some(Self::compute_etag(b)),
            None => {
                // Compute content SHA-256 only for small mutable control files (< 1 MiB);
                // large immutable chunks use mtime+size.
                if meta.len() <= 1024 * 1024 {
                    fs::read(path).ok().map(|b| Self::compute_etag(&b))
                } else {
                    Some(format!("\"{mtime_ms}:{}\"", meta.len()))
                }
            }
        };
        Ok(ObjectSummary {
            path: rel.trim_start_matches('/').to_string(),
            size: meta.len(),
            last_modified_unix_ms: mtime_ms,
            e_tag: etag,
            version: None,
        })
    }

    fn atomic_write(&self, rel: &str, data: &[u8]) -> Ldv2Result<PutResultMeta> {
        let dest = self.resolve(rel)?;
        let parent = dest.parent().unwrap_or(&self.root);
        fs::create_dir_all(parent)?;

        // Stage inside refs/.tmp/ for ref writes (Contract 2 §2.1), or sibling .tmp.<pid>.<nonce>
        let nonce = uuid_to_hex(&generate_uuid_v4()?);
        let tmp = if rel.trim_start_matches('/').starts_with("refs/") {
            let tmp_dir = self.root.join("refs").join(".tmp");
            fs::create_dir_all(&tmp_dir)?;
            tmp_dir.join(format!("ref.{}.{nonce}", std::process::id()))
        } else {
            parent.join(format!(".tmp.{}.{nonce}", std::process::id()))
        };

        {
            let mut f = File::create(&tmp)?;
            f.write_all(data)?;
            f.sync_all()?;
        }
        fs::rename(&tmp, &dest)?;
        Self::fsync_dir(parent)?;
        Ok(PutResultMeta {
            e_tag: Some(Self::compute_etag(data)),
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
        let meta = Self::file_summary(rel, &path, Some(&data))?;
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
        f.seek(SeekFrom::Start(start))?;
        let mut buf = vec![0u8; (end - start) as usize];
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
        let _lock = self.lock_commit()?;
        let dest = self.resolve(rel)?;
        if !dest.exists() {
            return Err(Ldv2Error::CasConflict(format!(
                "missing target for CAS update: {rel}"
            )));
        }
        let cur = fs::read(&dest)?;
        let cur_etag = Self::compute_etag(&cur);
        if let Some(exp) = expected_etag {
            if cur_etag != exp {
                return Err(Ldv2Error::CasConflict(format!(
                    "ETag mismatch on {rel}: expected {exp}, found {cur_etag}"
                )));
            }
        }
        self.atomic_write(rel, data)
    }

    fn delete(&self, rel: &str) -> Ldv2Result<()> {
        let path = self.resolve(rel)?;
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(Ldv2Error::Io(e.to_string())),
        }
    }

    fn list_prefix(&self, prefix: &str) -> Ldv2Result<Vec<ObjectSummary>> {
        let clean_prefix = prefix.trim_start_matches('/');
        let search_root = if clean_prefix.is_empty() {
            self.root.clone()
        } else {
            let p = self.root.join(clean_prefix);
            if p.is_dir() {
                p
            } else {
                p.parent().unwrap_or(&self.root).to_path_buf()
            }
        };
        if !search_root.exists() {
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
                if path.is_dir() {
                    stack.push(path);
                } else if path.is_file() {
                    if let Ok(rel_p) = path.strip_prefix(&self.root) {
                        let rel_s = rel_p.to_string_lossy().replace('\\', "/");
                        if rel_s.starts_with(clean_prefix) {
                            if let Ok(sum) = Self::file_summary(&rel_s, &path, None) {
                                out.push(sum);
                            }
                        }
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
struct CloudObjectStore {
    store: Arc<dyn ObjectStore>,
    base_prefix: String,
}

#[cfg(feature = "cloud")]
impl CloudObjectStore {
    fn open(uri: &str, options: &HashMap<String, String>) -> Ldv2Result<Self> {
        let mut normalized_uri = uri.to_string();
        let mut opts = options.clone();

        // Normalize Cloudflare R2 `r2://bucket/prefix` -> `s3://bucket/prefix` + R2 endpoint + region=auto
        if let Some(rest) = uri.strip_prefix("r2://") {
            normalized_uri = format!("s3://{rest}");
            opts.entry("region".into()).or_insert_with(|| "auto".into());
            if !opts.contains_key("endpoint") && !opts.contains_key("aws_endpoint") {
                if let Ok(ep) = std::env::var("R2_ENDPOINT_URL") {
                    opts.insert("endpoint".into(), ep);
                } else if let Ok(acc) = std::env::var("CLOUDFLARE_ACCOUNT_ID") {
                    opts.insert(
                        "endpoint".into(),
                        format!("https://{acc}.r2.cloudflarestorage.com"),
                    );
                }
            }
            if !opts.contains_key("aws_access_key_id") {
                if let Ok(k) = std::env::var("R2_ACCESS_KEY_ID") {
                    opts.insert("aws_access_key_id".into(), k);
                }
            }
            if !opts.contains_key("aws_secret_access_key") {
                if let Ok(s) = std::env::var("R2_SECRET_ACCESS_KEY") {
                    opts.insert("aws_secret_access_key".into(), s);
                }
            }
            // R2 natively supports S3 conditional PutObject (`If-None-Match` / `If-Match`)
            opts.entry("aws_conditional_put".into())
                .or_insert_with(|| "etag".into());
        } else if normalized_uri.starts_with("s3://") {
            // Enable standard S3 native conditional PutObject (`If-None-Match` / `If-Match`)
            opts.entry("aws_conditional_put".into())
                .or_insert_with(|| "etag".into());
        }

        if normalized_uri.starts_with("memory://") {
            let prefix = normalized_uri
                .trim_start_matches("memory://")
                .trim_matches('/')
                .to_string();
            return Ok(Self {
                store: Arc::new(object_store::memory::InMemory::new()),
                base_prefix: prefix,
            });
        }

        let url = url::Url::parse(&normalized_uri)
            .map_err(|e| Ldv2Error::InvalidArgument(format!("invalid store URI '{uri}': {e}")))?;
        let (store, path) = object_store::parse_url_opts(&url, opts.iter())
            .map_err(|e| Ldv2Error::Io(format!("object_store::parse_url_opts failed: {e}")))?;
        Ok(Self {
            store: Arc::from(store),
            base_prefix: path.as_ref().trim_matches('/').to_string(),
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
        let store = self.store.clone();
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
        let store = self.store.clone();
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
        let store = self.store.clone();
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
        let store = self.store.clone();
        rt.block_on(async move {
            let meta = store.head(&path).await.map_err(Self::map_err)?;
            Ok(self.meta_to_summary(&meta))
        })
    }

    fn put(&self, rel: &str, data: Vec<u8>, no_cache: bool) -> Ldv2Result<PutResultMeta> {
        let path = self.full_path(rel)?;
        let rt = fork_safe_runtime()?;
        let store = self.store.clone();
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
        let store = self.store.clone();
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
        let path = self.full_path(rel)?;
        let rt = fork_safe_runtime()?;
        let store = self.store.clone();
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
        let store = self.store.clone();
        rt.block_on(async move {
            match store.delete(&path).await {
                Ok(()) | Err(OsError::NotFound { .. }) => Ok(()),
                Err(e) => Err(Self::map_err(e)),
            }
        })
    }

    fn list_prefix(&self, prefix: &str) -> Ldv2Result<Vec<ObjectSummary>> {
        let path = self.full_path(prefix)?;
        let rt = fork_safe_runtime()?;
        let store = self.store.clone();
        rt.block_on(async move {
            let metas: Vec<object_store::ObjectMeta> = store
                .list(Some(&path))
                .try_collect()
                .await
                .map_err(Self::map_err)?;
            let mut out: Vec<ObjectSummary> =
                metas.iter().map(|m| self.meta_to_summary(m)).collect();
            out.sort_by(|a, b| a.path.cmp(&b.path));
            Ok(out)
        })
    }

    /// Reads authoritative bucket server clock by writing & deleting a tiny probe object
    /// and inspecting its server-assigned `ObjectMeta.last_modified` (zero host clock skew!).
    fn server_time_unix_ms(&self) -> Ldv2Result<i64> {
        let probe = format!("gc/.clock_probe.{}", uuid_to_hex(&generate_uuid_v4()?));
        self.put(&probe, Vec::new(), true)?;
        let meta = self.head(&probe)?;
        let _ = self.delete(&probe);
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
            let local_path = if let Some(rest) = trimmed.strip_prefix("file://") {
                PathBuf::from(rest)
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
