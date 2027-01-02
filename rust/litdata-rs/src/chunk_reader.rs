//! Component #1: GIL-Free Chunk Reader + Offset/Header Parser + Batch Packer
//!
//! Features:
//! - Fork-safe PID-guarded LRU mmap + parsed header cache (`ChunkCache`)
//! - File identity validation `(len, mtime, ctime, dev, ino)` via `fstat` to prevent TOCTOU
//!   and stale mmap reads across rewrites/truncations
//! - Unix `madvise` hints (`MADV_SEQUENTIAL`) on newly mapped chunks
//! - Full support for:
//!   1. Classic uncompressed `.bin` chunks (`u32 num_items` + `u32 offsets[num_items + 1]`)
//!      and raw contiguous token chunks (`TokensLoader`)
//!   2. `LDFZ01\0\0` batch-framed zstd chunks (`framed_zstd.py`) with parallel Rayon
//!      frame inflation + bounded FIFO inflated-frame cache + strict max-size validation
//!   3. Sample-level zstd chunks (`compression_level="sample"`) with parallel Rayon
//!      sample inflation + strict max-size validation
//! - Direct zero-intermediate-Python batch packing into caller-supplied buffers
//!   (`PinnedBatchRing` slots, NumPy arrays, bytearrays) via `py.detach` with two-phase
//!   all-or-nothing validation so destination buffers are never partially mutated on fallback
//! - GIL-free parallel PyTree item deserialization across all 9 built-in serializers
//!   plus raw-bytes pass-through for custom fields

#[cfg(not(windows))]
use memmap2::Mmap;
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Instant, UNIX_EPOCH};

static PROCESS_START: OnceLock<Instant> = OnceLock::new();

#[inline]
fn monotonic_ms() -> u64 {
    PROCESS_START
        .get_or_init(Instant::now)
        .elapsed()
        .as_millis() as u64
}

#[inline]
fn current_pid_fast() -> u32 {
    std::process::id()
}

fn default_stat_revalidate_ms() -> u64 {
    std::env::var("LITDATA_CHUNK_STAT_TTL_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

pub const FRAMED_MAGIC: &[u8; 8] = b"LDFZ01\0\0";
pub const ARROW_IPC_MAGIC: &[u8; 8] = b"LDARW01\0";
pub const FRAMED_VERSION: u16 = 1;
pub const FRAMED_PREFIX_LEN: usize = 24;
pub const FRAME_DESC_LEN: usize = 24;

/// Hard upper bound on a single inflated zstd frame or sample (256 MiB) to defend
/// against zip-bomb / corrupted headers causing OOM.
pub const MAX_DECOMPRESSED_BYTES: usize = 256 * 1024 * 1024;
/// Cap upfront `Vec::with_capacity` during zstd inflation so a tiny forged header cannot
/// force a 256 MiB allocation before the decoder fails on the first invalid byte.
const MAX_ZSTD_PREALLOC_BYTES: usize = 4 * 1024 * 1024;
const MAX_TENSOR_RANK: usize = 32;
const DEFAULT_CHUNK_CACHE_CAP: usize = 128;
const DEFAULT_FRAME_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;
const DEFAULT_FRAME_CACHE_MAX_ENTRIES: usize = 64;

type InflatedFrame = (usize, Arc<Vec<u8>>);
type ParsedLeafWithOffset<'a> = (u32, Vec<usize>, usize, &'a [u8]);

#[derive(Debug, Clone)]
pub enum ChunkError {
    Io(String),
    Corrupt(String),
    Decompress(String),
    Bounds(String),
    InvalidArg(String),
}

impl std::fmt::Display for ChunkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChunkError::Io(s) => write!(f, "I/O error: {s}"),
            ChunkError::Corrupt(s) => write!(f, "corrupt chunk: {s}"),
            ChunkError::Decompress(s) => write!(f, "zstd decompression error: {s}"),
            ChunkError::Bounds(s) => write!(f, "bounds error: {s}"),
            ChunkError::InvalidArg(s) => write!(f, "invalid argument: {s}"),
        }
    }
}

impl std::error::Error for ChunkError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FileIdentity {
    len: u64,
    mtime_sec: u64,
    mtime_nsec: u32,
    ctime_sec: i64,
    ctime_nsec: i64,
    dev: u64,
    ino: u64,
}

fn metadata_to_identity(meta: &std::fs::Metadata) -> FileIdentity {
    let (mtime_sec, mtime_nsec) = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| (d.as_secs(), d.subsec_nanos()))
        .unwrap_or((0, 0));
    #[cfg(unix)]
    let (ctime_sec, ctime_nsec, dev, ino) = {
        use std::os::unix::fs::MetadataExt;
        (meta.ctime(), meta.ctime_nsec(), meta.dev(), meta.ino())
    };
    #[cfg(windows)]
    let (ctime_sec, ctime_nsec, dev, ino) = {
        use std::os::windows::fs::MetadataExt;
        (
            meta.creation_time() as i64,
            meta.last_write_time() as i64,
            0u64,
            0u64,
        )
    };
    #[cfg(not(any(unix, windows)))]
    let (ctime_sec, ctime_nsec, dev, ino) = (0i64, 0i64, 0u64, 0u64);
    FileIdentity {
        len: meta.len(),
        mtime_sec,
        mtime_nsec,
        ctime_sec,
        ctime_nsec,
        dev,
        ino,
    }
}

#[cfg(windows)]
fn windows_file_vol_index(file: &File) -> (u64, u64) {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[repr(C)]
    struct ByHandleFileInformation {
        file_attributes: u32,
        creation_time: FileTime,
        last_access_time: FileTime,
        last_write_time: FileTime,
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandle(
            hFile: *mut std::ffi::c_void,
            lpFileInformation: *mut ByHandleFileInformation,
        ) -> i32;
    }
    let mut info = std::mem::MaybeUninit::<ByHandleFileInformation>::zeroed();
    // SAFETY: `file.as_raw_handle()` is a valid OS file handle and `info` points to properly aligned writable storage.
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), info.as_mut_ptr()) };
    if ok != 0 {
        let info = unsafe { info.assume_init() };
        let dev = u64::from(info.volume_serial_number);
        let ino = (u64::from(info.file_index_high) << 32) | u64::from(info.file_index_low);
        (dev, ino)
    } else {
        (0, 0)
    }
}

fn stat_path_identity(path: &Path) -> Result<FileIdentity, ChunkError> {
    #[cfg(windows)]
    {
        let file = File::open(path).map_err(|e| ChunkError::Io(format!("{path:?}: {e}")))?;
        let meta = file
            .metadata()
            .map_err(|e| ChunkError::Io(format!("{path:?}: {e}")))?;
        let mut id = metadata_to_identity(&meta);
        let (dev, ino) = windows_file_vol_index(&file);
        id.dev = dev;
        id.ino = ino;
        Ok(id)
    }
    #[cfg(not(windows))]
    {
        let meta = std::fs::metadata(path).map_err(|e| ChunkError::Io(format!("{path:?}: {e}")))?;
        Ok(metadata_to_identity(&meta))
    }
}

fn stat_file_identity(file: &File, path: &str) -> Result<FileIdentity, ChunkError> {
    let meta = file
        .metadata()
        .map_err(|e| ChunkError::Io(format!("fstat {path}: {e}")))?;
    #[cfg_attr(not(windows), allow(unused_mut))]
    let mut id = metadata_to_identity(&meta);
    #[cfg(windows)]
    {
        let (dev, ino) = windows_file_vol_index(file);
        id.dev = dev;
        id.ino = ino;
    }
    Ok(id)
}

#[derive(Clone, Debug)]
pub struct FrameSpec {
    pub first_item: u32,
    pub n_items: u32,
    pub compressed_off: u64,
    pub compressed_len: u32,
    pub uncompressed_len: u32,
}

#[derive(Clone, Debug)]
pub enum ChunkHeader {
    Classic {
        num_items: usize,
        offsets: Vec<u32>,
        is_arrow_only: bool,
    },
    Framed {
        version: u16,
        flags: u16,
        num_items: usize,
        frame_rows: usize,
        offsets: Vec<u32>,
        frames: Vec<FrameSpec>,
    },
    RawOnly,
}

pub struct CachedChunk {
    path_arc: Arc<str>,
    identity: FileIdentity,
    #[cfg(not(windows))]
    mmap: Mmap,
    #[cfg(windows)]
    data: Vec<u8>,
    header: OnceLock<Arc<ChunkHeader>>,
    last_stat_ms: AtomicU64,
}

impl CachedChunk {
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        #[cfg(not(windows))]
        {
            &self.mmap
        }
        #[cfg(windows)]
        {
            &self.data
        }
    }

    pub fn ensure_header(&self) -> Result<Arc<ChunkHeader>, ChunkError> {
        if let Some(h) = self.header.get() {
            return Ok(Arc::clone(h));
        }
        let parsed = Arc::new(parse_chunk_header(self.bytes())?);
        Ok(Arc::clone(self.header.get_or_init(|| parsed)))
    }
}

/// Parse and strictly validate either a `LDFZ01\0\0` framed zstd header or a classic `.bin` header.
pub fn parse_chunk_header(data: &[u8]) -> Result<ChunkHeader, ChunkError> {
    if data.len() >= FRAMED_MAGIC.len() && &data[..8] == FRAMED_MAGIC {
        return parse_framed_header(data);
    }
    parse_classic_header(data)
}

pub fn parse_classic_header(data: &[u8]) -> Result<ChunkHeader, ChunkError> {
    if data.len() < 8 {
        return Err(ChunkError::Corrupt(format!(
            "chunk too small ({} bytes) for classic header",
            data.len()
        )));
    }
    let num_items = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let table_entries = num_items
        .checked_add(1)
        .ok_or_else(|| ChunkError::Corrupt("num_items overflow".into()))?;
    let table_bytes = table_entries
        .checked_mul(4)
        .and_then(|b| b.checked_add(4))
        .ok_or_else(|| ChunkError::Corrupt("offset table size overflow".into()))?;
    if table_bytes > data.len() {
        return Err(ChunkError::Corrupt(format!(
            "offset table ({table_bytes} bytes) exceeds file size ({} bytes)",
            data.len()
        )));
    }

    let mut offsets = Vec::with_capacity(table_entries);
    let mut prev: u32 = 0;
    for i in 0..table_entries {
        let off = u32::from_le_bytes(data[4 + 4 * i..8 + 4 * i].try_into().unwrap());
        if (off as usize) > data.len() {
            return Err(ChunkError::Corrupt(format!(
                "offset[{i}] = {off} exceeds file size {}",
                data.len()
            )));
        }
        if i == 0 && num_items > 0 && (off as usize) < table_bytes {
            return Err(ChunkError::Corrupt(format!(
                "offset[0] = {off} overlaps classic header table ({table_bytes} bytes)"
            )));
        }
        if i > 0 && off < prev {
            return Err(ChunkError::Corrupt(format!(
                "non-monotonic offset table at index {i}: {off} < {prev}"
            )));
        }
        prev = off;
        offsets.push(off);
    }

    let is_arrow_only = num_items > 0
        && offsets[0] == offsets[num_items]
        && data.len() >= table_bytes + 12
        && &data[data.len() - 8..] == ARROW_IPC_MAGIC;

    Ok(ChunkHeader::Classic {
        num_items,
        offsets,
        is_arrow_only,
    })
}

pub fn parse_framed_header(data: &[u8]) -> Result<ChunkHeader, ChunkError> {
    if data.len() < FRAMED_PREFIX_LEN {
        return Err(ChunkError::Corrupt(
            "truncated LDFZ01 framed zstd prefix".into(),
        ));
    }
    if &data[..8] != FRAMED_MAGIC {
        return Err(ChunkError::Corrupt(
            "not a framed zstd chunk (missing LDFZ01 magic)".into(),
        ));
    }
    let version = u16::from_le_bytes(data[8..10].try_into().unwrap());
    let flags = u16::from_le_bytes(data[10..12].try_into().unwrap());
    let num_items = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let frame_rows = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
    let n_frames = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;

    if version != FRAMED_VERSION {
        return Err(ChunkError::Corrupt(format!(
            "unsupported LDFZ01 framed zstd version {version}"
        )));
    }
    if num_items == 0 || frame_rows == 0 || n_frames == 0 {
        return Err(ChunkError::Corrupt(format!(
            "invalid LDFZ01 header: num_items={num_items}, frame_rows={frame_rows}, n_frames={n_frames}"
        )));
    }

    let offsets_len = num_items
        .checked_add(1)
        .and_then(|c| c.checked_mul(4))
        .ok_or_else(|| ChunkError::Corrupt("LDFZ01 offsets table overflow".into()))?;
    let offsets_end = FRAMED_PREFIX_LEN
        .checked_add(offsets_len)
        .ok_or_else(|| ChunkError::Corrupt("LDFZ01 offsets_end overflow".into()))?;
    let frames_bytes = n_frames
        .checked_mul(FRAME_DESC_LEN)
        .ok_or_else(|| ChunkError::Corrupt("LDFZ01 frame table overflow".into()))?;
    let table_end = offsets_end
        .checked_add(frames_bytes)
        .ok_or_else(|| ChunkError::Corrupt("LDFZ01 table_end overflow".into()))?;
    if table_end > data.len() {
        return Err(ChunkError::Corrupt(format!(
            "truncated LDFZ01 header: need {table_end} bytes, file has {}",
            data.len()
        )));
    }

    let mut offsets = Vec::with_capacity(num_items + 1);
    let mut prev: u32 = 0;
    for i in 0..=num_items {
        let p = FRAMED_PREFIX_LEN + i * 4;
        let off = u32::from_le_bytes(data[p..p + 4].try_into().unwrap());
        if i > 0 && off < prev {
            return Err(ChunkError::Corrupt(format!(
                "non-monotonic LDFZ01 offsets at index {i}: {off} < {prev}"
            )));
        }
        prev = off;
        offsets.push(off);
    }

    let file_len_u64 = data.len() as u64;
    let table_end_u64 = table_end as u64;
    let mut frames = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        let p = offsets_end + i * FRAME_DESC_LEN;
        let first_item = u32::from_le_bytes(data[p..p + 4].try_into().unwrap());
        let n_items = u32::from_le_bytes(data[p + 4..p + 8].try_into().unwrap());
        let compressed_off = u64::from_le_bytes(data[p + 8..p + 16].try_into().unwrap());
        let compressed_len = u32::from_le_bytes(data[p + 16..p + 20].try_into().unwrap());
        let uncompressed_len = u32::from_le_bytes(data[p + 20..p + 24].try_into().unwrap());

        let item_end = (first_item as usize)
            .checked_add(n_items as usize)
            .ok_or_else(|| ChunkError::Corrupt("LDFZ01 frame item range overflow".into()))?;
        let comp_end = compressed_off
            .checked_add(compressed_len as u64)
            .ok_or_else(|| ChunkError::Corrupt("LDFZ01 compressed range overflow".into()))?;

        if n_items == 0
            || compressed_len == 0
            || uncompressed_len == 0
            || item_end > num_items
            || compressed_off < table_end_u64
            || comp_end > file_len_u64
        {
            return Err(ChunkError::Corrupt(format!(
                "invalid LDFZ01 frame descriptor {i}"
            )));
        }
        if (uncompressed_len as usize) > MAX_DECOMPRESSED_BYTES {
            return Err(ChunkError::Corrupt(format!(
                "LDFZ01 frame {i} uncompressed_len {uncompressed_len} exceeds cap {MAX_DECOMPRESSED_BYTES}"
            )));
        }
        let expected_span = offsets[item_end]
            .checked_sub(offsets[first_item as usize])
            .ok_or_else(|| ChunkError::Corrupt(format!("LDFZ01 frame {i} negative offset span")))?;
        if expected_span != uncompressed_len {
            return Err(ChunkError::Corrupt(format!(
                "LDFZ01 frame {i} uncompressed_len ({uncompressed_len}) != offset span ({expected_span})"
            )));
        }
        frames.push(FrameSpec {
            first_item,
            n_items,
            compressed_off,
            compressed_len,
            uncompressed_len,
        });
    }

    Ok(ChunkHeader::Framed {
        version,
        flags,
        num_items,
        frame_rows,
        offsets,
        frames,
    })
}

thread_local! {
    static ZSTD_STREAM_DCTX: RefCell<Option<zstd::zstd_safe::DCtx<'static>>> =
        const { RefCell::new(None) };
}

/// Streaming zstd decompression using a thread-local reusable `ZSTD_DCtx` (zero per-frame DCtx
/// allocation, zero intermediate read-buffer copy, strict `max_bytes` cap enforced BEFORE growth).
fn decompress_zstd_stream_tls(
    compressed: &[u8],
    initial_cap: usize,
    max_bytes: usize,
    exact_len: Option<usize>,
) -> Result<Vec<u8>, ChunkError> {
    use zstd::zstd_safe;
    let hard_cap = max_bytes.saturating_add(1);
    let init = initial_cap.min(MAX_ZSTD_PREALLOC_BYTES).min(hard_cap);
    let mut out = Vec::with_capacity(init);

    ZSTD_STREAM_DCTX.with(|cell| -> Result<Vec<u8>, ChunkError> {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(zstd::zstd_safe::DCtx::create());
        }
        let dctx = slot.as_mut().unwrap();
        dctx.init()
            .map_err(|e| ChunkError::Decompress(format!("failed to init zstd decoder: {e}")))?;

        let mut written = 0usize;
        let mut in_pos = 0usize;
        loop {
            let (ret, need_out, need_in) = {
                let mut out_buf = zstd_safe::OutBuffer::around_pos(&mut out, written);
                let mut in_buf = zstd_safe::InBuffer::around(&compressed[in_pos..]);
                let prev_in_abs = in_pos;
                let prev_out = out_buf.pos();
                let prev_in = in_buf.pos();
                let ret = dctx.decompress_stream(&mut out_buf, &mut in_buf).map_err(|e| {
                    ChunkError::Decompress(format!("zstd stream inflation failed: {e}"))
                })?;
                written = out_buf.pos();
                in_pos = prev_in_abs + in_buf.pos();
                if written > max_bytes {
                    if let Some(exp) = exact_len {
                        return Err(ChunkError::Decompress(format!(
                            "zstd frame inflated past expected {exp} bytes"
                        )));
                    }
                    return Err(ChunkError::Decompress(format!(
                        "zstd sample exceeded max decompressed cap ({max_bytes} bytes)"
                    )));
                }
                if ret == 0 && in_pos == compressed.len() {
                    (ret, false, false)
                } else {
                    let need_out = written == prev_out && written == out_buf.capacity();
                    let need_in = in_buf.pos() == prev_in && in_pos == compressed.len();
                    (ret, need_out, need_in)
                }
            };
            if ret == 0 && in_pos == compressed.len() {
                break;
            }
            if need_out {
                if written >= max_bytes {
                    let target = written.saturating_add(1);
                    if target > out.capacity() {
                        out.reserve_exact(target - out.len());
                    }
                } else {
                    let grow = out.capacity().clamp(128 * 1024, 4 * 1024 * 1024);
                    let target = written.saturating_add(grow).min(hard_cap);
                    if target > out.capacity() {
                        out.reserve_exact(target - out.len());
                    }
                }
            } else if need_in {
                return Err(ChunkError::Decompress(
                    "truncated or incomplete zstd stream".into(),
                ));
            }
        }
        out.truncate(written);
        if let Some(exp) = exact_len {
            if out.len() != exp {
                return Err(ChunkError::Decompress(format!(
                    "zstd frame inflated to {} bytes, expected {exp}",
                    out.len()
                )));
            }
        }
        Ok(out)
    })
}

/// Inflate a zstd frame with an exact expected uncompressed length (defends against OOM/zip-bombs).
pub fn decompress_zstd_exact(
    compressed: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, ChunkError> {
    if expected_len > MAX_DECOMPRESSED_BYTES {
        return Err(ChunkError::Decompress(format!(
            "requested decompressed size {expected_len} exceeds cap {MAX_DECOMPRESSED_BYTES}"
        )));
    }
    if expected_len <= MAX_ZSTD_PREALLOC_BYTES
        || (expected_len <= MAX_DECOMPRESSED_BYTES
            && compressed.len() >= expected_len / 8)
    {
        let mut out = vec![0u8; expected_len];
        if let Ok(written) = crate::ldv2::codecs::zstd_decompress_to_slice_tls(compressed, &mut out)
        {
            if written == expected_len {
                return Ok(out);
            }
            return Err(ChunkError::Decompress(format!(
                "zstd frame inflated to {written} bytes, expected {expected_len}"
            )));
        }
        // Fall through to thread-local streaming decoder for multi-frame / non-single-frame inputs.
    }
    decompress_zstd_stream_tls(compressed, expected_len, expected_len, Some(expected_len))
}

/// Inflate a sample-level zstd payload with a strict upper bound on output bytes.
pub fn decompress_zstd_bounded(compressed: &[u8], max_bytes: usize) -> Result<Vec<u8>, ChunkError> {
    if let Ok(Some(sz)) = zstd::zstd_safe::get_frame_content_size(compressed) {
        let sz = sz as usize;
        if sz > max_bytes {
            return Err(ChunkError::Decompress(format!(
                "zstd sample exceeded max decompressed cap ({max_bytes} bytes)"
            )));
        }
        if sz <= MAX_ZSTD_PREALLOC_BYTES {
            let mut out = vec![0u8; sz];
            if let Ok(written) =
                crate::ldv2::codecs::zstd_decompress_to_slice_tls(compressed, &mut out)
            {
                if written == sz {
                    return Ok(out);
                }
            }
        }
        return decompress_zstd_stream_tls(compressed, sz, max_bytes, None);
    }
    decompress_zstd_stream_tls(compressed, 128 * 1024, max_bytes, None)
}

// ============================================================================
// Fork-safe bounded chunk + inflated-frame caches
// ============================================================================

struct LruChunkMap {
    cap: usize,
    entries: HashMap<String, Arc<CachedChunk>>,
    order: VecDeque<String>,
}

impl LruChunkMap {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    fn remove(&mut self, key: &str) {
        self.entries.remove(key);
        self.order.retain(|k| k != key);
    }

    fn insert(&mut self, key: String, val: Arc<CachedChunk>) -> Option<FileIdentity> {
        let prev_id = self.entries.get(&key).map(|c| c.identity);
        if prev_id.is_some() {
            self.order.retain(|k| k != &key);
        } else if self.entries.len() >= self.cap {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            }
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, val);
        prev_id
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FrameKey {
    path: Arc<str>,
    identity: FileIdentity,
    frame_idx: usize,
}

/// Bounded read-optimized (FIFO eviction on write, lock-free-contending read hits) frame cache.
struct LruFrameMap {
    max_entries: usize,
    max_bytes: usize,
    cur_bytes: usize,
    entries: HashMap<FrameKey, Arc<Vec<u8>>>,
    order: VecDeque<FrameKey>,
}

impl LruFrameMap {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            cur_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.cur_bytes = 0;
    }

    fn remove_path(&mut self, path: &str) {
        let to_remove: Vec<FrameKey> = self
            .entries
            .keys()
            .filter(|k| k.path.as_ref() == path)
            .cloned()
            .collect();
        for k in to_remove {
            if let Some(v) = self.entries.remove(&k) {
                self.cur_bytes = self.cur_bytes.saturating_sub(v.len());
            }
        }
        self.order.retain(|k| k.path.as_ref() != path);
    }

    fn get(&self, key: &FrameKey) -> Option<Arc<Vec<u8>>> {
        self.entries.get(key).cloned()
    }

    fn insert(&mut self, key: FrameKey, data: Arc<Vec<u8>>) {
        let len = data.len();
        if self.max_entries == 0 || len > self.max_bytes {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.cur_bytes = self.cur_bytes.saturating_sub(old.len());
            self.order.retain(|k| k != &key);
        }
        while (self.entries.len() >= self.max_entries
            || self
                .cur_bytes
                .checked_add(len)
                .is_none_or(|next| next > self.max_bytes))
            && !self.order.is_empty()
        {
            if let Some(ev) = self.order.pop_front() {
                if let Some(v) = self.entries.remove(&ev) {
                    self.cur_bytes = self.cur_bytes.saturating_sub(v.len());
                }
            }
        }
        if self
            .cur_bytes
            .checked_add(len)
            .is_some_and(|next| next <= self.max_bytes)
            && self.entries.len() < self.max_entries
        {
            self.cur_bytes += len;
            self.order.push_back(key.clone());
            self.entries.insert(key, data);
        }
    }
}

/// Fork-safe, thread-safe chunk reader with bounded mmap + inflated-frame caches.
///
/// Lock order invariant: whenever both locks are acquired, `chunks` is ALWAYS locked before
/// `frames` to guarantee deadlock freedom.
pub struct ChunkCache {
    pid: AtomicU32,
    chunks: RwLock<LruChunkMap>,
    frames: RwLock<LruFrameMap>,
    stat_revalidate_ms: u64,
}

impl ChunkCache {
    pub fn new(max_chunks: usize, max_frame_entries: usize, max_frame_bytes: usize) -> Self {
        Self::new_with_stat_ttl(max_chunks, max_frame_entries, max_frame_bytes, 0)
    }

    pub fn new_with_stat_ttl(
        max_chunks: usize,
        max_frame_entries: usize,
        max_frame_bytes: usize,
        stat_revalidate_ms: u64,
    ) -> Self {
        Self {
            pid: AtomicU32::new(current_pid_fast()),
            chunks: RwLock::new(LruChunkMap::new(max_chunks)),
            frames: RwLock::new(LruFrameMap::new(max_frame_entries, max_frame_bytes)),
            stat_revalidate_ms,
        }
    }

    pub fn default_cache() -> Self {
        Self::new_with_stat_ttl(
            DEFAULT_CHUNK_CACHE_CAP,
            DEFAULT_FRAME_CACHE_MAX_ENTRIES,
            DEFAULT_FRAME_CACHE_MAX_BYTES,
            default_stat_revalidate_ms(),
        )
    }

    /// Detect `os.fork()` and drop inherited parent mappings/caches cleanly using double-checked
    /// Acquire/Release locking.
    #[inline]
    fn check_fork(&self) {
        let cur = current_pid_fast();
        if self.pid.load(Ordering::Acquire) != cur {
            let mut c = self.chunks.write().unwrap_or_else(|p| p.into_inner());
            let mut f = self.frames.write().unwrap_or_else(|p| p.into_inner());
            if self.pid.load(Ordering::Acquire) != cur {
                c.clear();
                f.clear();
                self.pid.store(cur, Ordering::Release);
            }
        }
    }

    pub fn clear(&self) {
        let cur = current_pid_fast();
        let mut c = self.chunks.write().unwrap_or_else(|p| p.into_inner());
        let mut f = self.frames.write().unwrap_or_else(|p| p.into_inner());
        c.clear();
        f.clear();
        self.pid.store(cur, Ordering::Release);
    }

    pub fn evict(&self, path: &str) {
        self.check_fork();
        let mut c = self.chunks.write().unwrap_or_else(|p| p.into_inner());
        let mut f = self.frames.write().unwrap_or_else(|p| p.into_inner());
        c.remove(path);
        f.remove_path(path);
    }

    pub fn get_or_open(&self, path: &str) -> Result<Arc<CachedChunk>, ChunkError> {
        self.check_fork();
        let now_ms = if self.stat_revalidate_ms > 0 {
            monotonic_ms()
        } else {
            0
        };
        // Fast path 1: within stat revalidation TTL, serve directly with ZERO stat() syscalls.
        if self.stat_revalidate_ms > 0 {
            let rd = self.chunks.read().unwrap_or_else(|p| p.into_inner());
            if let Some(existing) = rd.entries.get(path) {
                let last = existing.last_stat_ms.load(Ordering::Relaxed);
                if now_ms.saturating_sub(last) < self.stat_revalidate_ms {
                    return Ok(Arc::clone(existing));
                }
            }
        }
        let path_identity = stat_path_identity(Path::new(path))?;
        // Fast path 2: read lock hit with matching file identity.
        {
            let rd = self.chunks.read().unwrap_or_else(|p| p.into_inner());
            if let Some(existing) = rd.entries.get(path) {
                if existing.identity == path_identity {
                    if self.stat_revalidate_ms > 0 {
                        existing.last_stat_ms.store(now_ms, Ordering::Relaxed);
                    }
                    return Ok(Arc::clone(existing));
                }
            }
        }

        // Open and fstat the file descriptor outside the cache write lock to avoid TOCTOU
        // between stat and mmap, and to keep concurrent readers unblocked on I/O.
        let file = File::open(path).map_err(|e| ChunkError::Io(format!("{path}: {e}")))?;
        let identity = stat_file_identity(&file, path)?;
        if identity.len == 0 {
            return Err(ChunkError::Corrupt(format!("chunk file {path} is empty")));
        }
        // On Windows an active file mapping prevents atomic rename/replace or unlinking of the
        // underlying chunk file (ERROR_ACCESS_DENIED / os error 5). Read into an owned buffer so
        // the file handle closes immediately while preserving stat-based rewrite invalidation.
        #[cfg(windows)]
        let entry = {
            let mut file = file;
            let cap = usize::try_from(identity.len)
                .map_err(|_| ChunkError::Io(format!("chunk file {path} exceeds address space")))?;
            let mut data = Vec::with_capacity(cap);
            file.read_to_end(&mut data)
                .map_err(|e| ChunkError::Io(format!("read {path}: {e}")))?;
            if (data.len() as u64) != identity.len {
                return Err(ChunkError::Io(format!(
                    "chunk file {path} size changed during read ({} != {})",
                    data.len(),
                    identity.len
                )));
            }
            Arc::new(CachedChunk {
                path_arc: Arc::<str>::from(path),
                identity,
                data,
                header: OnceLock::new(),
                last_stat_ms: AtomicU64::new(now_ms),
            })
        };

        #[cfg(not(windows))]
        let entry = {
            // SAFETY: Read-only mapping of an immutable chunk file; validated against fstat identity.
            let mmap = unsafe {
                Mmap::map(&file).map_err(|e| ChunkError::Io(format!("mmap {path}: {e}")))?
            };
            if (mmap.len() as u64) != identity.len {
                return Err(ChunkError::Io(format!(
                    "chunk file {path} size changed during mmap ({} != {})",
                    mmap.len(),
                    identity.len
                )));
            }
            #[cfg(unix)]
            unsafe {
                let _ = libc::madvise(
                    mmap.as_ptr() as *mut libc::c_void,
                    mmap.len(),
                    libc::MADV_SEQUENTIAL,
                );
            }

            Arc::new(CachedChunk {
                path_arc: Arc::<str>::from(path),
                identity,
                mmap,
                header: OnceLock::new(),
                last_stat_ms: AtomicU64::new(now_ms),
            })
        };

        let prev_id = {
            let mut wr = self.chunks.write().unwrap_or_else(|p| p.into_inner());
            wr.insert(path.to_string(), Arc::clone(&entry))
        };
        if prev_id.is_some_and(|old| old != identity) {
            let mut f = self.frames.write().unwrap_or_else(|p| p.into_inner());
            f.remove_path(path);
        }
        Ok(entry)
    }

    /// Ensure all frames needed for `needed_frame_indices` are inflated (in parallel via Rayon) and cached.
    /// Returns inflated frame buffers aligned 1-to-1 with `needed_frame_indices` (zero HashMap overhead).
    fn get_or_inflate_frames(
        &self,
        chunk: &CachedChunk,
        frames_meta: &[FrameSpec],
        needed_frame_indices: &[usize],
    ) -> Result<Vec<Arc<Vec<u8>>>, ChunkError> {
        let mut resolved: Vec<Option<Arc<Vec<u8>>>> = vec![None; needed_frame_indices.len()];
        let mut misses: Vec<(usize, usize)> = Vec::new(); // (slot_in_needed, frame_idx)

        {
            let rd = self.frames.read().unwrap_or_else(|p| p.into_inner());
            for (slot, &fi) in needed_frame_indices.iter().enumerate() {
                let key = FrameKey {
                    path: Arc::clone(&chunk.path_arc),
                    identity: chunk.identity,
                    frame_idx: fi,
                };
                if let Some(buf) = rd.get(&key) {
                    resolved[slot] = Some(buf);
                } else {
                    misses.push((slot, fi));
                }
            }
        }

        if !misses.is_empty() {
            let raw_chunk = chunk.bytes();
            let inflate_one = |fi: usize| -> Result<InflatedFrame, ChunkError> {
                let spec = frames_meta.get(fi).ok_or_else(|| {
                    ChunkError::Bounds(format!("frame index {fi} out of bounds"))
                })?;
                let off = usize::try_from(spec.compressed_off).map_err(|_| {
                    ChunkError::Corrupt("LDFZ01 compressed_off overflows usize".into())
                })?;
                let end = off.checked_add(spec.compressed_len as usize).ok_or_else(|| {
                    ChunkError::Corrupt("LDFZ01 compressed range overflow".into())
                })?;
                if end > raw_chunk.len() {
                    return Err(ChunkError::Corrupt(format!(
                        "LDFZ01 frame {fi} compressed range [{off}..{end}] exceeds chunk len {}",
                        raw_chunk.len()
                    )));
                }
                let buf =
                    decompress_zstd_exact(&raw_chunk[off..end], spec.uncompressed_len as usize)?;
                Ok((fi, Arc::new(buf)))
            };

            let inflated: Result<Vec<InflatedFrame>, ChunkError> = if misses.len() >= 2 {
                crate::ldv2::ldv2_rayon_pool()
                    .install(|| misses.par_iter().map(|&(_, fi)| inflate_one(fi)).collect())
            } else {
                misses.iter().map(|&(_, fi)| inflate_one(fi)).collect()
            };

            let inflated = inflated?;
            {
                let mut wr = self.frames.write().unwrap_or_else(|p| p.into_inner());
                for &(fi, ref buf) in &inflated {
                    let key = FrameKey {
                        path: Arc::clone(&chunk.path_arc),
                        identity: chunk.identity,
                        frame_idx: fi,
                    };
                    wr.insert(key, Arc::clone(buf));
                }
            }
            for ((slot, _), (_, buf)) in misses.into_iter().zip(inflated) {
                resolved[slot] = Some(buf);
            }
        }

        Ok(resolved
            .into_iter()
            .map(|opt| opt.expect("all needed frames resolved"))
            .collect())
    }

    /// Resolve a batch of raw item payloads for `item_indices` from classic, framed zstd, or
    /// sample zstd chunks. Returns `None` if the chunk is Arrow-only IPC (caller falls back).
    pub fn fetch_raw_items(
        &self,
        path: &str,
        item_indices: &[usize],
        sample_zstd: bool,
        expect_framed: bool,
        expected_num_items: Option<usize>,
    ) -> Result<Option<RawItemsBatch>, ChunkError> {
        let chunk = self.get_or_open(path)?;
        let header = chunk.ensure_header()?;

        match header.as_ref() {
            ChunkHeader::Classic {
                num_items,
                offsets,
                is_arrow_only,
            } => {
                if expect_framed {
                    return Err(ChunkError::Corrupt(format!(
                        "Chunk {path} is not a valid LDFZ01 framed zstd chunk (missing LDFZ01 magic)"
                    )));
                }
                if *is_arrow_only {
                    return Ok(None);
                }
                if let Some(exp) = expected_num_items {
                    if *num_items != exp {
                        return Err(ChunkError::Corrupt(format!(
                            "chunk item count ({num_items}) != expected ({exp}) for {path}"
                        )));
                    }
                }
                for &idx in item_indices {
                    if idx >= *num_items {
                        return Err(ChunkError::Bounds(format!(
                            "item index {idx} out of bounds for chunk with {num_items} items"
                        )));
                    }
                }
                if sample_zstd {
                    let raw = chunk.bytes();
                    let decoded: Result<Vec<Vec<u8>>, ChunkError> = if item_indices.len() >= 4 {
                        crate::ldv2::ldv2_rayon_pool().install(|| {
                            item_indices
                                .par_iter()
                                .map(|&idx| {
                                    let lo = offsets[idx] as usize;
                                    let hi = offsets[idx + 1] as usize;
                                    decompress_zstd_bounded(&raw[lo..hi], MAX_DECOMPRESSED_BYTES)
                                })
                                .collect()
                        })
                    } else {
                        item_indices
                            .iter()
                            .map(|&idx| {
                                let lo = offsets[idx] as usize;
                                let hi = offsets[idx + 1] as usize;
                                decompress_zstd_bounded(&raw[lo..hi], MAX_DECOMPRESSED_BYTES)
                            })
                            .collect()
                    };
                    Ok(Some(RawItemsBatch::Owned(decoded?)))
                } else {
                    let mut slices = Vec::with_capacity(item_indices.len());
                    for &idx in item_indices {
                        slices.push((offsets[idx] as usize, offsets[idx + 1] as usize));
                    }
                    Ok(Some(RawItemsBatch::MmapSlices { chunk, slices }))
                }
            }
            ChunkHeader::Framed {
                num_items,
                frame_rows,
                offsets,
                frames,
                ..
            } => {
                if let Some(exp) = expected_num_items {
                    if *num_items != exp {
                        return Err(ChunkError::Corrupt(format!(
                            "chunk framed item count ({num_items}) != expected ({exp}) for {path}"
                        )));
                    }
                }
                let n_frames = frames.len();
                let mut needed_frames: Vec<usize> = Vec::new();
                if n_frames <= 256 {
                    // O(1) stack bitset dedup (zero heap allocation, zero O(B*F) linear scans).
                    let mut seen = [0u64; 4];
                    let mut last_fi: Option<usize> = None;
                    for &idx in item_indices {
                        if idx >= *num_items {
                            return Err(ChunkError::Bounds(format!(
                                "item index {idx} out of bounds for framed chunk with {num_items} items"
                            )));
                        }
                        let fi = idx / *frame_rows;
                        if last_fi == Some(fi) {
                            continue;
                        }
                        let spec = frames.get(fi).ok_or_else(|| {
                            ChunkError::Corrupt(format!(
                                "computed frame index {fi} exceeds n_frames {n_frames}"
                            ))
                        })?;
                        let first = spec.first_item as usize;
                        let end_item = first + (spec.n_items as usize);
                        if idx < first || idx >= end_item {
                            return Err(ChunkError::Corrupt(format!(
                                "LDFZ01 frame {fi} covers [{first}..{end_item}), does not contain item {idx}"
                            )));
                        }
                        last_fi = Some(fi);
                        let word = fi >> 6;
                        let bit = 1u64 << (fi & 63);
                        if (seen[word] & bit) == 0 {
                            seen[word] |= bit;
                            needed_frames.push(fi);
                        }
                    }
                } else {
                    let mut seen = vec![false; n_frames];
                    for &idx in item_indices {
                        if idx >= *num_items {
                            return Err(ChunkError::Bounds(format!(
                                "item index {idx} out of bounds for framed chunk with {num_items} items"
                            )));
                        }
                        let fi = idx / *frame_rows;
                        let spec = frames.get(fi).ok_or_else(|| {
                            ChunkError::Corrupt(format!(
                                "computed frame index {fi} exceeds n_frames {n_frames}"
                            ))
                        })?;
                        let first = spec.first_item as usize;
                        let end_item = first + (spec.n_items as usize);
                        if idx < first || idx >= end_item {
                            return Err(ChunkError::Corrupt(format!(
                                "LDFZ01 frame {fi} covers [{first}..{end_item}), does not contain item {idx}"
                            )));
                        }
                        if !seen[fi] {
                            seen[fi] = true;
                            needed_frames.push(fi);
                        }
                    }
                }

                let frame_table = self.get_or_inflate_frames(&chunk, frames, &needed_frames)?;
                let mut entries = Vec::with_capacity(item_indices.len());
                if n_frames <= 4096 {
                    // Direct O(1) frame_idx -> frame_table slot lookup (zero per-item HashMap or Arc::clone).
                    let mut frame_to_slot = vec![u32::MAX; n_frames];
                    for (slot, &fi) in needed_frames.iter().enumerate() {
                        frame_to_slot[fi] = slot as u32;
                    }
                    for &idx in item_indices {
                        let fi = idx / *frame_rows;
                        let slot = frame_to_slot[fi] as usize;
                        let spec = &frames[fi];
                        let base = offsets[spec.first_item as usize] as usize;
                        let lo = (offsets[idx] as usize).checked_sub(base).ok_or_else(|| {
                            ChunkError::Corrupt("framed item offset precedes frame base".into())
                        })?;
                        let hi = (offsets[idx + 1] as usize)
                            .checked_sub(base)
                            .ok_or_else(|| {
                                ChunkError::Corrupt("framed item end precedes frame base".into())
                            })?;
                        let buf = &frame_table[slot];
                        if hi > buf.len() || lo > hi {
                            return Err(ChunkError::Corrupt(format!(
                                "framed item slice [{lo}..{hi}] out of frame len {}",
                                buf.len()
                            )));
                        }
                        entries.push((slot as u32, lo, hi));
                    }
                } else {
                    let mut frame_to_slot: HashMap<usize, u32> =
                        HashMap::with_capacity(needed_frames.len());
                    for (slot, &fi) in needed_frames.iter().enumerate() {
                        frame_to_slot.insert(fi, slot as u32);
                    }
                    for &idx in item_indices {
                        let fi = idx / *frame_rows;
                        let slot = *frame_to_slot.get(&fi).ok_or_else(|| {
                            ChunkError::Corrupt(format!("missing frame slot for frame {fi}"))
                        })? as usize;
                        let spec = &frames[fi];
                        let base = offsets[spec.first_item as usize] as usize;
                        let lo = (offsets[idx] as usize).checked_sub(base).ok_or_else(|| {
                            ChunkError::Corrupt("framed item offset precedes frame base".into())
                        })?;
                        let hi = (offsets[idx + 1] as usize)
                            .checked_sub(base)
                            .ok_or_else(|| {
                                ChunkError::Corrupt("framed item end precedes frame base".into())
                            })?;
                        let buf = &frame_table[slot];
                        if hi > buf.len() || lo > hi {
                            return Err(ChunkError::Corrupt(format!(
                                "framed item slice [{lo}..{hi}] out of frame len {}",
                                buf.len()
                            )));
                        }
                        entries.push((slot as u32, lo, hi));
                    }
                }
                Ok(Some(RawItemsBatch::FrameSlices {
                    frames: frame_table,
                    slices: entries,
                }))
            }
            ChunkHeader::RawOnly => {
                Err(ChunkError::Corrupt("chunk has no structured header".into()))
            }
        }
    }
}

pub enum RawItemsBatch {
    MmapSlices {
        chunk: Arc<CachedChunk>,
        slices: Vec<(usize, usize)>,
    },
    FrameSlices {
        frames: Vec<Arc<Vec<u8>>>,
        slices: Vec<(u32, usize, usize)>,
    },
    Owned(Vec<Vec<u8>>),
}

impl RawItemsBatch {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            RawItemsBatch::MmapSlices { slices, .. } => slices.len(),
            RawItemsBatch::FrameSlices { slices, .. } => slices.len(),
            RawItemsBatch::Owned(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, idx: usize) -> &[u8] {
        match self {
            RawItemsBatch::MmapSlices { chunk, slices } => {
                let (lo, hi) = slices[idx];
                &chunk.bytes()[lo..hi]
            }
            RawItemsBatch::FrameSlices { frames, slices } => {
                let (slot, lo, hi) = slices[idx];
                &frames[slot as usize][lo..hi]
            }
            RawItemsBatch::Owned(v) => &v[idx],
        }
    }
}

// ============================================================================
// Serializer / Field Header Parsing (matches serializers.py & constants.py)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldSpec {
    NoHeaderTensor { dtype_idx: u32, elem_size: usize },
    Tensor,
    NoHeaderNumpy { dtype_idx: u32, elem_size: usize },
    Numpy,
    Int,
    Float,
    Bool,
    Bytes,
    Str,
    Raw,
}

/// Canonical `_TORCH_DTYPES_MAPPING` index (`0..=20`, matching `litdata.constants`).
pub fn canonical_torch_dtype(idx: u32) -> Option<u32> {
    match idx {
        0 | 1 => Some(0),    // float32
        2 | 3 => Some(2),    // float64
        4 | 5 => Some(4),    // complex64
        6 | 7 => Some(6),    // complex128
        8 | 9 => Some(8),    // float16
        10 => Some(10),      // bfloat16
        11 => Some(11),      // uint8
        12 => Some(12),      // int8
        13 | 14 => Some(13), // int16
        15 | 16 => Some(15), // int32
        17 | 18 => Some(17), // int64
        19 => Some(19),      // bool
        20 => Some(20),      // uint16
        _ => None,
    }
}

pub fn torch_dtype_elem_size(idx: u32) -> Option<usize> {
    match canonical_torch_dtype(idx)? {
        0 => Some(4),
        2 => Some(8),
        4 => Some(8),
        6 => Some(16),
        8 | 10 | 13 | 20 => Some(2),
        11 | 12 | 19 => Some(1),
        15 => Some(4),
        17 => Some(8),
        _ => None,
    }
}

/// Byte size of `_NUMPY_DTYPES_MAPPING` numeric scalar types (`0..=13`).
pub fn numpy_dtype_elem_size(idx: u32) -> Option<usize> {
    match idx {
        0 | 4 | 13 => Some(1),      // i8, u8, bool
        1 | 5 | 8 => Some(2),       // i16, u16, f16
        2 | 6 | 9 => Some(4),       // i32, u32, f32
        3 | 7 | 10 | 11 => Some(8), // i64, u64, f64, c64
        12 => Some(16),             // c128
        _ => None,
    }
}

/// Map a `_NUMPY_DTYPES_MAPPING` index to canonical `_TORCH_DTYPES_MAPPING` index (for ring checks).
/// Note: `uint32` (6) and `uint64` (7) are not in `_TORCH_DTYPES_MAPPING`, so they return `None`.
pub fn numpy_to_canonical_torch_dtype(np_idx: u32) -> Option<u32> {
    match np_idx {
        0 => Some(12),  // i8
        1 => Some(13),  // i16
        2 => Some(15),  // i32
        3 => Some(17),  // i64
        4 => Some(11),  // u8
        5 => Some(20),  // u16
        8 => Some(8),   // f16
        9 => Some(0),   // f32
        10 => Some(2),  // f64
        11 => Some(4),  // c64
        12 => Some(6),  // c128
        13 => Some(19), // bool
        _ => None,
    }
}

pub fn parse_field_spec(s: &str) -> Result<FieldSpec, ChunkError> {
    if let Some(rest) = s.strip_prefix("no_header_tensor:") {
        let dtype_idx = rest
            .parse::<u32>()
            .map_err(|e| ChunkError::InvalidArg(format!("bad no_header_tensor spec {s:?}: {e}")))?;
        let elem_size = torch_dtype_elem_size(dtype_idx).ok_or_else(|| {
            ChunkError::InvalidArg(format!("unsupported torch dtype_idx {dtype_idx}"))
        })?;
        return Ok(FieldSpec::NoHeaderTensor {
            dtype_idx,
            elem_size,
        });
    }
    if let Some(rest) = s.strip_prefix("no_header_numpy:") {
        let dtype_idx = rest
            .parse::<u32>()
            .map_err(|e| ChunkError::InvalidArg(format!("bad no_header_numpy spec {s:?}: {e}")))?;
        let elem_size = numpy_dtype_elem_size(dtype_idx).ok_or_else(|| {
            ChunkError::InvalidArg(format!("unsupported numpy dtype_idx {dtype_idx}"))
        })?;
        return Ok(FieldSpec::NoHeaderNumpy {
            dtype_idx,
            elem_size,
        });
    }
    match s {
        "tensor" => Ok(FieldSpec::Tensor),
        "numpy" => Ok(FieldSpec::Numpy),
        "int" => Ok(FieldSpec::Int),
        "float" => Ok(FieldSpec::Float),
        "bool" => Ok(FieldSpec::Bool),
        "bytes" => Ok(FieldSpec::Bytes),
        "str" | "text" => Ok(FieldSpec::Str),
        "raw" => Ok(FieldSpec::Raw),
        other => Err(ChunkError::InvalidArg(format!(
            "unsupported field spec {other:?}"
        ))),
    }
}

/// Split a serialized PyTree item (`[u32; num_fields]` sizes followed by leaf bytes) into
/// `(start_offset, byte_len)` integer ranges relative to `item` (no pointer arithmetic).
#[inline]
pub fn split_pytree_item_ranges(
    item: &[u8],
    num_fields: usize,
) -> Result<Vec<(usize, usize)>, ChunkError> {
    let header_bytes = num_fields
        .checked_mul(4)
        .ok_or_else(|| ChunkError::Corrupt("num_fields overflow".into()))?;
    if item.len() < header_bytes {
        return Err(ChunkError::Corrupt(format!(
            "item payload ({} bytes) smaller than field header ({header_bytes} bytes)",
            item.len()
        )));
    }
    let mut out = Vec::with_capacity(num_fields);
    let mut cursor = header_bytes;
    for f in 0..num_fields {
        let sz = u32::from_le_bytes(item[f * 4..f * 4 + 4].try_into().unwrap()) as usize;
        let end = cursor
            .checked_add(sz)
            .ok_or_else(|| ChunkError::Corrupt("field end overflow".into()))?;
        if end > item.len() {
            return Err(ChunkError::Corrupt(format!(
                "field {f} slice [{cursor}..{end}] exceeds item len {}",
                item.len()
            )));
        }
        out.push((cursor, sz));
        cursor = end;
    }
    Ok(out)
}

/// Split a serialized PyTree item (`[u32; num_fields]` sizes followed by leaf bytes) into
/// `(start_offset, byte_len)` integer ranges written directly into `out` (zero heap allocation).
#[inline]
pub fn split_pytree_item_into(
    item: &[u8],
    num_fields: usize,
    out: &mut [(usize, usize)],
) -> Result<(), ChunkError> {
    let header_bytes = num_fields
        .checked_mul(4)
        .ok_or_else(|| ChunkError::Corrupt("num_fields overflow".into()))?;
    if item.len() < header_bytes {
        return Err(ChunkError::Corrupt(format!(
            "item payload ({} bytes) smaller than field header ({header_bytes} bytes)",
            item.len()
        )));
    }
    let mut field_off = header_bytes;
    for (f, slot) in out.iter_mut().take(num_fields).enumerate() {
        let sz = u32::from_le_bytes(item[f * 4..f * 4 + 4].try_into().unwrap()) as usize;
        let end = field_off
            .checked_add(sz)
            .ok_or_else(|| ChunkError::Corrupt("field end overflow".into()))?;
        if end > item.len() {
            return Err(ChunkError::Corrupt(format!(
                "field {f} slice [{field_off}..{end}] exceeds item len {}",
                item.len()
            )));
        }
        *slot = (field_off, sz);
        field_off = end;
    }
    Ok(())
}

/// Split a serialized PyTree item (`[u32; num_fields]` sizes followed by leaf bytes) into field slices.
#[inline]
pub fn split_pytree_item(item: &[u8], num_fields: usize) -> Result<Vec<&[u8]>, ChunkError> {
    let ranges = split_pytree_item_ranges(item, num_fields)?;
    Ok(ranges
        .into_iter()
        .map(|(start, len)| &item[start..start + len])
        .collect())
}

/// Validate a `TensorSerializer` leaf against an expected canonical torch dtype, shape, and
/// payload byte length WITHOUT allocating a `Vec<usize>` for the shape. Returns payload offset.
#[inline]
pub fn validate_tensor_leaf_shape(
    leaf: &[u8],
    expected_canonical: u32,
    expected_shape: &[usize],
    expected_payload_len: usize,
) -> Option<usize> {
    if leaf.len() < 8 {
        return None;
    }
    let dtype_idx = u32::from_be_bytes(leaf[0..4].try_into().unwrap());
    let rank = u32::from_be_bytes(leaf[4..8].try_into().unwrap()) as usize;
    if rank > MAX_TENSOR_RANK || rank != expected_shape.len() {
        return None;
    }
    if canonical_torch_dtype(dtype_idx) != Some(expected_canonical) {
        return None;
    }
    let elem_size = torch_dtype_elem_size(dtype_idx)?;
    let data_off = 8 + rank * 4;
    if data_off > leaf.len() {
        return None;
    }
    let mut numel: usize = 1;
    for d in 0..rank {
        let dim = u32::from_be_bytes(leaf[8 + d * 4..12 + d * 4].try_into().unwrap()) as usize;
        if dim != expected_shape[d] {
            return None;
        }
        numel = numel.checked_mul(dim)?;
    }
    if numel.checked_mul(elem_size)? != expected_payload_len {
        return None;
    }
    if leaf.len() - data_off != expected_payload_len {
        return None;
    }
    Some(data_off)
}

/// Validate a `NumpySerializer` leaf against an expected canonical torch dtype, shape, and
/// payload byte length WITHOUT allocating a `Vec<usize>` for the shape. Returns payload offset.
#[inline]
pub fn validate_numpy_leaf_shape(
    leaf: &[u8],
    expected_canonical: u32,
    expected_shape: &[usize],
    expected_payload_len: usize,
) -> Option<usize> {
    if leaf.len() < 8 {
        return None;
    }
    let dtype_idx = u32::from_ne_bytes(leaf[0..4].try_into().unwrap());
    let rank = u32::from_ne_bytes(leaf[4..8].try_into().unwrap()) as usize;
    if rank > MAX_TENSOR_RANK || rank != expected_shape.len() {
        return None;
    }
    if numpy_to_canonical_torch_dtype(dtype_idx) != Some(expected_canonical) {
        return None;
    }
    let elem_size = numpy_dtype_elem_size(dtype_idx)?;
    let data_off = 8 + rank * 4;
    if data_off > leaf.len() {
        return None;
    }
    let mut numel: usize = 1;
    for d in 0..rank {
        let dim = u32::from_ne_bytes(leaf[8 + d * 4..12 + d * 4].try_into().unwrap()) as usize;
        if dim != expected_shape[d] {
            return None;
        }
        numel = numel.checked_mul(dim)?;
    }
    if numel.checked_mul(elem_size)? != expected_payload_len {
        return None;
    }
    if leaf.len() - data_off != expected_payload_len {
        return None;
    }
    Some(data_off)
}

/// Parse `TensorSerializer` leaf (`>II` dtype_idx, rank + `>rank*I` shape + raw payload).
/// Returns `(dtype_idx, shape, payload_offset_within_leaf, payload_slice)`.
#[inline]
pub fn parse_tensor_leaf_with_offset(leaf: &[u8]) -> Result<ParsedLeafWithOffset<'_>, ChunkError> {
    if leaf.len() < 8 {
        return Err(ChunkError::Corrupt(
            "truncated TensorSerializer header".into(),
        ));
    }
    let dtype_idx = u32::from_be_bytes(leaf[0..4].try_into().unwrap());
    let rank = u32::from_be_bytes(leaf[4..8].try_into().unwrap()) as usize;
    if rank > MAX_TENSOR_RANK {
        return Err(ChunkError::Corrupt(format!(
            "TensorSerializer rank {rank} exceeds limit {MAX_TENSOR_RANK}"
        )));
    }
    let elem_size = torch_dtype_elem_size(dtype_idx).ok_or_else(|| {
        ChunkError::Corrupt(format!("unknown TensorSerializer dtype_idx {dtype_idx}"))
    })?;
    let data_off = 8 + rank * 4;
    if data_off > leaf.len() {
        return Err(ChunkError::Corrupt(
            "truncated TensorSerializer shape".into(),
        ));
    }
    let mut shape = Vec::with_capacity(rank);
    let mut numel: usize = 1;
    for d in 0..rank {
        let dim = u32::from_be_bytes(leaf[8 + d * 4..12 + d * 4].try_into().unwrap()) as usize;
        numel = numel
            .checked_mul(dim)
            .ok_or_else(|| ChunkError::Corrupt("TensorSerializer shape numel overflow".into()))?;
        shape.push(dim);
    }
    let expected_bytes = numel
        .checked_mul(elem_size)
        .ok_or_else(|| ChunkError::Corrupt("TensorSerializer byte size overflow".into()))?;
    let payload = &leaf[data_off..];
    if payload.len() != expected_bytes {
        return Err(ChunkError::Corrupt(format!(
            "TensorSerializer payload len {} != expected {expected_bytes}",
            payload.len()
        )));
    }
    Ok((dtype_idx, shape, data_off, payload))
}

/// Parse `TensorSerializer` leaf (`>II` dtype_idx, rank + `>rank*I` shape + raw payload).
#[inline]
pub fn parse_tensor_leaf(leaf: &[u8]) -> Result<(u32, Vec<usize>, &[u8]), ChunkError> {
    let (dt, sh, _, payload) = parse_tensor_leaf_with_offset(leaf)?;
    Ok((dt, sh, payload))
}

/// Parse `NumpySerializer` leaf (`=II` dtype_idx, rank + `=rank*I` shape + raw payload).
/// Returns `(dtype_idx, shape, payload_offset_within_leaf, payload_slice)`.
#[inline]
pub fn parse_numpy_leaf_with_offset(leaf: &[u8]) -> Result<ParsedLeafWithOffset<'_>, ChunkError> {
    if leaf.len() < 8 {
        return Err(ChunkError::Corrupt(
            "truncated NumpySerializer header".into(),
        ));
    }
    let dtype_idx = u32::from_ne_bytes(leaf[0..4].try_into().unwrap());
    let rank = u32::from_ne_bytes(leaf[4..8].try_into().unwrap()) as usize;
    if rank > MAX_TENSOR_RANK {
        return Err(ChunkError::Corrupt(format!(
            "NumpySerializer rank {rank} exceeds limit {MAX_TENSOR_RANK}"
        )));
    }
    let elem_size = numpy_dtype_elem_size(dtype_idx).ok_or_else(|| {
        ChunkError::Corrupt(format!("unsupported NumpySerializer dtype_idx {dtype_idx}"))
    })?;
    let data_off = 8 + rank * 4;
    if data_off > leaf.len() {
        return Err(ChunkError::Corrupt(
            "truncated NumpySerializer shape".into(),
        ));
    }
    let mut shape = Vec::with_capacity(rank);
    let mut numel: usize = 1;
    for d in 0..rank {
        let dim = u32::from_ne_bytes(leaf[8 + d * 4..12 + d * 4].try_into().unwrap()) as usize;
        numel = numel
            .checked_mul(dim)
            .ok_or_else(|| ChunkError::Corrupt("NumpySerializer shape numel overflow".into()))?;
        shape.push(dim);
    }
    let expected_bytes = numel
        .checked_mul(elem_size)
        .ok_or_else(|| ChunkError::Corrupt("NumpySerializer byte size overflow".into()))?;
    let payload = &leaf[data_off..];
    if payload.len() != expected_bytes {
        return Err(ChunkError::Corrupt(format!(
            "NumpySerializer payload len {} != expected {expected_bytes}",
            payload.len()
        )));
    }
    Ok((dtype_idx, shape, data_off, payload))
}

/// Parse `NumpySerializer` leaf (`=II` dtype_idx, rank + `=rank*I` shape + raw payload).
#[inline]
pub fn parse_numpy_leaf(leaf: &[u8]) -> Result<(u32, Vec<usize>, &[u8]), ChunkError> {
    let (dt, sh, _, payload) = parse_numpy_leaf_with_offset(leaf)?;
    Ok((dt, sh, payload))
}

// ============================================================================
// Tokens batch copy helpers (coalesced runs)
// ============================================================================

/// Coalesce consecutive relative block indices into `(start_rel, run_count, dst_row_idx)`.
fn coalesce_runs(rel_indices: &[usize]) -> Vec<(usize, usize, usize)> {
    if rel_indices.is_empty() {
        return Vec::new();
    }
    let mut runs = Vec::new();
    let mut run_start = rel_indices[0];
    let mut run_len = 1usize;
    let mut dst_row = 0usize;
    for (i, &rel) in rel_indices.iter().enumerate().skip(1) {
        if run_start.checked_add(run_len) == Some(rel) {
            run_len += 1;
        } else {
            runs.push((run_start, run_len, dst_row));
            run_start = rel;
            run_len = 1;
            dst_row = i;
        }
    }
    runs.push((run_start, run_len, dst_row));
    runs
}

/// Validate all source token block offsets against `src_len` BEFORE allocating or writing.
pub fn validate_token_block_indices(
    src_len: usize,
    header_offset: usize,
    block_bytes: usize,
    rel_indices: &[usize],
) -> Result<(), ChunkError> {
    if rel_indices.is_empty() {
        return Ok(());
    }
    if block_bytes == 0 {
        return Err(ChunkError::InvalidArg("block_bytes must be > 0".into()));
    }
    for &rel in rel_indices {
        let src_start = rel
            .checked_mul(block_bytes)
            .and_then(|o| o.checked_add(header_offset))
            .ok_or_else(|| ChunkError::Bounds("source token offset overflow".into()))?;
        let src_end = src_start
            .checked_add(block_bytes)
            .ok_or_else(|| ChunkError::Bounds("source token end overflow".into()))?;
        if src_end > src_len {
            return Err(ChunkError::Bounds(format!(
                "token block rel={rel} [{src_start}..{src_end}] exceeds chunk size {src_len}"
            )));
        }
    }
    Ok(())
}

/// Copy token blocks from `src` into a safe mutable destination byte slice.
pub fn copy_tokens_to_mut_slice(
    src: &[u8],
    header_offset: usize,
    block_bytes: usize,
    rel_indices: &[usize],
    dst: &mut [u8],
    dst_row_offset: usize,
) -> Result<usize, ChunkError> {
    // SAFETY: `dst` is a valid, unique mutable slice that cannot alias `src`.
    unsafe {
        copy_tokens_from_slice(
            src,
            header_offset,
            block_bytes,
            rel_indices,
            dst.as_mut_ptr(),
            dst.len(),
            dst_row_offset,
        )
    }
}

/// Copy token blocks from `src` into a caller-supplied raw writable buffer.
///
/// # Safety
/// When `rel_indices` is non-empty, `dst_ptr` must be valid for writes of `dst_len` bytes,
/// must not be concurrently accessed by another thread, and must not overlap `src`.
pub unsafe fn copy_tokens_from_slice(
    src: &[u8],
    header_offset: usize,
    block_bytes: usize,
    rel_indices: &[usize],
    dst_ptr: *mut u8,
    dst_len: usize,
    dst_row_offset: usize,
) -> Result<usize, ChunkError> {
    let n = rel_indices.len();
    if n == 0 {
        return Ok(0);
    }
    validate_token_block_indices(src.len(), header_offset, block_bytes, rel_indices)?;
    let dst_base = dst_row_offset
        .checked_mul(block_bytes)
        .ok_or_else(|| ChunkError::Bounds("dst_row_offset * block_bytes overflow".into()))?;
    let total_bytes = n
        .checked_mul(block_bytes)
        .ok_or_else(|| ChunkError::Bounds("batch byte count overflow".into()))?;
    let dst_end = dst_base
        .checked_add(total_bytes)
        .ok_or_else(|| ChunkError::Bounds("dst_end overflow".into()))?;
    if dst_end > dst_len {
        return Err(ChunkError::Bounds(format!(
            "destination buffer too small: need {dst_end} bytes, got {dst_len}"
        )));
    }
    if dst_ptr.is_null() {
        return Err(ChunkError::InvalidArg("dst_ptr is null".into()));
    }
    // Guard against overlapping source mmap and destination buffer.
    let src_lo = src.as_ptr() as usize;
    let src_hi = src_lo.saturating_add(src.len());
    let dst_lo = (dst_ptr as usize).saturating_add(dst_base);
    let dst_hi = dst_lo.saturating_add(total_bytes);
    if src_lo < dst_hi && dst_lo < src_hi {
        return Err(ChunkError::InvalidArg(
            "source chunk buffer overlaps destination buffer".into(),
        ));
    }

    let runs = coalesce_runs(rel_indices);
    // Keep memcpy sequential on the calling thread: DataLoader already runs multiple worker
    // threads in parallel, and waking a large Rayon pool for small memcpys causes futex contention.
    for (run_start, run_len, dst_row) in runs {
        let src_off = header_offset + run_start * block_bytes;
        let dst_off = dst_base + dst_row * block_bytes;
        let len = run_len * block_bytes;
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(src_off), dst_ptr.add(dst_off), len);
        }
    }
    Ok(n)
}

// ============================================================================
// Python bindings
// ============================================================================
#[cfg(feature = "python")]
pub mod py_bindings {
    use super::*;
    use crate::pybuf::{ranges_overlap, SendMutSlice, WritablePyBuf};
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PyString, PyTuple};
    use std::sync::OnceLock;

    type ItemByteRange = (usize, usize, usize);
    type ParsedLeafEntry = (u32, Vec<usize>, ItemByteRange);

    #[derive(Clone, Copy)]
    enum CopyKind {
        RawBytes,
        LeI64,
        LeF64,
        Bool,
    }

    #[derive(Clone, Copy)]
    struct CopyOp {
        rel: usize,
        len: usize,
        kind: CopyKind,
    }

    fn chunk_err_to_py(e: ChunkError) -> PyErr {
        match e {
            ChunkError::InvalidArg(s) | ChunkError::Bounds(s) => PyValueError::new_err(s),
            ChunkError::Io(s) | ChunkError::Corrupt(s) | ChunkError::Decompress(s) => {
                PyRuntimeError::new_err(s)
            }
        }
    }

    static GLOBAL_CACHE: OnceLock<Arc<ChunkCache>> = OnceLock::new();

    pub fn global_cache() -> Arc<ChunkCache> {
        Arc::clone(GLOBAL_CACHE.get_or_init(|| Arc::new(ChunkCache::default_cache())))
    }

    /// Copy uniform-stride slices from `raw_batch` into contiguous `dst`, coalescing adjacent
    /// source runs into single `copy_from_slice` calls (1 memcpy per contiguous run instead of B).
    #[inline]
    fn copy_uniform_ranges_coalesced(
        raw_batch: &RawItemsBatch,
        ranges: &[ItemByteRange],
        elem_bytes: usize,
        dst: &mut [u8],
    ) {
        let mut run_ptr: *const u8 = std::ptr::null();
        let mut run_dst: usize = 0;
        let mut run_len: usize = 0;
        for (i, &(b, rel, len)) in ranges.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let src_ptr = unsafe { raw_batch.get(b).as_ptr().add(rel) };
            let dst_off = i * elem_bytes;
            if run_len > 0 && src_ptr == unsafe { run_ptr.add(run_len) } {
                run_len += len;
            } else {
                if run_len > 0 {
                    let src = unsafe { std::slice::from_raw_parts(run_ptr, run_len) };
                    dst[run_dst..run_dst + run_len].copy_from_slice(src);
                }
                run_ptr = src_ptr;
                run_dst = dst_off;
                run_len = len;
            }
        }
        if run_len > 0 {
            let src = unsafe { std::slice::from_raw_parts(run_ptr, run_len) };
            dst[run_dst..run_dst + run_len].copy_from_slice(src);
        }
    }

    /// Copy one validated column `f` from `raw_batch` into its disjoint destination ring slice `dst_slice`,
    /// coalescing contiguous ascending `RawBytes` runs into single `memcpy` calls.
    #[inline]
    fn copy_pytree_field_column(
        raw_batch: &RawItemsBatch,
        ops: &[CopyOp],
        f: usize,
        num_fields: usize,
        batch_len: usize,
        start_row: usize,
        rb: usize,
        dst_slice: SendMutSlice,
    ) {
        let mut run_ptr: *const u8 = std::ptr::null();
        let mut run_dst_off: usize = 0;
        let mut run_len: usize = 0;

        for b in 0..batch_len {
            let item = raw_batch.get(b);
            let op = ops[b * num_fields + f];
            let dst_off = (start_row + b) * rb;
            match op.kind {
                CopyKind::RawBytes => {
                    if op.len > 0 {
                        let src_ptr = unsafe { item.as_ptr().add(op.rel) };
                        if run_len > 0 && src_ptr == unsafe { run_ptr.add(run_len) } {
                            run_len += op.len;
                        } else {
                            if run_len > 0 {
                                let src = unsafe { std::slice::from_raw_parts(run_ptr, run_len) };
                                unsafe { dst_slice.write_nonoverlapping(run_dst_off, src) };
                            }
                            run_ptr = src_ptr;
                            run_dst_off = dst_off;
                            run_len = op.len;
                        }
                    }
                }
                CopyKind::Bool => {
                    if run_len > 0 {
                        let src = unsafe { std::slice::from_raw_parts(run_ptr, run_len) };
                        unsafe { dst_slice.write_nonoverlapping(run_dst_off, src) };
                        run_len = 0;
                    }
                    let val = u8::from(item[op.rel] != 0);
                    unsafe { dst_slice.write_byte(dst_off, val) };
                }
                CopyKind::LeI64 => {
                    if run_len > 0 {
                        let src = unsafe { std::slice::from_raw_parts(run_ptr, run_len) };
                        unsafe { dst_slice.write_nonoverlapping(run_dst_off, src) };
                        run_len = 0;
                    }
                    let v = i64::from_le_bytes(item[op.rel..op.rel + 8].try_into().unwrap());
                    unsafe { dst_slice.write_nonoverlapping(dst_off, &v.to_ne_bytes()) };
                }
                CopyKind::LeF64 => {
                    if run_len > 0 {
                        let src = unsafe { std::slice::from_raw_parts(run_ptr, run_len) };
                        unsafe { dst_slice.write_nonoverlapping(run_dst_off, src) };
                        run_len = 0;
                    }
                    let v = f64::from_le_bytes(item[op.rel..op.rel + 8].try_into().unwrap());
                    unsafe { dst_slice.write_nonoverlapping(dst_off, &v.to_ne_bytes()) };
                }
            }
        }
        if run_len > 0 {
            let src = unsafe { std::slice::from_raw_parts(run_ptr, run_len) };
            unsafe { dst_slice.write_nonoverlapping(run_dst_off, src) };
        }
    }

    /// Decoded batch column referencing slices in `RawItemsBatch` so zero intermediate
    /// Rust byte/string copies are made before constructing Python objects.
    enum DecodedColumn {
        Ints(Vec<i64>),
        Floats(Vec<f64>),
        Bools(Vec<bool>),
        /// `(batch_idx, rel_offset, byte_len)` slices inside `RawItemsBatch`.
        Bytes(Vec<ItemByteRange>),
        Raw(Vec<ItemByteRange>),
        /// Pre-validated UTF-8 `(batch_idx, rel_offset, byte_len)` slices inside `RawItemsBatch`.
        Strings(Vec<ItemByteRange>),
        UniformTensor {
            dtype_idx: u32,
            shape: Vec<usize>,
            elem_bytes: usize,
            ranges: Vec<ItemByteRange>,
        },
        RaggedTensor(Vec<ParsedLeafEntry>),
        UniformNumpy {
            dtype_idx: u32,
            shape: Vec<usize>,
            elem_bytes: usize,
            ranges: Vec<ItemByteRange>,
        },
        RaggedNumpy(Vec<ParsedLeafEntry>),
    }

    #[pyclass(name = "ChunkReader", module = "litdata._litdata_rs")]
    pub struct PyChunkReader {
        cache: Arc<ChunkCache>,
    }

    #[pymethods]
    impl PyChunkReader {
        #[new]
        #[pyo3(signature = (max_chunks=128, max_frame_entries=64, max_frame_bytes=134_217_728))]
        pub fn new(max_chunks: usize, max_frame_entries: usize, max_frame_bytes: usize) -> Self {
            Self {
                cache: Arc::new(ChunkCache::new(
                    max_chunks,
                    max_frame_entries,
                    max_frame_bytes,
                )),
            }
        }

        pub fn evict(&self, path: &str) {
            self.cache.evict(path);
        }

        pub fn clear(&self) {
            self.cache.clear();
        }

        pub fn inspect_chunk<'py>(
            &self,
            py: Python<'py>,
            path: &str,
        ) -> PyResult<Bound<'py, PyDict>> {
            let chunk = self.cache.get_or_open(path).map_err(chunk_err_to_py)?;
            let header = chunk.ensure_header().map_err(chunk_err_to_py)?;
            let d = PyDict::new(py);
            d.set_item("file_size", chunk.bytes().len())?;
            match header.as_ref() {
                ChunkHeader::Classic {
                    num_items,
                    is_arrow_only,
                    ..
                } => {
                    d.set_item("kind", "classic")?;
                    d.set_item("num_items", *num_items)?;
                    d.set_item("is_arrow_only", *is_arrow_only)?;
                }
                ChunkHeader::Framed {
                    version,
                    flags,
                    num_items,
                    frame_rows,
                    frames,
                    ..
                } => {
                    d.set_item("kind", "framed")?;
                    d.set_item("version", *version)?;
                    d.set_item("flags", *flags)?;
                    d.set_item("num_items", *num_items)?;
                    d.set_item("frame_rows", *frame_rows)?;
                    d.set_item("n_frames", frames.len())?;
                }
                ChunkHeader::RawOnly => {
                    d.set_item("kind", "raw")?;
                }
            }
            Ok(d)
        }

        /// Copy a batch of token blocks directly into a caller-supplied writable buffer (GIL-free).
        #[pyo3(signature = (path, header_offset, block_bytes, rel_indices, dst_buf, dst_row_offset=0))]
        #[allow(clippy::too_many_arguments)]
        pub fn read_tokens_batch_into(
            &self,
            py: Python<'_>,
            path: &str,
            header_offset: usize,
            block_bytes: usize,
            rel_indices: Vec<usize>,
            dst_buf: &Bound<'_, PyAny>,
            dst_row_offset: usize,
        ) -> PyResult<usize> {
            read_tokens_batch_into_impl(
                py,
                &self.cache,
                path,
                header_offset,
                block_bytes,
                rel_indices,
                dst_buf,
                dst_row_offset,
            )
        }

        /// Read a batch of token blocks into a newly allocated contiguous `bytearray` (GIL-free).
        #[pyo3(signature = (path, header_offset, block_bytes, rel_indices))]
        pub fn read_tokens_batch<'py>(
            &self,
            py: Python<'py>,
            path: &str,
            header_offset: usize,
            block_bytes: usize,
            rel_indices: Vec<usize>,
        ) -> PyResult<Bound<'py, PyByteArray>> {
            read_tokens_batch_impl(
                py,
                &self.cache,
                path,
                header_offset,
                block_bytes,
                rel_indices,
            )
        }

        /// Direct GIL-free PyTree batch decode into caller-supplied writable slot buffers.
        #[pyo3(signature = (
            path,
            item_indices,
            field_specs,
            expected_dtypes,
            expected_shapes,
            row_bytes,
            dst_buffers,
            start_row=0,
            sample_zstd=false,
            expect_framed=false,
            expected_num_items=None
        ))]
        #[allow(clippy::too_many_arguments)]
        pub fn read_pytree_batch_into(
            &self,
            py: Python<'_>,
            path: &str,
            item_indices: Vec<usize>,
            field_specs: Vec<String>,
            expected_dtypes: Vec<i32>,
            expected_shapes: Vec<Vec<usize>>,
            row_bytes: Vec<usize>,
            dst_buffers: Vec<Bound<'_, PyAny>>,
            start_row: usize,
            sample_zstd: bool,
            expect_framed: bool,
            expected_num_items: Option<usize>,
        ) -> PyResult<bool> {
            read_pytree_batch_into_impl(
                py,
                &self.cache,
                path,
                item_indices,
                field_specs,
                expected_dtypes,
                expected_shapes,
                row_bytes,
                dst_buffers,
                start_row,
                sample_zstd,
                expect_framed,
                expected_num_items,
            )
        }

        /// GIL-free parallel PyTree batch reader returning columnar decoded fields.
        #[pyo3(signature = (
            path,
            item_indices,
            field_specs,
            sample_zstd=false,
            expect_framed=false,
            expected_num_items=None
        ))]
        #[allow(clippy::too_many_arguments)]
        pub fn read_pytree_items<'py>(
            &self,
            py: Python<'py>,
            path: &str,
            item_indices: Vec<usize>,
            field_specs: Vec<String>,
            sample_zstd: bool,
            expect_framed: bool,
            expected_num_items: Option<usize>,
        ) -> PyResult<Option<Bound<'py, PyList>>> {
            read_pytree_items_impl(
                py,
                &self.cache,
                path,
                item_indices,
                field_specs,
                sample_zstd,
                expect_framed,
                expected_num_items,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn read_tokens_batch_into_impl(
        py: Python<'_>,
        cache: &Arc<ChunkCache>,
        path: &str,
        header_offset: usize,
        block_bytes: usize,
        rel_indices: Vec<usize>,
        dst_buf: &Bound<'_, PyAny>,
        dst_row_offset: usize,
    ) -> PyResult<usize> {
        let wbuf = WritablePyBuf::acquire(dst_buf)?;
        let dst_slice = wbuf.as_send_slice();
        let cache_arc = Arc::clone(cache);
        let path_owned = path.to_string();

        let res = py.detach(move || -> Result<usize, ChunkError> {
            let dst = dst_slice;
            let chunk = cache_arc.get_or_open(&path_owned)?;
            // SAFETY: `wbuf` holds the pinned Py_buffer alive until after `py.detach` returns,
            // and `copy_tokens_from_slice` checks bounds and non-overlap against `chunk.bytes()`.
            unsafe {
                copy_tokens_from_slice(
                    chunk.bytes(),
                    header_offset,
                    block_bytes,
                    &rel_indices,
                    dst.as_mut_ptr(),
                    dst.len,
                    dst_row_offset,
                )
            }
        });
        drop(wbuf);
        res.map_err(chunk_err_to_py)
    }

    fn read_tokens_batch_impl<'py>(
        py: Python<'py>,
        cache: &Arc<ChunkCache>,
        path: &str,
        header_offset: usize,
        block_bytes: usize,
        rel_indices: Vec<usize>,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let total = rel_indices
            .len()
            .checked_mul(block_bytes)
            .ok_or_else(|| PyValueError::new_err("batch byte size overflow"))?;
        let cache_arc = Arc::clone(cache);
        let path_owned = path.to_string();
        let out = py
            .detach(move || -> Result<Vec<u8>, ChunkError> {
                let chunk = cache_arc.get_or_open(&path_owned)?;
                // Validate indices BEFORE allocating `vec![0u8; total]` so invalid requests
                // cannot trigger huge allocations.
                validate_token_block_indices(
                    chunk.bytes().len(),
                    header_offset,
                    block_bytes,
                    &rel_indices,
                )?;
                let mut buf = vec![0u8; total];
                copy_tokens_to_mut_slice(
                    chunk.bytes(),
                    header_offset,
                    block_bytes,
                    &rel_indices,
                    &mut buf,
                    0,
                )?;
                Ok(buf)
            })
            .map_err(chunk_err_to_py)?;
        Ok(PyByteArray::new(py, &out))
    }

    #[allow(clippy::too_many_arguments)]
    fn read_pytree_batch_into_impl(
        py: Python<'_>,
        cache: &Arc<ChunkCache>,
        path: &str,
        item_indices: Vec<usize>,
        field_specs_raw: Vec<String>,
        expected_dtypes: Vec<i32>,
        expected_shapes: Vec<Vec<usize>>,
        row_bytes: Vec<usize>,
        dst_buffers: Vec<Bound<'_, PyAny>>,
        start_row: usize,
        sample_zstd: bool,
        expect_framed: bool,
        expected_num_items: Option<usize>,
    ) -> PyResult<bool> {
        let num_fields = field_specs_raw.len();
        if expected_dtypes.len() != num_fields
            || expected_shapes.len() != num_fields
            || row_bytes.len() != num_fields
            || dst_buffers.len() != num_fields
        {
            return Err(PyValueError::new_err(
                "field_specs, expected_dtypes, expected_shapes, row_bytes, and dst_buffers must have equal length",
            ));
        }

        let specs: Vec<FieldSpec> = field_specs_raw
            .iter()
            .map(|s| parse_field_spec(s))
            .collect::<Result<_, _>>()
            .map_err(chunk_err_to_py)?;

        // Only fixed-size numeric/scalar fields can write directly into tensor ring buffers.
        for sp in &specs {
            match sp {
                FieldSpec::NoHeaderTensor { .. }
                | FieldSpec::Tensor
                | FieldSpec::NoHeaderNumpy { .. }
                | FieldSpec::Numpy
                | FieldSpec::Int
                | FieldSpec::Float
                | FieldSpec::Bool => {}
                _ => return Ok(false),
            }
        }

        let mut pinned_bufs: Vec<WritablePyBuf<'_>> = Vec::with_capacity(num_fields);
        let mut send_slices: Vec<SendMutSlice> = Vec::with_capacity(num_fields);
        for (f, buf_obj) in dst_buffers.iter().enumerate() {
            let wb = WritablePyBuf::acquire(buf_obj)?;
            let needed = start_row
                .checked_add(item_indices.len())
                .and_then(|rows| rows.checked_mul(row_bytes[f]))
                .ok_or_else(|| PyValueError::new_err("destination buffer offset overflow"))?;
            if needed > wb.len_bytes() {
                drop(wb);
                drop(pinned_bufs);
                return Ok(false);
            }
            send_slices.push(wb.as_send_slice());
            pinned_bufs.push(wb);
        }
        for (i, a) in send_slices.iter().enumerate() {
            for b in &send_slices[i + 1..] {
                if ranges_overlap(a.ptr, a.len, b.ptr, b.len) {
                    drop(pinned_bufs);
                    return Err(PyValueError::new_err(
                        "destination buffers must not alias one another",
                    ));
                }
            }
        }

        let cache_arc = Arc::clone(cache);
        let path_owned = path.to_string();

        let res = py.detach(move || -> Result<bool, ChunkError> {
            let Some(raw_batch) = cache_arc.fetch_raw_items(
                &path_owned,
                &item_indices,
                sample_zstd,
                expect_framed,
                expected_num_items,
            )?
            else {
                return Ok(false); // Arrow-only chunk -> fallback
            };

            let batch_len = raw_batch.len();
            if batch_len == 0 {
                return Ok(true);
            }

            // Pre-validate field specs once per batch (hoisted out of the O(batch_len * num_fields) loop).
            let mut expected_canonicals: Vec<Option<u32>> = Vec::with_capacity(num_fields);
            for &exp_dt in &expected_dtypes {
                expected_canonicals.push(if exp_dt >= 0 {
                    canonical_torch_dtype(exp_dt as u32)
                } else {
                    None
                });
            }
            for (f, sp) in specs.iter().enumerate() {
                let exp_canonical = expected_canonicals[f];
                let expected_rb = row_bytes[f];
                match *sp {
                    FieldSpec::NoHeaderTensor {
                        dtype_idx,
                        elem_size,
                    } => {
                        let shape_ok = expected_shapes[f].len() == 1
                            && expected_shapes[f][0]
                                .checked_mul(elem_size)
                                .is_some_and(|b| b == expected_rb);
                        if exp_canonical.is_none()
                            || canonical_torch_dtype(dtype_idx) != exp_canonical
                            || !shape_ok
                        {
                            return Ok(false);
                        }
                    }
                    FieldSpec::NoHeaderNumpy {
                        dtype_idx,
                        elem_size,
                    } => {
                        let shape_ok = expected_shapes[f].len() == 1
                            && expected_shapes[f][0]
                                .checked_mul(elem_size)
                                .is_some_and(|b| b == expected_rb);
                        if exp_canonical.is_none()
                            || numpy_to_canonical_torch_dtype(dtype_idx) != exp_canonical
                            || !shape_ok
                        {
                            return Ok(false);
                        }
                    }
                    FieldSpec::Tensor | FieldSpec::Numpy => {
                        if exp_canonical.is_none() {
                            return Ok(false);
                        }
                    }
                    FieldSpec::Int => {
                        if expected_rb != 8 || exp_canonical != Some(17) {
                            return Ok(false);
                        }
                    }
                    FieldSpec::Float => {
                        if expected_rb != 8 || exp_canonical != Some(2) {
                            return Ok(false);
                        }
                    }
                    FieldSpec::Bool => {
                        if expected_rb != 1 || exp_canonical != Some(19) {
                            return Ok(false);
                        }
                    }
                    _ => return Ok(false),
                }
            }

            // Check source-vs-destination overlap ONCE per backing buffer instead of per (row, field).
            let check_backing_overlap = |src_ptr: *const u8, src_len: usize| -> Result<(), ChunkError> {
                for dst in &send_slices {
                    if ranges_overlap(dst.as_mut_ptr() as *const u8, dst.len, src_ptr, src_len) {
                        return Err(ChunkError::InvalidArg(
                            "source chunk overlaps destination ring buffer".into(),
                        ));
                    }
                }
                Ok(())
            };
            match &raw_batch {
                RawItemsBatch::MmapSlices { chunk, .. } => {
                    let b = chunk.bytes();
                    check_backing_overlap(b.as_ptr(), b.len())?;
                }
                RawItemsBatch::FrameSlices { frames, .. } => {
                    for frame in frames {
                        check_backing_overlap(frame.as_ptr(), frame.len())?;
                    }
                }
                RawItemsBatch::Owned(items) => {
                    for item in items {
                        check_backing_overlap(item.as_ptr(), item.len())?;
                    }
                }
            }

            // Phase 1: validate every item's field headers & record flat CopyOps (single allocation).
            let total_ops = batch_len
                .checked_mul(num_fields)
                .ok_or_else(|| ChunkError::InvalidArg("batch op count overflow".into()))?;
            let mut ops: Vec<CopyOp> = Vec::with_capacity(total_ops);
            let mut row_ranges: Vec<(usize, usize)> = vec![(0usize, 0usize); num_fields];

            for b in 0..batch_len {
                let item = raw_batch.get(b);
                let base = ops.len();
                ops.resize(
                    base + num_fields,
                    CopyOp {
                        rel: 0,
                        len: 0,
                        kind: CopyKind::RawBytes,
                    },
                );
                split_pytree_item_into(item, num_fields, &mut row_ranges)?;
                let row_ops = &mut ops[base..base + num_fields];

                for (f, (op, &(leaf_start, leaf_len))) in
                    row_ops.iter_mut().zip(row_ranges.iter()).enumerate()
                {
                    let leaf = &item[leaf_start..leaf_start + leaf_len];
                    let expected_rb = row_bytes[f];
                    let exp_canonical = expected_canonicals[f].unwrap();

                    match specs[f] {
                        FieldSpec::NoHeaderTensor { .. } | FieldSpec::NoHeaderNumpy { .. } => {
                            if leaf_len != expected_rb {
                                return Ok(false);
                            }
                            op.kind = CopyKind::RawBytes;
                        }
                        FieldSpec::Tensor => {
                            let Some(payload_off) = validate_tensor_leaf_shape(
                                leaf,
                                exp_canonical,
                                &expected_shapes[f],
                                expected_rb,
                            ) else {
                                return Ok(false);
                            };
                            op.rel = leaf_start + payload_off;
                            op.len = expected_rb;
                            op.kind = CopyKind::RawBytes;
                        }
                        FieldSpec::Numpy => {
                            let Some(payload_off) = validate_numpy_leaf_shape(
                                leaf,
                                exp_canonical,
                                &expected_shapes[f],
                                expected_rb,
                            ) else {
                                return Ok(false);
                            };
                            op.rel = leaf_start + payload_off;
                            op.len = expected_rb;
                            op.kind = CopyKind::RawBytes;
                        }
                        FieldSpec::Int => {
                            if leaf_len != 8 {
                                return Ok(false);
                            }
                            op.len = 8;
                            op.kind = CopyKind::LeI64;
                        }
                        FieldSpec::Float => {
                            if leaf_len != 8 {
                                return Ok(false);
                            }
                            op.len = 8;
                            op.kind = CopyKind::LeF64;
                        }
                        FieldSpec::Bool => {
                            if leaf_len != 1 {
                                return Ok(false);
                            }
                            op.len = 1;
                            op.kind = CopyKind::Bool;
                        }
                        _ => return Ok(false),
                    }
                }
            }

            // Phase 2: column-major writes into destination ring buffers with contiguous RawBytes run
            // coalescing (kept on the calling thread to avoid Rayon wakeup contention across workers).
            for f in 0..num_fields {
                copy_pytree_field_column(
                    &raw_batch,
                    &ops,
                    f,
                    num_fields,
                    batch_len,
                    start_row,
                    row_bytes[f],
                    send_slices[f],
                );
            }

            Ok(true)
        });

        drop(pinned_bufs);
        res.map_err(chunk_err_to_py)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_pytree_items_impl<'py>(
        py: Python<'py>,
        cache: &Arc<ChunkCache>,
        path: &str,
        item_indices: Vec<usize>,
        field_specs_raw: Vec<String>,
        sample_zstd: bool,
        expect_framed: bool,
        expected_num_items: Option<usize>,
    ) -> PyResult<Option<Bound<'py, PyList>>> {
        let num_fields = field_specs_raw.len();
        let specs: Vec<FieldSpec> = field_specs_raw
            .iter()
            .map(|s| parse_field_spec(s))
            .collect::<Result<_, _>>()
            .map_err(chunk_err_to_py)?;

        let cache_arc = Arc::clone(cache);
        let path_owned = path.to_string();

        // Do ALL I/O, zstd decompression, field slicing, and UTF-8/header validation completely
        // GIL-free while keeping `raw_batch` alive so Python objects are constructed directly
        // from mmap/frame memory with zero intermediate Rust copies.
        let decoded_opt = py
            .detach(
                move || -> Result<Option<(RawItemsBatch, Vec<DecodedColumn>)>, ChunkError> {
                    let Some(raw_batch) = cache_arc.fetch_raw_items(
                        &path_owned,
                        &item_indices,
                        sample_zstd,
                        expect_framed,
                        expected_num_items,
                    )?
                    else {
                        return Ok(None);
                    };

                    let batch_len = raw_batch.len();
                    let mut cols: Vec<DecodedColumn> = Vec::with_capacity(num_fields);

                    // Pre-split all items into a single flat `(rel_offset, len)` array (1 alloc vs batch_len allocs).
                    let total_ranges = batch_len
                        .checked_mul(num_fields)
                        .ok_or_else(|| ChunkError::InvalidArg("split range count overflow".into()))?;
                    let mut split_ranges: Vec<(usize, usize)> = vec![(0usize, 0usize); total_ranges];
                    for b in 0..batch_len {
                        let item = raw_batch.get(b);
                        let row_start = b * num_fields;
                        split_pytree_item_into(
                            item,
                            num_fields,
                            &mut split_ranges[row_start..row_start + num_fields],
                        )?;
                    }

                    for (f, &spec) in specs.iter().enumerate() {
                        let col = match spec {
                            FieldSpec::Int => {
                                let mut vals = Vec::with_capacity(batch_len);
                                for b in 0..batch_len {
                                    let (rel, len) = split_ranges[b * num_fields + f];
                                    if len != 8 {
                                        return Err(ChunkError::Corrupt(format!(
                                            "IntegerSerializer field {f} len {len} != 8"
                                        )));
                                    }
                                    let leaf = &raw_batch.get(b)[rel..rel + 8];
                                    vals.push(i64::from_le_bytes(leaf.try_into().unwrap()));
                                }
                                DecodedColumn::Ints(vals)
                            }
                            FieldSpec::Float => {
                                let mut vals = Vec::with_capacity(batch_len);
                                for b in 0..batch_len {
                                    let (rel, len) = split_ranges[b * num_fields + f];
                                    if len != 8 {
                                        return Err(ChunkError::Corrupt(format!(
                                            "FloatSerializer field {f} len {len} != 8"
                                        )));
                                    }
                                    let leaf = &raw_batch.get(b)[rel..rel + 8];
                                    vals.push(f64::from_le_bytes(leaf.try_into().unwrap()));
                                }
                                DecodedColumn::Floats(vals)
                            }
                            FieldSpec::Bool => {
                                let mut vals = Vec::with_capacity(batch_len);
                                for b in 0..batch_len {
                                    let (rel, len) = split_ranges[b * num_fields + f];
                                    if len != 1 {
                                        return Err(ChunkError::Corrupt(format!(
                                            "BooleanSerializer field {f} len {len} != 1"
                                        )));
                                    }
                                    vals.push(raw_batch.get(b)[rel] != 0);
                                }
                                DecodedColumn::Bools(vals)
                            }
                            FieldSpec::Bytes => {
                                let mut ranges = Vec::with_capacity(batch_len);
                                for b in 0..batch_len {
                                    let (rel, len) = split_ranges[b * num_fields + f];
                                    ranges.push((b, rel, len));
                                }
                                DecodedColumn::Bytes(ranges)
                            }
                            FieldSpec::Raw => {
                                let mut ranges = Vec::with_capacity(batch_len);
                                for b in 0..batch_len {
                                    let (rel, len) = split_ranges[b * num_fields + f];
                                    ranges.push((b, rel, len));
                                }
                                DecodedColumn::Raw(ranges)
                            }
                            FieldSpec::Str => {
                                let mut ranges = Vec::with_capacity(batch_len);
                                for b in 0..batch_len {
                                    let (rel, len) = split_ranges[b * num_fields + f];
                                    let leaf = &raw_batch.get(b)[rel..rel + len];
                                    std::str::from_utf8(leaf).map_err(|e| {
                                        ChunkError::Corrupt(format!(
                                            "invalid UTF-8 in StringSerializer field {f}: {e}"
                                        ))
                                    })?;
                                    ranges.push((b, rel, len));
                                }
                                DecodedColumn::Strings(ranges)
                            }
                            FieldSpec::NoHeaderTensor {
                                dtype_idx,
                                elem_size,
                            } => {
                                if batch_len == 0 {
                                    DecodedColumn::UniformTensor {
                                        dtype_idx,
                                        shape: vec![0],
                                        elem_bytes: 0,
                                        ranges: Vec::new(),
                                    }
                                } else {
                                    let first_len = split_ranges[f].1;
                                    let uniform = (1..batch_len)
                                        .all(|b| split_ranges[b * num_fields + f].1 == first_len);
                                    if uniform && first_len.is_multiple_of(elem_size) {
                                        let ranges = (0..batch_len)
                                            .map(|b| {
                                                let (rel, len) = split_ranges[b * num_fields + f];
                                                (b, rel, len)
                                            })
                                            .collect();
                                        DecodedColumn::UniformTensor {
                                            dtype_idx,
                                            shape: vec![first_len / elem_size],
                                            elem_bytes: first_len,
                                            ranges,
                                        }
                                    } else {
                                        let mut items = Vec::with_capacity(batch_len);
                                        for b in 0..batch_len {
                                            let (rel, len) = split_ranges[b * num_fields + f];
                                            if !len.is_multiple_of(elem_size) {
                                                return Err(ChunkError::Corrupt(format!(
                                                    "NoHeaderTensor len {len} not divisible by elem_size {elem_size}"
                                                )));
                                            }
                                            items.push((
                                                dtype_idx,
                                                vec![len / elem_size],
                                                (b, rel, len),
                                            ));
                                        }
                                        DecodedColumn::RaggedTensor(items)
                                    }
                                }
                            }
                            FieldSpec::Tensor => {
                                if batch_len == 0 {
                                    DecodedColumn::RaggedTensor(Vec::new())
                                } else {
                                    let (rel0, len0) = split_ranges[f];
                                    let (dt0, sh0, p_off0, payload0) =
                                        parse_tensor_leaf_with_offset(&raw_batch.get(0)[rel0..rel0 + len0])?;
                                    let plen0 = payload0.len();
                                    let c0 = canonical_torch_dtype(dt0);
                                    let mut ranges = Vec::with_capacity(batch_len);
                                    ranges.push((0usize, rel0 + p_off0, plen0));
                                    let mut uniform = true;
                                    for b in 1..batch_len {
                                        let (rel, len) = split_ranges[b * num_fields + f];
                                        let leaf = &raw_batch.get(b)[rel..rel + len];
                                        if let Some(p_off) = validate_tensor_leaf_shape(
                                            leaf,
                                            c0.unwrap_or(u32::MAX),
                                            &sh0,
                                            plen0,
                                        ) {
                                            ranges.push((b, rel + p_off, plen0));
                                        } else {
                                            uniform = false;
                                            break;
                                        }
                                    }
                                    if uniform {
                                        DecodedColumn::UniformTensor {
                                            dtype_idx: dt0,
                                            shape: sh0,
                                            elem_bytes: plen0,
                                            ranges,
                                        }
                                    } else {
                                        let mut parsed: Vec<ParsedLeafEntry> =
                                            Vec::with_capacity(batch_len);
                                        parsed.push((dt0, sh0, (0usize, rel0 + p_off0, plen0)));
                                        for b in 1..batch_len {
                                            let (rel, len) = split_ranges[b * num_fields + f];
                                            let (dt, sh, p_off, payload) =
                                                parse_tensor_leaf_with_offset(&raw_batch.get(b)[rel..rel + len])?;
                                            parsed.push((dt, sh, (b, rel + p_off, payload.len())));
                                        }
                                        DecodedColumn::RaggedTensor(parsed)
                                    }
                                }
                            }
                            FieldSpec::NoHeaderNumpy {
                                dtype_idx,
                                elem_size,
                            } => {
                                if batch_len == 0 {
                                    DecodedColumn::UniformNumpy {
                                        dtype_idx,
                                        shape: vec![0],
                                        elem_bytes: 0,
                                        ranges: Vec::new(),
                                    }
                                } else {
                                    let first_len = split_ranges[f].1;
                                    let uniform = (1..batch_len)
                                        .all(|b| split_ranges[b * num_fields + f].1 == first_len);
                                    if uniform && first_len.is_multiple_of(elem_size) {
                                        let ranges = (0..batch_len)
                                            .map(|b| {
                                                let (rel, len) = split_ranges[b * num_fields + f];
                                                (b, rel, len)
                                            })
                                            .collect();
                                        DecodedColumn::UniformNumpy {
                                            dtype_idx,
                                            shape: vec![first_len / elem_size],
                                            elem_bytes: first_len,
                                            ranges,
                                        }
                                    } else {
                                        let mut items = Vec::with_capacity(batch_len);
                                        for b in 0..batch_len {
                                            let (rel, len) = split_ranges[b * num_fields + f];
                                            if !len.is_multiple_of(elem_size) {
                                                return Err(ChunkError::Corrupt(format!(
                                                    "NoHeaderNumpy len {len} not divisible by elem_size {elem_size}"
                                                )));
                                            }
                                            items.push((
                                                dtype_idx,
                                                vec![len / elem_size],
                                                (b, rel, len),
                                            ));
                                        }
                                        DecodedColumn::RaggedNumpy(items)
                                    }
                                }
                            }
                            FieldSpec::Numpy => {
                                if batch_len == 0 {
                                    DecodedColumn::RaggedNumpy(Vec::new())
                                } else {
                                    let (rel0, len0) = split_ranges[f];
                                    let (dt0, sh0, p_off0, payload0) =
                                        parse_numpy_leaf_with_offset(&raw_batch.get(0)[rel0..rel0 + len0])?;
                                    let plen0 = payload0.len();
                                    let c0 = numpy_to_canonical_torch_dtype(dt0);
                                    let mut ranges = Vec::with_capacity(batch_len);
                                    ranges.push((0usize, rel0 + p_off0, plen0));
                                    let mut uniform = true;
                                    for b in 1..batch_len {
                                        let (rel, len) = split_ranges[b * num_fields + f];
                                        let leaf = &raw_batch.get(b)[rel..rel + len];
                                        if let Some(p_off) = validate_numpy_leaf_shape(
                                            leaf,
                                            c0.unwrap_or(u32::MAX),
                                            &sh0,
                                            plen0,
                                        ) {
                                            ranges.push((b, rel + p_off, plen0));
                                        } else {
                                            uniform = false;
                                            break;
                                        }
                                    }
                                    if uniform {
                                        DecodedColumn::UniformNumpy {
                                            dtype_idx: dt0,
                                            shape: sh0,
                                            elem_bytes: plen0,
                                            ranges,
                                        }
                                    } else {
                                        let mut parsed: Vec<ParsedLeafEntry> =
                                            Vec::with_capacity(batch_len);
                                        parsed.push((dt0, sh0, (0usize, rel0 + p_off0, plen0)));
                                        for b in 1..batch_len {
                                            let (rel, len) = split_ranges[b * num_fields + f];
                                            let (dt, sh, p_off, payload) =
                                                parse_numpy_leaf_with_offset(&raw_batch.get(b)[rel..rel + len])?;
                                            parsed.push((dt, sh, (b, rel + p_off, payload.len())));
                                        }
                                        DecodedColumn::RaggedNumpy(parsed)
                                    }
                                }
                            }
                        };
                        cols.push(col);
                    }
                    Ok(Some((raw_batch, cols)))
                },
            )
            .map_err(chunk_err_to_py)?;

        let Some((raw_batch, cols)) = decoded_opt else {
            return Ok(None);
        };

        let out = PyList::empty(py);
        for col in cols {
            match col {
                DecodedColumn::Ints(v) => {
                    out.append(("int", v))?;
                }
                DecodedColumn::Floats(v) => {
                    out.append(("float", v))?;
                }
                DecodedColumn::Bools(v) => {
                    out.append(("bool", v))?;
                }
                DecodedColumn::Bytes(ranges) => {
                    let list = PyList::empty(py);
                    for (b, rel, len) in ranges {
                        list.append(PyBytes::new(py, &raw_batch.get(b)[rel..rel + len]))?;
                    }
                    out.append(("bytes", list))?;
                }
                DecodedColumn::Raw(ranges) => {
                    let list = PyList::empty(py);
                    for (b, rel, len) in ranges {
                        list.append(PyBytes::new(py, &raw_batch.get(b)[rel..rel + len]))?;
                    }
                    out.append(("raw", list))?;
                }
                DecodedColumn::Strings(ranges) => {
                    let list = PyList::empty(py);
                    for (b, rel, len) in ranges {
                        // Safety: UTF-8 was validated inside `py.detach` above.
                        let s = unsafe {
                            std::str::from_utf8_unchecked(&raw_batch.get(b)[rel..rel + len])
                        };
                        list.append(PyString::new(py, s))?;
                    }
                    out.append(("str", list))?;
                }
                DecodedColumn::UniformTensor {
                    dtype_idx,
                    shape,
                    elem_bytes,
                    ranges,
                } => {
                    let sh_tuple = PyTuple::new(py, shape)?;
                    let total_bytes = ranges
                        .len()
                        .checked_mul(elem_bytes)
                        .ok_or_else(|| PyValueError::new_err("uniform tensor size overflow"))?;
                    let ba = if total_bytes == 0 {
                        PyByteArray::new(py, &[])
                    } else {
                        PyByteArray::new_with(py, total_bytes, |dst| {
                            copy_uniform_ranges_coalesced(&raw_batch, &ranges, elem_bytes, dst);
                            Ok(())
                        })?
                    };
                    out.append(("uniform_tensor", dtype_idx, sh_tuple, ba))?;
                }
                DecodedColumn::RaggedTensor(items) => {
                    let list = PyList::empty(py);
                    for (dt, sh, (b, rel, len)) in items {
                        let sh_tuple = PyTuple::new(py, sh)?;
                        let ba = PyByteArray::new(py, &raw_batch.get(b)[rel..rel + len]);
                        list.append((dt, sh_tuple, ba))?;
                    }
                    out.append(("ragged_tensor", list))?;
                }
                DecodedColumn::UniformNumpy {
                    dtype_idx,
                    shape,
                    elem_bytes,
                    ranges,
                } => {
                    let sh_tuple = PyTuple::new(py, shape)?;
                    let total_bytes = ranges
                        .len()
                        .checked_mul(elem_bytes)
                        .ok_or_else(|| PyValueError::new_err("uniform numpy size overflow"))?;
                    let ba = if total_bytes == 0 {
                        PyByteArray::new(py, &[])
                    } else {
                        PyByteArray::new_with(py, total_bytes, |dst| {
                            copy_uniform_ranges_coalesced(&raw_batch, &ranges, elem_bytes, dst);
                            Ok(())
                        })?
                    };
                    out.append(("uniform_numpy", dtype_idx, sh_tuple, ba))?;
                }
                DecodedColumn::RaggedNumpy(items) => {
                    let list = PyList::empty(py);
                    for (dt, sh, (b, rel, len)) in items {
                        let sh_tuple = PyTuple::new(py, sh)?;
                        let ba = PyByteArray::new(py, &raw_batch.get(b)[rel..rel + len]);
                        list.append((dt, sh_tuple, ba))?;
                    }
                    out.append(("ragged_numpy", list))?;
                }
            }
        }
        Ok(Some(out))
    }

    // Module-level convenience functions backed by the process-global fork-safe cache.

    #[pyfunction]
    #[pyo3(signature = (path, header_offset, block_bytes, rel_indices, dst_buf, dst_row_offset=0))]
    pub fn read_tokens_batch_into(
        py: Python<'_>,
        path: &str,
        header_offset: usize,
        block_bytes: usize,
        rel_indices: Vec<usize>,
        dst_buf: &Bound<'_, PyAny>,
        dst_row_offset: usize,
    ) -> PyResult<usize> {
        let cache = global_cache();
        read_tokens_batch_into_impl(
            py,
            &cache,
            path,
            header_offset,
            block_bytes,
            rel_indices,
            dst_buf,
            dst_row_offset,
        )
    }

    #[pyfunction]
    #[pyo3(signature = (path, header_offset, block_bytes, rel_indices))]
    pub fn read_tokens_batch<'py>(
        py: Python<'py>,
        path: &str,
        header_offset: usize,
        block_bytes: usize,
        rel_indices: Vec<usize>,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let cache = global_cache();
        read_tokens_batch_impl(py, &cache, path, header_offset, block_bytes, rel_indices)
    }

    #[pyfunction]
    #[pyo3(signature = (
        path,
        item_indices,
        field_specs,
        expected_dtypes,
        expected_shapes,
        row_bytes,
        dst_buffers,
        start_row=0,
        sample_zstd=false,
        expect_framed=false,
        expected_num_items=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn read_pytree_batch_into(
        py: Python<'_>,
        path: &str,
        item_indices: Vec<usize>,
        field_specs: Vec<String>,
        expected_dtypes: Vec<i32>,
        expected_shapes: Vec<Vec<usize>>,
        row_bytes: Vec<usize>,
        dst_buffers: Vec<Bound<'_, PyAny>>,
        start_row: usize,
        sample_zstd: bool,
        expect_framed: bool,
        expected_num_items: Option<usize>,
    ) -> PyResult<bool> {
        let cache = global_cache();
        read_pytree_batch_into_impl(
            py,
            &cache,
            path,
            item_indices,
            field_specs,
            expected_dtypes,
            expected_shapes,
            row_bytes,
            dst_buffers,
            start_row,
            sample_zstd,
            expect_framed,
            expected_num_items,
        )
    }

    #[pyfunction]
    #[pyo3(signature = (
        path,
        item_indices,
        field_specs,
        sample_zstd=false,
        expect_framed=false,
        expected_num_items=None
    ))]
    pub fn read_pytree_items<'py>(
        py: Python<'py>,
        path: &str,
        item_indices: Vec<usize>,
        field_specs: Vec<String>,
        sample_zstd: bool,
        expect_framed: bool,
        expected_num_items: Option<usize>,
    ) -> PyResult<Option<Bound<'py, PyList>>> {
        let cache = global_cache();
        read_pytree_items_impl(
            py,
            &cache,
            path,
            item_indices,
            field_specs,
            sample_zstd,
            expect_framed,
            expected_num_items,
        )
    }

    #[pyfunction]
    pub fn evict_chunk(path: &str) {
        global_cache().evict(path);
    }

    #[pyfunction]
    pub fn clear_chunk_cache() {
        global_cache().clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::{build_classic_chunk_bytes, build_framed_zstd_chunk_bytes};
    use std::io::Write;

    #[test]
    fn test_classic_header_parse_and_corruption_checks() {
        let items: Vec<Vec<u8>> = vec![b"hello".to_vec(), b"world!".to_vec(), b"123".to_vec()];
        let bytes = build_classic_chunk_bytes(&items).unwrap();
        let hdr = parse_chunk_header(&bytes).unwrap();
        match hdr {
            ChunkHeader::Classic {
                num_items,
                offsets,
                is_arrow_only,
            } => {
                assert_eq!(num_items, 3);
                assert!(!is_arrow_only);
                assert_eq!(&bytes[offsets[0] as usize..offsets[1] as usize], b"hello");
                assert_eq!(&bytes[offsets[1] as usize..offsets[2] as usize], b"world!");
                assert_eq!(&bytes[offsets[2] as usize..offsets[3] as usize], b"123");
            }
            _ => panic!("expected classic header"),
        }

        // Truncated file
        assert!(parse_chunk_header(&bytes[..4]).is_err());
        // Overflowing num_items
        let mut bad_num = vec![0xFFu8; 16];
        bad_num[0..4].copy_from_slice(&0xFFFF_FFFEu32.to_le_bytes());
        assert!(parse_chunk_header(&bad_num).is_err());
        // offsets[0] overlapping header table (< 20 bytes)
        let mut bad_first = bytes.clone();
        bad_first[4..8].copy_from_slice(&4u32.to_le_bytes());
        assert!(parse_chunk_header(&bad_first).is_err());
        // Non-monotonic offsets
        let mut bad_mono = bytes.clone();
        bad_mono[8..12].copy_from_slice(&5u32.to_le_bytes());
        assert!(parse_chunk_header(&bad_mono).is_err());
        // Out-of-bounds offset
        let mut bad_oob = bytes.clone();
        bad_oob[12..16].copy_from_slice(&(bytes.len() as u32 + 99).to_le_bytes());
        assert!(parse_chunk_header(&bad_oob).is_err());
    }

    #[test]
    fn test_framed_zstd_parse_inflate_and_corruption_checks() {
        let items: Vec<Vec<u8>> = (0..50)
            .map(|i| {
                format!("sample-payload-{i:04}-repeated-data-xyz")
                    .repeat(8)
                    .into_bytes()
            })
            .collect();
        let bytes = build_framed_zstd_chunk_bytes(&items, 12, 3).unwrap();
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();
        tmp.flush().unwrap();

        let cache = ChunkCache::default_cache();
        let batch = cache
            .fetch_raw_items(
                tmp.path().to_str().unwrap(),
                &[0, 11, 12, 25, 49],
                false,
                true,
                Some(50),
            )
            .unwrap()
            .unwrap();
        assert_eq!(batch.len(), 5);
        assert_eq!(batch.get(0), &items[0][..]);
        assert_eq!(batch.get(1), &items[11][..]);
        assert_eq!(batch.get(2), &items[12][..]);
        assert_eq!(batch.get(3), &items[25][..]);
        assert_eq!(batch.get(4), &items[49][..]);

        // Corrupt the compressed payload bytes -> clean Decompress error, no panic
        let mut corrupt = bytes.clone();
        let last = corrupt.len() - 5;
        corrupt[last] ^= 0xFF;
        corrupt[last - 1] ^= 0xAA;
        let mut tmp_bad = tempfile::NamedTempFile::new().unwrap();
        tmp_bad.write_all(&corrupt).unwrap();
        tmp_bad.flush().unwrap();
        assert!(cache
            .fetch_raw_items(
                tmp_bad.path().to_str().unwrap(),
                &[49],
                false,
                true,
                Some(50)
            )
            .is_err());

        // Corrupt frame 0 descriptor so it covers [1..12) instead of [0..12) -> item 0 rejected!
        let mut bad_range = bytes.clone();
        let desc0_off = FRAMED_PREFIX_LEN + (50 + 1) * 4;
        // Shift first_item from 0 -> 1, n_items from 12 -> 11, and update uncompressed_len accordingly.
        let o1 = u32::from_le_bytes(
            bad_range[FRAMED_PREFIX_LEN + 4..FRAMED_PREFIX_LEN + 8]
                .try_into()
                .unwrap(),
        );
        let o12 = u32::from_le_bytes(
            bad_range[FRAMED_PREFIX_LEN + 12 * 4..FRAMED_PREFIX_LEN + 13 * 4]
                .try_into()
                .unwrap(),
        );
        bad_range[desc0_off..desc0_off + 4].copy_from_slice(&1u32.to_le_bytes());
        bad_range[desc0_off + 4..desc0_off + 8].copy_from_slice(&11u32.to_le_bytes());
        bad_range[desc0_off + 20..desc0_off + 24].copy_from_slice(&(o12 - o1).to_le_bytes());
        let mut tmp_range = tempfile::NamedTempFile::new().unwrap();
        tmp_range.write_all(&bad_range).unwrap();
        tmp_range.flush().unwrap();
        assert!(cache
            .fetch_raw_items(
                tmp_range.path().to_str().unwrap(),
                &[0],
                false,
                true,
                Some(50)
            )
            .is_err());

        // Truncated header -> clean Corrupt error
        assert!(parse_framed_header(&bytes[..20]).is_err());
        // Wrong version -> clean Corrupt error
        let mut bad_ver = bytes.clone();
        bad_ver[8..10].copy_from_slice(&99u16.to_le_bytes());
        assert!(parse_framed_header(&bad_ver).is_err());
    }

    #[test]
    fn test_frame_cache_respects_small_byte_cap_and_rewrite_invalidation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunk.bin");
        let p_str = path.to_str().unwrap();

        let items1: Vec<Vec<u8>> = (0..8)
            .map(|i| format!("version-one-item-{i:02}").repeat(32).into_bytes())
            .collect();
        let bytes1 = build_framed_zstd_chunk_bytes(&items1, 4, 1).unwrap();
        std::fs::write(&path, &bytes1).unwrap();

        // Tight cap smaller than 1 frame -> must NOT silently clamp to 1 MiB!
        let cache = ChunkCache::new(4, 4, 256);
        let b1 = cache
            .fetch_raw_items(p_str, &[0, 7], false, true, Some(8))
            .unwrap()
            .unwrap();
        assert_eq!(b1.get(0), &items1[0][..]);
        assert_eq!(b1.get(1), &items1[7][..]);
        {
            let rd = cache.frames.read().unwrap();
            assert!(rd.cur_bytes <= 256);
            assert!(rd.entries.is_empty());
        }
        drop(cache);

        // Rewrite file in-place with different content and verify stale mmap/frames are invalidated.
        let cache2 = ChunkCache::new(4, 8, 64 * 1024);
        let _ = cache2
            .fetch_raw_items(p_str, &[0], false, true, Some(8))
            .unwrap()
            .unwrap();
        let items2: Vec<Vec<u8>> = (0..8)
            .map(|i| {
                format!("version-TWO-longer-item-{i:02}")
                    .repeat(40)
                    .into_bytes()
            })
            .collect();
        let bytes2 = build_framed_zstd_chunk_bytes(&items2, 4, 1).unwrap();
        // Windows forbids overwriting a file while an active memory-mapped section is open
        // (`ERROR_USER_MAPPED_FILE` / os error 1224); clear cached mappings first on Windows.
        #[cfg(windows)]
        cache2.clear();
        std::fs::write(&path, &bytes2).unwrap();
        let b2 = cache2
            .fetch_raw_items(p_str, &[0, 7], false, true, Some(8))
            .unwrap()
            .unwrap();
        assert_eq!(b2.get(0), &items2[0][..]);
        assert_eq!(b2.get(1), &items2[7][..]);
    }

    #[test]
    fn test_tensor_and_numpy_leaf_parsing() {
        // TensorSerializer: BE dtype=0 (f32), rank=2, shape=(2, 3), 24 payload bytes
        let mut leaf = Vec::new();
        leaf.extend_from_slice(&0u32.to_be_bytes());
        leaf.extend_from_slice(&2u32.to_be_bytes());
        leaf.extend_from_slice(&2u32.to_be_bytes());
        leaf.extend_from_slice(&3u32.to_be_bytes());
        leaf.extend_from_slice(&[7u8; 24]);
        let (dt, sh, payload) = parse_tensor_leaf(&leaf).unwrap();
        assert_eq!(dt, 0);
        assert_eq!(sh, vec![2, 3]);
        assert_eq!(payload.len(), 24);

        // Unsupported dtype_idx 21 (absent from _TORCH_DTYPES_MAPPING) rejected cleanly
        let mut bad_dt = leaf.clone();
        bad_dt[0..4].copy_from_slice(&21u32.to_be_bytes());
        assert!(parse_tensor_leaf(&bad_dt).is_err());

        // Bogus rank -> clean error, never panics
        let mut bad_rank = leaf.clone();
        bad_rank[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_be_bytes());
        assert!(parse_tensor_leaf(&bad_rank).is_err());

        // NumpySerializer: native dtype=9 (f32), rank=1, shape=(4,), 16 payload bytes
        let mut np_leaf = Vec::new();
        np_leaf.extend_from_slice(&9u32.to_ne_bytes());
        np_leaf.extend_from_slice(&1u32.to_ne_bytes());
        np_leaf.extend_from_slice(&4u32.to_ne_bytes());
        np_leaf.extend_from_slice(&[3u8; 16]);
        let (ndt, nsh, npayload) = parse_numpy_leaf(&np_leaf).unwrap();
        assert_eq!(ndt, 9);
        assert_eq!(nsh, vec![4]);
        assert_eq!(npayload.len(), 16);
    }

    #[test]
    fn test_tokens_copy_coalescing_and_bounds() {
        let header_off = 16usize;
        let block_bytes = 8usize;
        let mut chunk = vec![0u8; header_off + 10 * block_bytes];
        for i in 0..10u64 {
            let off = header_off + (i as usize) * block_bytes;
            chunk[off..off + 8].copy_from_slice(&(i + 100).to_le_bytes());
        }
        let mut dst = vec![0u8; 6 * block_bytes];
        let written = copy_tokens_to_mut_slice(
            &chunk,
            header_off,
            block_bytes,
            &[1, 2, 3, 7, 8],
            &mut dst,
            1,
        )
        .unwrap();
        assert_eq!(written, 5);
        for (slot, expected) in [0u64, 101, 102, 103, 107, 108].into_iter().enumerate() {
            let v = u64::from_le_bytes(dst[slot * 8..(slot + 1) * 8].try_into().unwrap());
            assert_eq!(v, expected);
        }
        // Out of bounds index rejected cleanly
        assert!(
            copy_tokens_to_mut_slice(&chunk, header_off, block_bytes, &[10], &mut dst, 0).is_err()
        );
        // Destination too small rejected cleanly
        assert!(copy_tokens_to_mut_slice(
            &chunk,
            header_off,
            block_bytes,
            &[0, 1, 2, 3],
            &mut dst,
            3
        )
        .is_err());
        // Overlapping src and dst rejected cleanly
        let overlap_res = unsafe {
            copy_tokens_from_slice(
                &chunk,
                header_off,
                block_bytes,
                &[0],
                chunk.as_ptr() as *mut u8,
                chunk.len(),
                0,
            )
        };
        assert!(overlap_res.is_err());
    }

    #[test]
    fn test_sample_zstd_roundtrip_and_bomb_cap() {
        let plain: Vec<Vec<u8>> = (0..10)
            .map(|i| format!("sample-zstd-item-{i}").repeat(16).into_bytes())
            .collect();
        let compressed: Vec<Vec<u8>> = plain
            .iter()
            .map(|p| zstd::bulk::compress(p, 1).unwrap())
            .collect();
        let bytes = build_classic_chunk_bytes(&compressed).unwrap();
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();
        tmp.flush().unwrap();

        let cache = ChunkCache::default_cache();
        let batch = cache
            .fetch_raw_items(
                tmp.path().to_str().unwrap(),
                &[0, 4, 9],
                true,
                false,
                Some(10),
            )
            .unwrap()
            .unwrap();
        assert_eq!(batch.get(0), &plain[0][..]);
        assert_eq!(batch.get(1), &plain[4][..]);
        assert_eq!(batch.get(2), &plain[9][..]);

        // Decompression bomb cap enforcement
        let big = vec![b'A'; 64 * 1024];
        let comp_big = zstd::bulk::compress(&big, 1).unwrap();
        assert!(decompress_zstd_bounded(&comp_big, 1024).is_err());
        assert!(decompress_zstd_exact(&comp_big, 1024).is_err());

        // Truncated item payload for split_pytree_item
        assert!(split_pytree_item(&[0u8; 3], 2).is_err());
        // Field length exceeds item payload
        let mut bad_item = Vec::new();
        bad_item.extend_from_slice(&100u32.to_le_bytes());
        bad_item.extend_from_slice(&[1, 2, 3]);
        assert!(split_pytree_item(&bad_item, 1).is_err());
    }

    #[test]
    fn test_zero_alloc_leaf_validation_and_large_framed_dedup() {
        // 1. Zero-alloc TensorSerializer & NumpySerializer shape validation parity
        let mut t_leaf = Vec::new();
        t_leaf.extend_from_slice(&1u32.to_be_bytes()); // dtype_idx=1 -> canonical 0 (f32)
        t_leaf.extend_from_slice(&2u32.to_be_bytes());
        t_leaf.extend_from_slice(&4u32.to_be_bytes());
        t_leaf.extend_from_slice(&8u32.to_be_bytes());
        t_leaf.extend_from_slice(&[0u8; 4 * 8 * 4]);
        assert_eq!(validate_tensor_leaf_shape(&t_leaf, 0, &[4, 8], 128), Some(16));
        assert_eq!(validate_tensor_leaf_shape(&t_leaf, 0, &[4, 7], 128), None);
        assert_eq!(validate_tensor_leaf_shape(&t_leaf, 0, &[4], 128), None);
        assert_eq!(validate_tensor_leaf_shape(&t_leaf, 2, &[4, 8], 128), None);
        assert_eq!(validate_tensor_leaf_shape(&t_leaf, 0, &[4, 8], 124), None);

        let mut n_leaf = Vec::new();
        n_leaf.extend_from_slice(&9u32.to_ne_bytes()); // numpy dtype_idx=9 -> canonical 0 (f32)
        n_leaf.extend_from_slice(&2u32.to_ne_bytes());
        n_leaf.extend_from_slice(&3u32.to_ne_bytes());
        n_leaf.extend_from_slice(&5u32.to_ne_bytes());
        n_leaf.extend_from_slice(&[0u8; 3 * 5 * 4]);
        assert_eq!(validate_numpy_leaf_shape(&n_leaf, 0, &[3, 5], 60), Some(16));
        assert_eq!(validate_numpy_leaf_shape(&n_leaf, 0, &[3, 6], 60), None);
        assert_eq!(validate_numpy_leaf_shape(&n_leaf, 2, &[3, 5], 60), None);

        // 2. Zero-alloc split_pytree_item_into across 10 fields
        let mut raw_item = Vec::new();
        for i in 0..10u32 {
            raw_item.extend_from_slice(&(i + 1).to_le_bytes());
        }
        for i in 0..10u8 {
            raw_item.extend(std::iter::repeat_n(i, (i + 1) as usize));
        }
        let mut out = [(0usize, 0usize); 10];
        split_pytree_item_into(&raw_item, 10, &mut out).unwrap();
        let mut expected_off = 40usize;
        for (i, &(rel, len)) in out.iter().enumerate() {
            assert_eq!(rel, expected_off);
            assert_eq!(len, i + 1);
            expected_off += len;
        }

        // 3. Large (> 4 MiB prealloc cap) zstd streaming TLS exact + multi-frame + > 256 frames dedup
        let big_plain = vec![0x5Au8; 5 * 1024 * 1024];
        let big_comp = zstd::bulk::compress(&big_plain, 1).unwrap();
        let inflated = decompress_zstd_exact(&big_comp, big_plain.len()).unwrap();
        assert_eq!(inflated, big_plain);
        // Truncated stream rejected cleanly without infinite loop or panic
        assert!(decompress_zstd_exact(&big_comp[..big_comp.len() / 2], big_plain.len()).is_err());
        // Multi-frame concatenated zstd stream inflated to exact sum
        let p1 = vec![0x11u8; 4096];
        let p2 = vec![0x22u8; 8192];
        let mut multi = zstd::bulk::compress(&p1, 1).unwrap();
        multi.extend_from_slice(&zstd::bulk::compress(&p2, 1).unwrap());
        let mut expected_multi = p1;
        expected_multi.extend_from_slice(&p2);
        assert_eq!(
            decompress_zstd_exact(&multi, expected_multi.len()).unwrap(),
            expected_multi
        );

        // > 256 frames (300 frames x 2 items) exercises Vec<bool> frame dedup & compact FrameSlices
        let items: Vec<Vec<u8>> = (0..600)
            .map(|i| format!("frame-item-{i:04}-payload").into_bytes())
            .collect();
        let bytes = build_framed_zstd_chunk_bytes(&items, 2, 1).unwrap();
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();
        tmp.flush().unwrap();
        let cache = ChunkCache::default_cache();
        let mut indices: Vec<usize> = (0..300).map(|k| (k * 2) + (k % 2)).collect();
        indices.reverse();
        let batch = cache
            .fetch_raw_items(tmp.path().to_str().unwrap(), &indices, false, true, Some(600))
            .unwrap()
            .unwrap();
        assert_eq!(batch.len(), 300);
        for (pos, &idx) in indices.iter().enumerate() {
            assert_eq!(batch.get(pos), &items[idx][..]);
        }
    }
}
