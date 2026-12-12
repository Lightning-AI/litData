//! Component #3: GIL-Free Parallel Tar / Small-File Ingestion & LitData Chunk Writer
//!
//! Streams `.tar`, `.tar.gz`/`.tgz`, `.tar.zst`/`.tzst` archives or lists of small files
//! in parallel via Rayon and writes exact LitData `.bin` chunks (both classic uncompressed
//! and `LDFZ01\0\0` batch-framed zstd with parallel Rayon frame compression!) atomically
//! via temp-file + rename, plus chunk metadata compatible with `StreamingDataset` + `index.json`.

use crate::chunk_reader::{FRAMED_MAGIC, FRAMED_PREFIX_LEN, FRAMED_VERSION, FRAME_DESC_LEN};
use flate2::read::MultiGzDecoder;
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const DEFAULT_ZSTD_LEVEL: i32 = 4;
const MIN_ZSTD_LEVEL: i32 = 1;
const MAX_ZSTD_LEVEL: i32 = 22;
const MAX_TAR_PREALLOC_BYTES: usize = 16 * 1024 * 1024;
/// Upper bound on a single tar entry payload (must fit within LitData's u32 chunk offset table).
const MAX_TAR_ENTRY_BYTES: usize = (u32::MAX as usize) - 64;
/// Bounded-memory wave limits for streaming ingestion (~512 MiB payload wave, <= 32 chunks/flush).
const MIN_WAVE_BYTES: usize = 32 * 1024 * 1024;
const MAX_WAVE_BYTES: usize = 512 * 1024 * 1024;
const MAX_WAVE_CHUNKS: usize = 32;
const MAX_FILES_PER_WAVE: usize = 16_384;

static TMP_NONCE: AtomicU64 = AtomicU64::new(1);

type CompressedFrame = (u32, u32, u32, Vec<u8>);
type TarEntryList = Vec<(String, Vec<u8>)>;
type StagedChunk = (PathBuf, PathBuf, ChunkMeta);
type StagedResult = Result<StagedChunk, (Option<PathBuf>, String)>;

#[derive(Clone, Debug)]
pub struct ChunkMeta {
    pub filename: String,
    pub chunk_size: usize,
    pub chunk_bytes: usize,
    pub dim: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IngestSchema {
    /// Dict `{"data": bytes, "key": str}` -> tree_flatten order: [bytes, str]
    KeyBytes,
    /// Single `bytes` leaf -> [bytes]
    BytesOnly,
}

impl IngestSchema {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "key_bytes" => Ok(Self::KeyBytes),
            "bytes" => Ok(Self::BytesOnly),
            other => Err(format!(
                "unsupported schema {other:?}; expected 'key_bytes' or 'bytes'"
            )),
        }
    }

    pub fn data_format(&self) -> Vec<&'static str> {
        match self {
            IngestSchema::KeyBytes => vec!["bytes", "str"],
            IngestSchema::BytesOnly => vec!["bytes"],
        }
    }
}

/// Serialize one item into LitData's PyTree wire format (`[u32; num_fields]` sizes + payloads).
pub fn encode_item(schema: IngestSchema, key: &str, payload: &[u8]) -> Result<Vec<u8>, String> {
    match schema {
        IngestSchema::KeyBytes => {
            // PyTree dict keys {"data": bytes, "key": str} flatten alphabetically to [data, key].
            let data_len = u32::try_from(payload.len())
                .map_err(|_| "item payload exceeds 4 GiB".to_string())?;
            let key_bytes = key.as_bytes();
            let key_len =
                u32::try_from(key_bytes.len()).map_err(|_| "item key exceeds 4 GiB".to_string())?;
            let total = 8usize
                .checked_add(payload.len())
                .and_then(|v| v.checked_add(key_bytes.len()))
                .ok_or_else(|| "encoded item size overflow".to_string())?;
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(&data_len.to_le_bytes());
            out.extend_from_slice(&key_len.to_le_bytes());
            out.extend_from_slice(payload);
            out.extend_from_slice(key_bytes);
            Ok(out)
        }
        IngestSchema::BytesOnly => {
            let data_len = u32::try_from(payload.len())
                .map_err(|_| "item payload exceeds 4 GiB".to_string())?;
            let total = 4usize
                .checked_add(payload.len())
                .ok_or_else(|| "encoded item size overflow".to_string())?;
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(&data_len.to_le_bytes());
            out.extend_from_slice(payload);
            Ok(out)
        }
    }
}

/// Build an exact LitData classic uncompressed `.bin` chunk (`u32 num_items` + `u32 offsets[N+1]` + payloads).
pub fn build_classic_chunk_bytes(items: &[Vec<u8>]) -> Result<Vec<u8>, String> {
    let n = items.len();
    let n_u32 = u32::try_from(n).map_err(|_| "chunk item count exceeds u32::MAX".to_string())?;
    let header_bytes = 4usize
        .checked_add(
            n.checked_add(1)
                .and_then(|c| c.checked_mul(4))
                .ok_or_else(|| "chunk header size overflow".to_string())?,
        )
        .ok_or_else(|| "chunk header size overflow".to_string())?;
    let payload_bytes = items
        .iter()
        .try_fold(0usize, |acc, it| acc.checked_add(it.len()))
        .ok_or_else(|| "chunk payload size overflow".to_string())?;
    let total_bytes = header_bytes
        .checked_add(payload_bytes)
        .ok_or_else(|| "chunk byte size overflow".to_string())?;
    if total_bytes > u32::MAX as usize {
        return Err(format!(
            "classic chunk size ({total_bytes} bytes) exceeds 4 GiB uint32 offset limit"
        ));
    }

    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&n_u32.to_le_bytes());
    let mut cur = header_bytes as u32;
    out.extend_from_slice(&cur.to_le_bytes());
    for it in items {
        cur = cur
            .checked_add(it.len() as u32)
            .ok_or_else(|| "classic chunk offset overflow".to_string())?;
        out.extend_from_slice(&cur.to_le_bytes());
    }
    for it in items {
        out.extend_from_slice(it);
    }
    Ok(out)
}

/// Write an exact LitData classic uncompressed `.bin` chunk directly to `file` via `BufWriter`,
/// avoiding an intermediate 64 MiB chunk allocation and second full-dataset `memcpy`.
fn write_classic_chunk_to_file(items: &[Vec<u8>], file: File) -> Result<usize, String> {
    let n = items.len();
    let n_u32 = u32::try_from(n).map_err(|_| "chunk item count exceeds u32::MAX".to_string())?;
    let header_bytes = 4usize
        .checked_add(
            n.checked_add(1)
                .and_then(|c| c.checked_mul(4))
                .ok_or_else(|| "chunk header size overflow".to_string())?,
        )
        .ok_or_else(|| "chunk header size overflow".to_string())?;
    let payload_bytes = items
        .iter()
        .try_fold(0usize, |acc, it| acc.checked_add(it.len()))
        .ok_or_else(|| "chunk payload size overflow".to_string())?;
    let total_bytes = header_bytes
        .checked_add(payload_bytes)
        .ok_or_else(|| "chunk byte size overflow".to_string())?;
    if total_bytes > u32::MAX as usize {
        return Err(format!(
            "classic chunk size ({total_bytes} bytes) exceeds 4 GiB uint32 offset limit"
        ));
    }

    let mut header = Vec::with_capacity(header_bytes);
    header.extend_from_slice(&n_u32.to_le_bytes());
    let mut cur = header_bytes as u32;
    header.extend_from_slice(&cur.to_le_bytes());
    for it in items {
        cur = cur
            .checked_add(it.len() as u32)
            .ok_or_else(|| "classic chunk offset overflow".to_string())?;
        header.extend_from_slice(&cur.to_le_bytes());
    }

    let mut w = BufWriter::with_capacity(256 * 1024, file);
    w.write_all(&header)
        .map_err(|e| format!("write classic header: {e}"))?;
    for it in items {
        w.write_all(it)
            .map_err(|e| format!("write classic item: {e}"))?;
    }
    w.flush().map_err(|e| format!("flush classic chunk: {e}"))?;
    Ok(total_bytes)
}

/// Build an exact `LDFZ01\0\0` batch-framed zstd chunk (matching `framed_zstd.py` byte-for-byte),
/// compressing all frames in parallel across Rayon threads!
pub fn build_framed_zstd_chunk_bytes(
    items: &[Vec<u8>],
    frame_rows: usize,
    zstd_level: i32,
) -> Result<Vec<u8>, String> {
    let n = items.len();
    if n == 0 {
        return Err("cannot build LDFZ01 framed chunk with 0 items".to_string());
    }
    if frame_rows == 0 {
        return Err("frame_rows (compression_batch_size) must be >= 1".to_string());
    }
    let n_u32 = u32::try_from(n).map_err(|_| "LDFZ01 item count exceeds u32::MAX".to_string())?;
    let k = frame_rows;
    let k_u32 = u32::try_from(k).map_err(|_| "LDFZ01 frame_rows exceeds u32::MAX".to_string())?;
    let n_frames = n.div_ceil(k);
    let n_frames_u32 =
        u32::try_from(n_frames).map_err(|_| "LDFZ01 frame count exceeds u32::MAX".to_string())?;

    // Logical offsets relative to concatenated uncompressed item payloads.
    let mut logical = Vec::with_capacity(n + 1);
    let mut cur: u64 = 0;
    logical.push(0u32);
    for it in items {
        cur = cur
            .checked_add(it.len() as u64)
            .ok_or_else(|| "LDFZ01 logical offset overflow".to_string())?;
        if cur > u32::MAX as u64 {
            return Err("LDFZ01 uncompressed chunk exceeds 4 GiB uint32 offset limit".to_string());
        }
        logical.push(cur as u32);
    }

    // Compress all frames in parallel via the fork-safe Rayon pool!
    let compressed_frames: Result<Vec<CompressedFrame>, String> = crate::ldv2::ldv2_rayon_pool()
        .install(|| {
            (0..n_frames)
                .into_par_iter()
                .map(|fi| {
                    let first = fi * k;
                    let end = (first + k).min(n);
                    let n_items = end - first;
                    let uncomp_len = (logical[end] - logical[first]) as usize;
                    if uncomp_len == 0 {
                        return Err(format!("LDFZ01 frame {fi} has 0 uncompressed bytes"));
                    }
                    let mut raw = Vec::with_capacity(uncomp_len);
                    for it in &items[first..end] {
                        raw.extend_from_slice(it);
                    }
                    let comp = crate::ldv2::codecs::zstd_compress_tls(&raw, zstd_level)
                        .map_err(|e| format!("zstd compress frame {fi} failed: {e}"))?;
                    Ok((first as u32, n_items as u32, uncomp_len as u32, comp))
                })
                .collect()
        });
    let compressed_frames = compressed_frames?;

    let offsets_bytes = n
        .checked_add(1)
        .and_then(|c| c.checked_mul(4))
        .ok_or_else(|| "LDFZ01 offsets size overflow".to_string())?;
    let table_bytes = n_frames
        .checked_mul(FRAME_DESC_LEN)
        .ok_or_else(|| "LDFZ01 frame table size overflow".to_string())?;
    let payload_off = FRAMED_PREFIX_LEN
        .checked_add(offsets_bytes)
        .and_then(|v| v.checked_add(table_bytes))
        .ok_or_else(|| "LDFZ01 header size overflow".to_string())?;
    let total_comp = compressed_frames
        .iter()
        .try_fold(0usize, |acc, (_, _, _, c)| acc.checked_add(c.len()))
        .ok_or_else(|| "LDFZ01 compressed payload size overflow".to_string())?;
    let total_bytes = payload_off
        .checked_add(total_comp)
        .ok_or_else(|| "LDFZ01 total byte size overflow".to_string())?;

    let mut out = Vec::with_capacity(total_bytes);
    // 24-byte prefix: <8sHHIII
    out.extend_from_slice(FRAMED_MAGIC);
    out.extend_from_slice(&FRAMED_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&n_u32.to_le_bytes());
    out.extend_from_slice(&k_u32.to_le_bytes());
    out.extend_from_slice(&n_frames_u32.to_le_bytes());

    // Offsets table: u32[n + 1]
    for off in &logical {
        out.extend_from_slice(&off.to_le_bytes());
    }

    // Frame descriptors: <IIQII
    let mut coff = payload_off as u64;
    for &(first, n_items, uncomp_len, ref comp) in &compressed_frames {
        let comp_len =
            u32::try_from(comp.len()).map_err(|_| "compressed frame exceeds 4 GiB".to_string())?;
        out.extend_from_slice(&first.to_le_bytes());
        out.extend_from_slice(&n_items.to_le_bytes());
        out.extend_from_slice(&coff.to_le_bytes());
        out.extend_from_slice(&comp_len.to_le_bytes());
        out.extend_from_slice(&uncomp_len.to_le_bytes());
        coff = coff
            .checked_add(comp.len() as u64)
            .ok_or_else(|| "LDFZ01 compressed offset overflow".to_string())?;
    }

    // Compressed frame payloads
    for (_, _, _, comp) in compressed_frames {
        out.extend_from_slice(&comp);
    }

    Ok(out)
}

pub fn parse_zstd_level(compression: Option<&str>) -> Result<Option<i32>, String> {
    let Some(spec) = compression else {
        return Ok(None);
    };
    let lower = spec.to_ascii_lowercase();
    if lower == "zstd" {
        return Ok(Some(DEFAULT_ZSTD_LEVEL));
    }
    if let Some(rest) = lower.strip_prefix("zstd:") {
        let lvl = rest
            .parse::<i32>()
            .map_err(|e| format!("invalid zstd compression level in {spec:?}: {e}"))?;
        if !(MIN_ZSTD_LEVEL..=MAX_ZSTD_LEVEL).contains(&lvl) {
            return Err(format!(
                "zstd compression level {lvl} out of supported range [{MIN_ZSTD_LEVEL}, {MAX_ZSTD_LEVEL}]"
            ));
        }
        return Ok(Some(lvl));
    }
    Err(format!(
        "unsupported compression {spec:?}; expected None, 'zstd', or 'zstd:<1..=22>'"
    ))
}

/// Validate a tar member path against path traversal (`..`), absolute paths, and NUL bytes.
pub fn validate_tar_member_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("tar entry has empty member name".to_string());
    }
    if name.as_bytes().contains(&0) {
        return Err(format!("tar entry contains NUL byte: {name:?}"));
    }
    if name.starts_with('/') || name.starts_with('\\') {
        return Err(format!(
            "tar entry has absolute path (disallowed): {name:?}"
        ));
    }
    let b = name.as_bytes();
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        return Err(format!(
            "tar entry has Windows drive prefix (disallowed): {name:?}"
        ));
    }
    for seg in name.split(['/', '\\']) {
        if seg == ".." {
            return Err(format!(
                "tar entry contains path traversal '..' (disallowed): {name:?}"
            ));
        }
    }
    Ok(())
}

/// Read up to `buf.len()` bytes (looping past short reads until full or EOF).
fn read_magic_bytes<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<usize, String> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(k) => filled += k,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read magic failed: {e}")),
        }
    }
    Ok(filled)
}

/// Stream all regular-file entries from a `.tar`, `.tar.gz`/`.tgz`, or `.tar.zst`/`.tzst` archive.
fn stream_tar_entries<F>(tar_path: &str, mut on_entry: F) -> Result<(), String>
where
    F: FnMut(String, Vec<u8>) -> Result<(), String>,
{
    let mut file = File::open(tar_path).map_err(|e| format!("open {tar_path}: {e}"))?;

    // Sniff magic bytes to handle plain tar, gzip, and zstd regardless of filename extension.
    let mut magic = [0u8; 4];
    let n = read_magic_bytes(&mut file, &mut magic)?;
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("seek {tar_path}: {e}"))?;

    let lower = tar_path.to_ascii_lowercase();
    let is_zstd = (n >= 4 && magic == [0x28, 0xB5, 0x2F, 0xFD])
        || lower.ends_with(".zst")
        || lower.ends_with(".tzst");
    let is_gzip = (n >= 2 && magic[0] == 0x1F && magic[1] == 0x8B)
        || lower.ends_with(".gz")
        || lower.ends_with(".tgz");

    let buf = BufReader::with_capacity(256 * 1024, file);
    if is_zstd {
        let dec = zstd::stream::read::Decoder::new(buf)
            .map_err(|e| format!("zstd decoder for {tar_path}: {e}"))?;
        for_each_tar_entry(dec, &mut on_entry)
    } else if is_gzip {
        let dec = MultiGzDecoder::new(buf);
        for_each_tar_entry(dec, &mut on_entry)
    } else {
        for_each_tar_entry(buf, &mut on_entry)
    }
}

/// Read all regular-file entries from a `.tar`, `.tar.gz`/`.tgz`, or `.tar.zst`/`.tzst` archive.
pub fn read_tar_entries(tar_path: &str) -> Result<TarEntryList, String> {
    let mut out = Vec::new();
    stream_tar_entries(tar_path, |path_str, data| {
        out.push((path_str, data));
        Ok(())
    })?;
    Ok(out)
}

fn for_each_tar_entry<R: Read, F>(reader: R, on_entry: &mut F) -> Result<(), String>
where
    F: FnMut(String, Vec<u8>) -> Result<(), String>,
{
    let mut archive = tar::Archive::new(reader);
    let entries = archive
        .entries()
        .map_err(|e| format!("tar entries error: {e}"))?;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| format!("tar entry error: {e}"))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        // Use raw `path_bytes()` + `from_utf8_lossy` so non-UTF8 member names work identically
        // across Linux, macOS, and Windows without erroring on OS path decoding.
        let path_str = String::from_utf8_lossy(&entry.path_bytes()).into_owned();
        validate_tar_member_name(&path_str)?;

        let declared_size = entry.size();
        if declared_size > MAX_TAR_ENTRY_BYTES as u64 {
            return Err(format!(
                "tar entry {path_str:?} size ({declared_size} bytes) exceeds limit ({MAX_TAR_ENTRY_BYTES})"
            ));
        }
        let prealloc = (declared_size as usize).min(MAX_TAR_PREALLOC_BYTES);
        let mut data = Vec::with_capacity(prealloc);
        let mut limited = entry.take((MAX_TAR_ENTRY_BYTES as u64) + 1);
        limited
            .read_to_end(&mut data)
            .map_err(|e| format!("read tar entry {path_str}: {e}"))?;
        if data.len() > MAX_TAR_ENTRY_BYTES {
            return Err(format!(
                "tar entry {path_str:?} exceeded max payload size ({MAX_TAR_ENTRY_BYTES} bytes)"
            ));
        }
        on_entry(path_str, data)?;
    }
    Ok(())
}

/// Bounded-memory streaming chunk writer that partitions items identically to batch mode,
/// stages completed chunks in parallel Rayon waves, immediately frees chunk payloads after
/// writing each `.tmp` file, and atomically commits all chunks on `finish()` (cleaning up
/// every staged `.tmp` file on any error or drop).
struct StreamingChunkWriter {
    output_dir: PathBuf,
    hard_max_bytes: usize,
    max_chunk_size: Option<usize>,
    zstd_level: Option<i32>,
    compression_batch_size: usize,
    rank: usize,
    wave_chunks: usize,
    pid: u32,
    cur_group: Vec<Vec<u8>>,
    cur_bytes: usize,
    ready_groups: Vec<Vec<Vec<u8>>>,
    ready_bytes: usize,
    next_chunk_idx: usize,
    staged: Vec<StagedChunk>,
    committed: bool,
}

impl StreamingChunkWriter {
    fn new(
        output_dir: &str,
        max_chunk_bytes: usize,
        max_chunk_size: Option<usize>,
        zstd_level: Option<i32>,
        compression_batch_size: usize,
        rank: usize,
    ) -> Result<Self, String> {
        if let Some(lim) = max_chunk_size {
            if lim == 0 {
                return Err("chunk_size must be >= 1".to_string());
            }
        }
        if zstd_level.is_some() && compression_batch_size == 0 {
            return Err("compression_batch_size must be >= 1".to_string());
        }
        fs::create_dir_all(output_dir).map_err(|e| format!("create_dir_all {output_dir}: {e}"))?;
        // Enforce the classic/framed 4 GiB u32 offset table ceiling.
        let hard_max_bytes: usize = if max_chunk_bytes > 0 {
            max_chunk_bytes.min(u32::MAX as usize)
        } else {
            u32::MAX as usize
        };
        let wave_chunks = crate::ldv2::ldv2_rayon_pool()
            .current_num_threads()
            .clamp(4, MAX_WAVE_CHUNKS);
        Ok(Self {
            output_dir: PathBuf::from(output_dir),
            hard_max_bytes,
            max_chunk_size,
            zstd_level,
            compression_batch_size,
            rank,
            wave_chunks,
            pid: std::process::id(),
            cur_group: Vec::new(),
            cur_bytes: 8, // header base (4 + 4)
            ready_groups: Vec::new(),
            ready_bytes: 0,
            next_chunk_idx: 0,
            staged: Vec::new(),
            committed: false,
        })
    }

    fn read_wave_budget(&self) -> usize {
        self.hard_max_bytes
            .saturating_mul((self.wave_chunks / 2).max(1))
            .clamp(MIN_WAVE_BYTES, MAX_WAVE_BYTES)
    }

    fn push_item(&mut self, item: Vec<u8>) -> Result<(), String> {
        let item_cost = item
            .len()
            .checked_add(4)
            .ok_or_else(|| "item cost size overflow".to_string())?;
        let next_bytes = self.cur_bytes.checked_add(item_cost);
        let hit_bytes =
            !self.cur_group.is_empty() && next_bytes.is_none_or(|b| b > self.hard_max_bytes);
        let hit_size = !self.cur_group.is_empty()
            && self
                .max_chunk_size
                .is_some_and(|lim| self.cur_group.len() >= lim);
        if hit_bytes || hit_size {
            self.ready_bytes = self.ready_bytes.saturating_add(self.cur_bytes);
            self.ready_groups.push(std::mem::take(&mut self.cur_group));
            self.cur_bytes = 8;
        }
        self.cur_bytes = self
            .cur_bytes
            .checked_add(item_cost)
            .ok_or_else(|| "chunk byte size overflow".to_string())?;
        self.cur_group.push(item);

        if self.ready_groups.len() >= self.wave_chunks || self.ready_bytes >= MAX_WAVE_BYTES {
            self.flush_ready()?;
        }
        Ok(())
    }

    fn flush_ready(&mut self) -> Result<(), String> {
        if self.ready_groups.is_empty() {
            return Ok(());
        }
        let groups = std::mem::take(&mut self.ready_groups);
        self.ready_bytes = 0;
        let base_idx = self.next_chunk_idx;
        let n_groups = groups.len();
        let out_dir = &self.output_dir;
        let rank = self.rank;
        let pid = self.pid;
        let zstd_level = self.zstd_level;
        let compression_batch_size = self.compression_batch_size;

        let wave_staged: Vec<StagedResult> = crate::ldv2::ldv2_rayon_pool().install(|| {
            groups
                .into_par_iter()
                .enumerate()
                .map(|(offset, items)| {
                    let chunk_idx = base_idx + offset;
                    let num_items = items.len();
                    let filename = format!("chunk-{rank}-{chunk_idx}.bin");
                    let final_path = out_dir.join(&filename);
                    let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
                    let tmp_path = out_dir.join(format!(".{filename}.{pid}.{nonce}.tmp"));

                    let write_res = (|| -> Result<usize, String> {
                        match zstd_level {
                            Some(level) => {
                                let raw_chunk = build_framed_zstd_chunk_bytes(
                                    &items,
                                    compression_batch_size,
                                    level,
                                )?;
                                drop(items);
                                let mut file = File::create(&tmp_path)
                                    .map_err(|e| format!("create {tmp_path:?}: {e}"))?;
                                file.write_all(&raw_chunk)
                                    .map_err(|e| format!("write {tmp_path:?}: {e}"))?;
                                file.flush()
                                    .map_err(|e| format!("flush {tmp_path:?}: {e}"))?;
                                Ok(raw_chunk.len())
                            }
                            None => {
                                let file = File::create(&tmp_path)
                                    .map_err(|e| format!("create {tmp_path:?}: {e}"))?;
                                let total_bytes = write_classic_chunk_to_file(&items, file)?;
                                drop(items);
                                Ok(total_bytes)
                            }
                        }
                    })();
                    match write_res {
                        Err(err) => {
                            let _ = fs::remove_file(&tmp_path);
                            Err((None, err))
                        }
                        Ok(chunk_bytes) => Ok((
                            tmp_path,
                            final_path,
                            ChunkMeta {
                                filename,
                                chunk_size: num_items,
                                chunk_bytes,
                                dim: None,
                            },
                        )),
                    }
                })
                .collect()
        });

        let mut first_err: Option<String> = None;
        for res in wave_staged {
            match res {
                Ok(tuple) => self.staged.push(tuple),
                Err((maybe_tmp, msg)) => {
                    if let Some(tp) = maybe_tmp {
                        let _ = fs::remove_file(tp);
                    }
                    if first_err.is_none() {
                        first_err = Some(msg);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            self.cleanup_staged();
            return Err(err);
        }
        self.next_chunk_idx += n_groups;
        Ok(())
    }

    fn cleanup_staged(&mut self) {
        for (tmp_path, _, _) in self.staged.drain(..) {
            let _ = fs::remove_file(tmp_path);
        }
    }

    fn finish(mut self) -> Result<Vec<ChunkMeta>, String> {
        if !self.cur_group.is_empty() {
            self.ready_bytes = self.ready_bytes.saturating_add(self.cur_bytes);
            self.ready_groups.push(std::mem::take(&mut self.cur_group));
            self.cur_bytes = 8;
        }
        self.flush_ready()?;

        // Atomically rename all completed temp files to final chunk filenames.
        let staged = std::mem::take(&mut self.staged);
        let mut metas = Vec::with_capacity(staged.len());
        let mut iter = staged.into_iter();
        while let Some((tmp_path, final_path, meta)) = iter.next() {
            let rename_res = {
                #[cfg(windows)]
                {
                    let mut last_err = None;
                    let mut ok = false;
                    for attempt in 0..8u32 {
                        match fs::rename(&tmp_path, &final_path) {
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
                    fs::rename(&tmp_path, &final_path)
                }
            };
            if let Err(e) = rename_res {
                let _ = fs::remove_file(&tmp_path);
                for (rem_tmp, _, _) in iter {
                    let _ = fs::remove_file(rem_tmp);
                }
                return Err(format!("rename {tmp_path:?} -> {final_path:?}: {e}"));
            }
            metas.push(meta);
        }
        self.committed = true;
        Ok(metas)
    }
}

impl Drop for StreamingChunkWriter {
    fn drop(&mut self) {
        if !self.committed {
            self.cleanup_staged();
        }
    }
}

/// Partition encoded items into chunk groups respecting `max_chunk_bytes` and optional `max_chunk_size`,
/// then build + write all chunks atomically in parallel across Rayon threads!
pub fn write_encoded_items_to_chunks(
    encoded_items: Vec<Vec<u8>>,
    output_dir: &str,
    max_chunk_bytes: usize,
    max_chunk_size: Option<usize>,
    zstd_level: Option<i32>,
    compression_batch_size: usize,
    rank: usize,
) -> Result<Vec<ChunkMeta>, String> {
    let mut writer = StreamingChunkWriter::new(
        output_dir,
        max_chunk_bytes,
        max_chunk_size,
        zstd_level,
        compression_batch_size,
        rank,
    )?;
    for item in encoded_items {
        writer.push_item(item)?;
    }
    writer.finish()
}

/// Estimate decoded payload size of a tar file for bounded-memory wave planning.
/// Compressed archives (`.gz`/`.zst`) are multiplied conservatively by 2x.
fn estimated_tar_expanded_bytes(tar_path: &str) -> u64 {
    let on_disk = fs::metadata(tar_path).map(|m| m.len()).unwrap_or(0);
    let lower = tar_path.to_ascii_lowercase();
    if lower.ends_with(".gz")
        || lower.ends_with(".tgz")
        || lower.ends_with(".zst")
        || lower.ends_with(".tzst")
    {
        on_disk.saturating_mul(2)
    } else {
        on_disk
    }
}

#[allow(clippy::too_many_arguments)]
pub fn write_chunks_from_tar_impl(
    tar_paths: &[String],
    output_dir: &str,
    max_chunk_bytes: usize,
    max_chunk_size: Option<usize>,
    compression: Option<&str>,
    compression_batch_size: usize,
    schema: IngestSchema,
    rank: usize,
) -> Result<Vec<ChunkMeta>, String> {
    let zstd_level = parse_zstd_level(compression)?;
    let mut writer = StreamingChunkWriter::new(
        output_dir,
        max_chunk_bytes,
        max_chunk_size,
        zstd_level,
        compression_batch_size,
        rank,
    )?;
    if tar_paths.is_empty() {
        return writer.finish();
    }

    // Group tar archives into bounded-memory waves:
    // - Single/large archives stream entry-by-entry directly into `writer` (never buffering the archive).
    // - Multiple small/medium shards read in parallel via Rayon per wave, then flush & drop buffers.
    let wave_budget = (writer.read_wave_budget() / 2).max(MIN_WAVE_BYTES) as u64;
    let mut pos = 0usize;
    while pos < tar_paths.len() {
        let mut wave_end = pos;
        let mut wave_est: u64 = 0;
        while wave_end < tar_paths.len() {
            let est = estimated_tar_expanded_bytes(&tar_paths[wave_end]);
            if wave_end > pos && wave_est.saturating_add(est) > wave_budget {
                break;
            }
            wave_est = wave_est.saturating_add(est);
            wave_end += 1;
            if wave_est >= wave_budget || (wave_end - pos) >= MAX_FILES_PER_WAVE {
                break;
            }
        }
        let wave_slice = &tar_paths[pos..wave_end];
        if wave_slice.len() == 1 {
            // Stream directly entry-by-entry so even a 100 GiB tar archive uses bounded O(wave) RAM.
            stream_tar_entries(&wave_slice[0], |k, v| {
                let encoded = encode_item(schema, &k, &v)?;
                writer.push_item(encoded)
            })?;
        } else {
            // Read small/medium tar shards in parallel across the fork-safe Rayon pool (deterministic order preserved).
            let per_tar: Result<Vec<Vec<Vec<u8>>>, String> = crate::ldv2::ldv2_rayon_pool()
                .install(|| {
                    wave_slice
                        .par_iter()
                        .map(|tp| {
                            let entries = read_tar_entries(tp)?;
                            entries
                                .into_iter()
                                .map(|(k, v)| encode_item(schema, &k, &v))
                                .collect::<Result<Vec<_>, _>>()
                        })
                        .collect()
                });
            for tar_items in per_tar? {
                for item in tar_items {
                    writer.push_item(item)?;
                }
            }
        }
        pos = wave_end;
    }
    writer.finish()
}

#[allow(clippy::too_many_arguments)]
pub fn write_chunks_from_files_impl(
    file_paths: &[String],
    keys: Option<&[String]>,
    output_dir: &str,
    max_chunk_bytes: usize,
    max_chunk_size: Option<usize>,
    compression: Option<&str>,
    compression_batch_size: usize,
    schema: IngestSchema,
    rank: usize,
) -> Result<Vec<ChunkMeta>, String> {
    if let Some(ks) = keys {
        if ks.len() != file_paths.len() {
            return Err(format!(
                "keys length ({}) != file_paths length ({})",
                ks.len(),
                file_paths.len()
            ));
        }
    }
    let zstd_level = parse_zstd_level(compression)?;
    let mut writer = StreamingChunkWriter::new(
        output_dir,
        max_chunk_bytes,
        max_chunk_size,
        zstd_level,
        compression_batch_size,
        rank,
    )?;
    if file_paths.is_empty() {
        return writer.finish();
    }

    // Stream file reads in bounded-memory waves (~512 MiB payload per wave) so 150 GB+ datasets
    // stay at low bounded RSS while keeping full Rayon parallelism and zero extra stat() passes.
    let read_budget = writer.read_wave_budget() as u64;
    let max_files_in_wave = match max_chunk_size {
        Some(lim) => lim
            .saturating_mul(writer.wave_chunks)
            .clamp(1, MAX_FILES_PER_WAVE),
        None => MAX_FILES_PER_WAVE,
    };

    // Seed adaptive item-size estimate from a single metadata probe (avoids 1.28M extra stat()s).
    let mut est_item_bytes: u64 = fs::metadata(&file_paths[0])
        .map(|m| m.len().saturating_add(64))
        .unwrap_or(128 * 1024)
        .max(64);
    let mut pos = 0usize;

    while pos < file_paths.len() {
        let target_files = ((read_budget / est_item_bytes) as usize).clamp(1, max_files_in_wave);
        let wave_end = (pos + target_files).min(file_paths.len());

        // Read and encode this bounded wave of files in parallel via Rayon (deterministic order preserved!).
        let wave_paths = &file_paths[pos..wave_end];
        let wave_keys = keys.map(|ks| &ks[pos..wave_end]);
        let encoded: Result<Vec<Vec<u8>>, String> = crate::ldv2::ldv2_rayon_pool().install(|| {
            wave_paths
                .par_iter()
                .enumerate()
                .map(|(i, p)| {
                    let payload = fs::read(p).map_err(|e| format!("read {p}: {e}"))?;
                    let key = match wave_keys {
                        Some(ks) => ks[i].as_str(),
                        None => Path::new(p)
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or(p.as_str()),
                    };
                    encode_item(schema, key, &payload)
                })
                .collect()
        });

        let items = encoded?;
        let wave_count = items.len().max(1) as u64;
        let wave_actual_bytes: u64 = items.iter().map(|it| it.len() as u64 + 64).sum();
        let wave_avg = (wave_actual_bytes / wave_count).max(64);
        // Smooth exponential moving average so wave sizes adapt cleanly without thrashing.
        est_item_bytes = (est_item_bytes / 2 + wave_avg / 2).max(64);

        for item in items {
            writer.push_item(item)?;
        }
        pos = wave_end;
    }

    writer.finish()
}

// ============================================================================
// Python bindings
// ============================================================================
#[cfg(feature = "python")]
pub mod py_bindings {
    use super::*;
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyBytes, PyDict, PyList};

    fn metas_to_pydict<'py>(
        py: Python<'py>,
        metas: Vec<ChunkMeta>,
        schema: IngestSchema,
        compression: Option<String>,
        compression_batch_size: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let chunks = PyList::empty(py);
        for m in metas {
            let cd = PyDict::new(py);
            cd.set_item("filename", m.filename)?;
            cd.set_item("chunk_size", m.chunk_size)?;
            cd.set_item("chunk_bytes", m.chunk_bytes)?;
            cd.set_item("dim", m.dim)?;
            chunks.append(cd)?;
        }
        let out = PyDict::new(py);
        out.set_item("chunks", chunks)?;
        out.set_item("data_format", schema.data_format())?;
        if let Some(comp) = compression {
            out.set_item("compression", comp)?;
            out.set_item("compression_level", "batch")?;
            out.set_item("compression_batch_size", compression_batch_size)?;
        } else {
            out.set_item("compression", py.None())?;
            out.set_item("compression_level", py.None())?;
            out.set_item("compression_batch_size", py.None())?;
        }
        Ok(out)
    }

    #[pyfunction]
    #[pyo3(signature = (
        tar_paths,
        output_dir,
        *,
        chunk_bytes=67_108_864,
        chunk_size=None,
        compression=None,
        compression_batch_size=256,
        schema="key_bytes",
        rank=0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn write_chunks_from_tar<'py>(
        py: Python<'py>,
        tar_paths: Vec<String>,
        output_dir: String,
        chunk_bytes: usize,
        chunk_size: Option<usize>,
        compression: Option<String>,
        compression_batch_size: usize,
        schema: &str,
        rank: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let parsed_schema = IngestSchema::parse(schema).map_err(PyValueError::new_err)?;
        let _ = parse_zstd_level(compression.as_deref()).map_err(PyValueError::new_err)?;
        if chunk_size == Some(0) {
            return Err(PyValueError::new_err("chunk_size must be >= 1"));
        }
        if compression.is_some() && compression_batch_size == 0 {
            return Err(PyValueError::new_err("compression_batch_size must be >= 1"));
        }
        let comp_clone = compression.clone();
        let metas = py
            .detach(move || {
                write_chunks_from_tar_impl(
                    &tar_paths,
                    &output_dir,
                    chunk_bytes,
                    chunk_size,
                    comp_clone.as_deref(),
                    compression_batch_size,
                    parsed_schema,
                    rank,
                )
            })
            .map_err(PyRuntimeError::new_err)?;
        metas_to_pydict(
            py,
            metas,
            parsed_schema,
            compression,
            compression_batch_size,
        )
    }

    #[pyfunction]
    #[pyo3(signature = (
        file_paths,
        output_dir,
        *,
        keys=None,
        chunk_bytes=67_108_864,
        chunk_size=None,
        compression=None,
        compression_batch_size=256,
        schema="key_bytes",
        rank=0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn write_chunks_from_files<'py>(
        py: Python<'py>,
        file_paths: Vec<String>,
        output_dir: String,
        keys: Option<Vec<String>>,
        chunk_bytes: usize,
        chunk_size: Option<usize>,
        compression: Option<String>,
        compression_batch_size: usize,
        schema: &str,
        rank: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let parsed_schema = IngestSchema::parse(schema).map_err(PyValueError::new_err)?;
        let _ = parse_zstd_level(compression.as_deref()).map_err(PyValueError::new_err)?;
        if chunk_size == Some(0) {
            return Err(PyValueError::new_err("chunk_size must be >= 1"));
        }
        if compression.is_some() && compression_batch_size == 0 {
            return Err(PyValueError::new_err("compression_batch_size must be >= 1"));
        }
        let comp_clone = compression.clone();
        let metas = py
            .detach(move || {
                write_chunks_from_files_impl(
                    &file_paths,
                    keys.as_deref(),
                    &output_dir,
                    chunk_bytes,
                    chunk_size,
                    comp_clone.as_deref(),
                    compression_batch_size,
                    parsed_schema,
                    rank,
                )
            })
            .map_err(PyRuntimeError::new_err)?;
        metas_to_pydict(
            py,
            metas,
            parsed_schema,
            compression,
            compression_batch_size,
        )
    }

    #[pyfunction]
    pub fn read_tar_entries_parallel<'py>(
        py: Python<'py>,
        tar_paths: Vec<String>,
    ) -> PyResult<Bound<'py, PyList>> {
        let entries = py
            .detach(move || -> Result<TarEntryList, String> {
                let per_tar: Result<Vec<TarEntryList>, String> = crate::ldv2::ldv2_rayon_pool()
                    .install(|| {
                        tar_paths
                            .par_iter()
                            .map(|tp| read_tar_entries(tp))
                            .collect()
                    });
                Ok(per_tar?.into_iter().flatten().collect())
            })
            .map_err(PyRuntimeError::new_err)?;

        let out = PyList::empty(py);
        for (k, v) in entries {
            out.append((k, PyBytes::new(py, &v)))?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk_reader::{split_pytree_item, ChunkCache};
    use flate2::write::GzEncoder;
    use flate2::Compression;

    fn make_test_tar(path: &Path, files: &[(&str, &[u8])]) {
        let f = File::create(path).unwrap();
        let mut builder = tar::Builder::new(f);
        for (name, data) in files {
            let mut hdr = tar::Header::new_gnu();
            hdr.set_size(data.len() as u64);
            hdr.set_mode(0o644);
            hdr.set_cksum();
            builder.append_data(&mut hdr, *name, *data).unwrap();
        }
        builder.finish().unwrap();
    }

    #[test]
    fn test_tar_and_gzip_and_zstd_roundtrip_to_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let plain_tar = dir.path().join("a.tar");
        let gz_tar = dir.path().join("b.tar.gz");
        let zst_tar = dir.path().join("c.tar.zst");

        let samples = vec![
            ("img_000.bin", b"payload-zero-0000".as_slice()),
            ("img_001.bin", b"payload-one-11111111".as_slice()),
            ("img_002.bin", b"payload-two-222222222222".as_slice()),
        ];
        make_test_tar(&plain_tar, &samples);

        // Create .tar.gz
        let plain_bytes = fs::read(&plain_tar).unwrap();
        {
            let f = File::create(&gz_tar).unwrap();
            let mut enc = GzEncoder::new(f, Compression::fast());
            enc.write_all(&plain_bytes).unwrap();
            enc.finish().unwrap();
        }
        // Create .tar.zst
        {
            let comp = zstd::bulk::compress(&plain_bytes, 3).unwrap();
            fs::write(&zst_tar, comp).unwrap();
        }

        for (tar_path, comp) in [
            (&plain_tar, None),
            (&gz_tar, Some("zstd:3")),
            (&zst_tar, Some("zstd")),
        ] {
            let out_dir = tempfile::tempdir().unwrap();
            let metas = write_chunks_from_tar_impl(
                &[tar_path.to_string_lossy().into_owned()],
                out_dir.path().to_str().unwrap(),
                64 * 1024 * 1024,
                None,
                comp,
                2,
                IngestSchema::KeyBytes,
                0,
            )
            .unwrap();
            assert_eq!(metas.len(), 1);
            assert_eq!(metas[0].chunk_size, 3);

            let chunk_path = out_dir.path().join(&metas[0].filename);
            let cache = ChunkCache::default_cache();
            let raw_batch = cache
                .fetch_raw_items(
                    chunk_path.to_str().unwrap(),
                    &[0, 1, 2],
                    false,
                    comp.is_some(),
                    Some(3),
                )
                .unwrap()
                .unwrap();
            for (i, (expected_k, expected_v)) in samples.iter().enumerate() {
                let fields = split_pytree_item(raw_batch.get(i), 2).unwrap();
                assert_eq!(fields[0], *expected_v);
                assert_eq!(std::str::from_utf8(fields[1]).unwrap(), *expected_k);
            }
        }
    }

    #[test]
    fn test_small_files_parallel_ingest_roundtrip() {
        let src_dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let mut paths = Vec::new();
        let mut keys = Vec::new();
        for i in 0..20 {
            let p = src_dir.path().join(format!("sample_{i:03}.dat"));
            fs::write(&p, format!("content-{i}").as_bytes()).unwrap();
            paths.push(p.to_string_lossy().into_owned());
            keys.push(format!("k/{i:03}"));
        }

        let metas = write_chunks_from_files_impl(
            &paths,
            Some(&keys),
            out_dir.path().to_str().unwrap(),
            64 * 1024 * 1024,
            Some(8),
            Some("zstd:1"),
            4,
            IngestSchema::KeyBytes,
            0,
        )
        .unwrap();
        assert_eq!(metas.len(), 3); // 8 + 8 + 4
        assert_eq!(metas[0].chunk_size, 8);
        assert_eq!(metas[1].chunk_size, 8);
        assert_eq!(metas[2].chunk_size, 4);

        let cache = ChunkCache::default_cache();
        let c2 = out_dir.path().join(&metas[2].filename);
        let batch = cache
            .fetch_raw_items(c2.to_str().unwrap(), &[0, 3], false, true, Some(4))
            .unwrap()
            .unwrap();
        let f0 = split_pytree_item(batch.get(0), 2).unwrap();
        assert_eq!(f0[0], b"content-16");
        assert_eq!(f0[1], b"k/016");
        let f3 = split_pytree_item(batch.get(1), 2).unwrap();
        assert_eq!(f3[0], b"content-19");
        assert_eq!(f3[1], b"k/019");
    }

    #[test]
    fn test_tar_weird_entries_and_path_traversal_rejection() {
        // Test directories, symlinks, hardlinks, PAX long names, and zero-byte files.
        let dir = tempfile::tempdir().unwrap();
        let tar_path = dir.path().join("weird.tar");
        {
            let f = File::create(&tar_path).unwrap();
            let mut builder = tar::Builder::new(f);

            // Directory
            let mut dh = tar::Header::new_gnu();
            dh.set_entry_type(tar::EntryType::Directory);
            dh.set_size(0);
            dh.set_mode(0o755);
            dh.set_cksum();
            builder.append_data(&mut dh, "sub/", &[][..]).unwrap();

            // Symlink
            let mut sh = tar::Header::new_gnu();
            sh.set_entry_type(tar::EntryType::Symlink);
            sh.set_size(0);
            sh.set_mode(0o777);
            sh.set_cksum();
            builder.append_link(&mut sh, "sub/sym", "target").unwrap();

            // Hardlink
            let mut lh = tar::Header::new_gnu();
            lh.set_entry_type(tar::EntryType::Link);
            lh.set_size(0);
            lh.set_mode(0o644);
            lh.set_cksum();
            builder
                .append_link(&mut lh, "sub/hard", "sub/empty.bin")
                .unwrap();

            // Zero-byte regular file
            let mut zh = tar::Header::new_gnu();
            zh.set_size(0);
            zh.set_mode(0o644);
            zh.set_cksum();
            builder
                .append_data(&mut zh, "sub/empty.bin", &[][..])
                .unwrap();

            // PAX long filename (> 100 chars)
            let long_name = format!("deep/{}/leaf.bin", "a".repeat(120));
            let mut ph = tar::Header::new_ustar();
            ph.set_size(5);
            ph.set_mode(0o644);
            ph.set_cksum();
            builder
                .append_data(&mut ph, &long_name, b"hello".as_slice())
                .unwrap();

            builder.finish().unwrap();
        }

        let entries = read_tar_entries(tar_path.to_str().unwrap()).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].0, "sub/empty.bin");
        assert!(entries[0].1.is_empty());
        assert!(entries[1].0.ends_with("/leaf.bin"));
        assert_eq!(entries[1].1, b"hello");

        // Verify path traversal validation rules
        assert!(validate_tar_member_name("./ok/file.bin").is_ok());
        assert!(validate_tar_member_name("a/b/c.jpg").is_ok());
        assert!(validate_tar_member_name("../escape.bin").is_err());
        assert!(validate_tar_member_name("a/../../escape.bin").is_err());
        assert!(validate_tar_member_name("/etc/passwd").is_err());
        assert!(validate_tar_member_name("\\windows\\system32").is_err());
        assert!(validate_tar_member_name("C:\\evil.bin").is_err());
        assert!(validate_tar_member_name("bad\0name").is_err());
        assert!(validate_tar_member_name("").is_err());

        // Verify zstd level validation
        assert!(parse_zstd_level(Some("zstd")).unwrap() == Some(4));
        assert!(parse_zstd_level(Some("zstd:1")).unwrap() == Some(1));
        assert!(parse_zstd_level(Some("zstd:22")).unwrap() == Some(22));
        assert!(parse_zstd_level(Some("zstd:0")).is_err());
        assert!(parse_zstd_level(Some("zstd:23")).is_err());
        assert!(parse_zstd_level(Some("zstd:-1")).is_err());
    }

    #[test]
    fn test_chunk_byte_budget_boundaries_and_atomic_write_no_tmp_left() {
        let out_dir = tempfile::tempdir().unwrap();
        let items: Vec<Vec<u8>> = (0..5)
            .map(|i| encode_item(IngestSchema::BytesOnly, "", &[i as u8; 100]).unwrap())
            .collect();
        // Each item is 104 bytes (+4 offset = 108 bytes). Base header is 8 bytes.
        // Budget 224 bytes fits exactly 2 items (8 + 2*108 = 224), 3rd forces a new chunk.
        let metas = write_encoded_items_to_chunks(
            items,
            out_dir.path().to_str().unwrap(),
            224,
            None,
            None,
            4,
            0,
        )
        .unwrap();
        assert_eq!(metas.len(), 3);
        assert_eq!(metas[0].chunk_size, 2);
        assert_eq!(metas[1].chunk_size, 2);
        assert_eq!(metas[2].chunk_size, 1);

        // No stray `.tmp` files remain in output_dir
        let remaining: Vec<String> = fs::read_dir(out_dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(!remaining.iter().any(|n| n.ends_with(".tmp")));
        assert_eq!(remaining.len(), 3);
    }

    #[test]
    fn test_streaming_multi_wave_files_and_tar_parity_and_error_rollback() {
        // Create 60 files across many chunks (chunk_size=2 -> 30 chunks, forcing multiple flush waves!).
        let src_dir = tempfile::tempdir().unwrap();
        let mut paths = Vec::new();
        let mut keys = Vec::new();
        for i in 0..60 {
            let p = src_dir.path().join(format!("f_{i:03}.bin"));
            fs::write(&p, format!("payload-item-{i:03}-data").as_bytes()).unwrap();
            paths.push(p.to_string_lossy().into_owned());
            keys.push(format!("cls/{i:03}"));
        }

        // Classic multi-wave files ingestion
        let out_files = tempfile::tempdir().unwrap();
        let metas_files = write_chunks_from_files_impl(
            &paths,
            Some(&keys),
            out_files.path().to_str().unwrap(),
            64 * 1024 * 1024,
            Some(2),
            None,
            4,
            IngestSchema::KeyBytes,
            0,
        )
        .unwrap();
        assert_eq!(metas_files.len(), 30);
        let cache = ChunkCache::default_cache();
        for (ci, meta) in metas_files.iter().enumerate() {
            assert_eq!(meta.filename, format!("chunk-0-{ci}.bin"));
            assert_eq!(meta.chunk_size, 2);
            let cp = out_files.path().join(&meta.filename);
            let batch = cache
                .fetch_raw_items(cp.to_str().unwrap(), &[0, 1], false, false, Some(2))
                .unwrap()
                .unwrap();
            for j in 0..2 {
                let idx = ci * 2 + j;
                let fields = split_pytree_item(batch.get(j), 2).unwrap();
                assert_eq!(fields[0], format!("payload-item-{idx:03}-data").as_bytes());
                assert_eq!(fields[1], format!("cls/{idx:03}").as_bytes());
            }
        }

        // Single tar + multi-tar streaming must produce identical chunk sequence
        let single_tar = src_dir.path().join("all.tar");
        let tar_samples: Vec<(String, Vec<u8>)> = (0..60)
            .map(|i| {
                (
                    format!("cls/{i:03}"),
                    format!("payload-item-{i:03}-data").into_bytes(),
                )
            })
            .collect();
        let tar_refs: Vec<(&str, &[u8])> = tar_samples
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        make_test_tar(&single_tar, &tar_refs);

        let out_single_tar = tempfile::tempdir().unwrap();
        let metas_single = write_chunks_from_tar_impl(
            &[single_tar.to_string_lossy().into_owned()],
            out_single_tar.path().to_str().unwrap(),
            64 * 1024 * 1024,
            Some(2),
            None,
            4,
            IngestSchema::KeyBytes,
            0,
        )
        .unwrap();
        assert_eq!(metas_single.len(), 30);
        for ci in 0..30 {
            let a = fs::read(out_files.path().join(format!("chunk-0-{ci}.bin"))).unwrap();
            let b = fs::read(out_single_tar.path().join(format!("chunk-0-{ci}.bin"))).unwrap();
            assert_eq!(
                a, b,
                "chunk {ci} bytes differed between files and single tar"
            );
        }

        // Multi-tar streaming (3 tar shards of 20 items each)
        let mut shard_paths = Vec::new();
        for s in 0..3 {
            let tp = src_dir.path().join(format!("shard_{s}.tar"));
            make_test_tar(&tp, &tar_refs[s * 20..(s + 1) * 20]);
            shard_paths.push(tp.to_string_lossy().into_owned());
        }
        let out_multi_tar = tempfile::tempdir().unwrap();
        let metas_multi = write_chunks_from_tar_impl(
            &shard_paths,
            out_multi_tar.path().to_str().unwrap(),
            64 * 1024 * 1024,
            Some(2),
            None,
            4,
            IngestSchema::KeyBytes,
            0,
        )
        .unwrap();
        assert_eq!(metas_multi.len(), 30);
        for ci in 0..30 {
            let a = fs::read(out_files.path().join(format!("chunk-0-{ci}.bin"))).unwrap();
            let b = fs::read(out_multi_tar.path().join(format!("chunk-0-{ci}.bin"))).unwrap();
            assert_eq!(
                a, b,
                "chunk {ci} bytes differed between files and multi tar"
            );
        }

        // Mid-stream read error after earlier waves already flushed `.tmp` chunks must roll back EVERYTHING!
        let mut bad_paths = paths.clone();
        bad_paths.push(
            src_dir
                .path()
                .join("does_not_exist.bin")
                .to_string_lossy()
                .into_owned(),
        );
        let out_err = tempfile::tempdir().unwrap();
        let err = write_chunks_from_files_impl(
            &bad_paths,
            None,
            out_err.path().to_str().unwrap(),
            64 * 1024 * 1024,
            Some(2),
            None,
            4,
            IngestSchema::KeyBytes,
            0,
        );
        assert!(err.is_err());
        let leftovers: Vec<String> = fs::read_dir(out_err.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            leftovers.is_empty(),
            "failed streaming ingest leaked files: {leftovers:?}"
        );
    }
}
