//! Component #3: GIL-Free Parallel Tar / Small-File Ingestion & LitData Chunk Writer
//!
//! Streams `.tar`, `.tar.gz`/`.tgz`, `.tar.zst`/`.tzst` archives or lists of small files
//! in parallel via Rayon and writes exact LitData `.bin` chunks (both classic uncompressed
//! and `LDFZ01\0\0` batch-framed zstd with parallel Rayon frame compression!) plus chunk
//! metadata compatible with `StreamingDataset` + `index.json`.

use crate::chunk_reader::{FRAMED_MAGIC, FRAMED_PREFIX_LEN, FRAMED_VERSION, FRAME_DESC_LEN};
use flate2::read::MultiGzDecoder;
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::Path;

const DEFAULT_ZSTD_LEVEL: i32 = 4;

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
            let key_len = u32::try_from(key_bytes.len())
                .map_err(|_| "item key exceeds 4 GiB".to_string())?;
            let mut out = Vec::with_capacity(8 + payload.len() + key_bytes.len());
            out.extend_from_slice(&data_len.to_le_bytes());
            out.extend_from_slice(&key_len.to_le_bytes());
            out.extend_from_slice(payload);
            out.extend_from_slice(key_bytes);
            Ok(out)
        }
        IngestSchema::BytesOnly => {
            let data_len = u32::try_from(payload.len())
                .map_err(|_| "item payload exceeds 4 GiB".to_string())?;
            let mut out = Vec::with_capacity(4 + payload.len());
            out.extend_from_slice(&data_len.to_le_bytes());
            out.extend_from_slice(payload);
            Ok(out)
        }
    }
}

/// Build an exact LitData classic uncompressed `.bin` chunk (`u32 num_items` + `u32 offsets[N+1]` + payloads).
pub fn build_classic_chunk_bytes(items: &[Vec<u8>]) -> Result<Vec<u8>, String> {
    let n = items.len();
    let header_bytes = 4usize
        .checked_add(
            n.checked_add(1)
                .and_then(|c| c.checked_mul(4))
                .ok_or_else(|| "chunk header size overflow".to_string())?,
        )
        .ok_or_else(|| "chunk header size overflow".to_string())?;
    let payload_bytes: usize = items.iter().map(|it| it.len()).sum();
    let total_bytes = header_bytes
        .checked_add(payload_bytes)
        .ok_or_else(|| "chunk byte size overflow".to_string())?;
    if total_bytes > u32::MAX as usize {
        return Err(format!(
            "classic chunk size ({total_bytes} bytes) exceeds 4 GiB uint32 offset limit"
        ));
    }

    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&(n as u32).to_le_bytes());
    let mut cur = header_bytes as u32;
    out.extend_from_slice(&cur.to_le_bytes());
    for it in items {
        cur += it.len() as u32;
        out.extend_from_slice(&cur.to_le_bytes());
    }
    for it in items {
        out.extend_from_slice(it);
    }
    Ok(out)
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
    let k = frame_rows.max(1);
    let n_frames = n.div_ceil(k);

    // Logical offsets relative to concatenated uncompressed item payloads.
    let mut logical = Vec::with_capacity(n + 1);
    let mut cur: u64 = 0;
    logical.push(0u32);
    for it in items {
        cur += it.len() as u64;
        if cur > u32::MAX as u64 {
            return Err("LDFZ01 uncompressed chunk exceeds 4 GiB uint32 offset limit".to_string());
        }
        logical.push(cur as u32);
    }

    // Compress all frames in parallel via Rayon!
    let compressed_frames: Result<Vec<(u32, u32, u32, Vec<u8>)>, String> = (0..n_frames)
        .into_par_iter()
        .map(|fi| {
            let first = fi * k;
            let end = (first + k).min(n);
            let n_items = end - first;
            let uncomp_len = (logical[end] - logical[first]) as usize;
            let mut raw = Vec::with_capacity(uncomp_len);
            for it in &items[first..end] {
                raw.extend_from_slice(it);
            }
            let comp = zstd::bulk::compress(&raw, zstd_level)
                .map_err(|e| format!("zstd compress frame {fi} failed: {e}"))?;
            Ok((first as u32, n_items as u32, uncomp_len as u32, comp))
        })
        .collect();
    let compressed_frames = compressed_frames?;

    let offsets_bytes = (n + 1) * 4;
    let table_bytes = n_frames * FRAME_DESC_LEN;
    let payload_off = FRAMED_PREFIX_LEN + offsets_bytes + table_bytes;
    let total_comp: usize = compressed_frames.iter().map(|(_, _, _, c)| c.len()).sum();
    let total_bytes = payload_off + total_comp;

    let mut out = Vec::with_capacity(total_bytes);
    // 24-byte prefix: <8sHHIII
    out.extend_from_slice(FRAMED_MAGIC);
    out.extend_from_slice(&FRAMED_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(k as u32).to_le_bytes());
    out.extend_from_slice(&(n_frames as u32).to_le_bytes());

    // Offsets table: u32[n + 1]
    for off in &logical {
        out.extend_from_slice(&off.to_le_bytes());
    }

    // Frame descriptors: <IIQII
    let mut coff = payload_off as u64;
    for &(first, n_items, uncomp_len, ref comp) in &compressed_frames {
        let comp_len = u32::try_from(comp.len())
            .map_err(|_| "compressed frame exceeds 4 GiB".to_string())?;
        out.extend_from_slice(&first.to_le_bytes());
        out.extend_from_slice(&n_items.to_le_bytes());
        out.extend_from_slice(&coff.to_le_bytes());
        out.extend_from_slice(&comp_len.to_le_bytes());
        out.extend_from_slice(&uncomp_len.to_le_bytes());
        coff += comp.len() as u64;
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
        return Ok(Some(lvl));
    }
    Err(format!(
        "unsupported compression {spec:?}; expected None, 'zstd', or 'zstd:<level>'"
    ))
}

/// Read all regular-file entries from a `.tar`, `.tar.gz`/`.tgz`, or `.tar.zst`/`.tzst` archive.
pub fn read_tar_entries(tar_path: &str) -> Result<Vec<(String, Vec<u8>)>, String> {
    let file = File::open(tar_path).map_err(|e| format!("open {tar_path}: {e}"))?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);

    // Sniff magic bytes to handle plain tar, gzip, and zstd regardless of filename extension.
    let mut magic = [0u8; 4];
    let n = reader
        .read(&mut magic)
        .map_err(|e| format!("read magic {tar_path}: {e}"))?;
    let lower = tar_path.to_ascii_lowercase();
    let is_zstd = (n >= 4 && magic == [0x28, 0xB5, 0x2F, 0xFD])
        || lower.ends_with(".zst")
        || lower.ends_with(".tzst");
    let is_gzip =
        (n >= 2 && magic[0] == 0x1F && magic[1] == 0x8B) || lower.ends_with(".gz") || lower.ends_with(".tgz");

    // Reopen cleanly from offset 0 so decoders read the full stream.
    let file = File::open(tar_path).map_err(|e| format!("reopen {tar_path}: {e}"))?;
    let buf = BufReader::with_capacity(256 * 1024, file);

    let mut out = Vec::new();
    if is_zstd {
        let dec = zstd::stream::read::Decoder::new(buf)
            .map_err(|e| format!("zstd decoder for {tar_path}: {e}"))?;
        extract_tar_stream(dec, &mut out)?;
    } else if is_gzip {
        let dec = MultiGzDecoder::new(buf);
        extract_tar_stream(dec, &mut out)?;
    } else {
        extract_tar_stream(buf, &mut out)?;
    }
    Ok(out)
}

fn extract_tar_stream<R: Read>(reader: R, out: &mut Vec<(String, Vec<u8>)>) -> Result<(), String> {
    let mut archive = tar::Archive::new(reader);
    let entries = archive
        .entries()
        .map_err(|e| format!("tar entries error: {e}"))?;
    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| format!("tar entry error: {e}"))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path_str = entry
            .path()
            .map_err(|e| format!("tar entry path error: {e}"))?
            .to_string_lossy()
            .into_owned();
        let size_hint = entry.size() as usize;
        let mut data = Vec::with_capacity(size_hint);
        entry
            .read_to_end(&mut data)
            .map_err(|e| format!("read tar entry {path_str}: {e}"))?;
        out.push((path_str, data));
    }
    Ok(())
}

/// Partition encoded items into chunk groups respecting `max_chunk_bytes` and optional `max_chunk_size`,
/// then build + write all chunks in parallel across Rayon threads!
pub fn write_encoded_items_to_chunks(
    encoded_items: Vec<Vec<u8>>,
    output_dir: &str,
    max_chunk_bytes: usize,
    max_chunk_size: Option<usize>,
    zstd_level: Option<i32>,
    compression_batch_size: usize,
    rank: usize,
) -> Result<Vec<ChunkMeta>, String> {
    fs::create_dir_all(output_dir).map_err(|e| format!("create_dir_all {output_dir}: {e}"))?;
    if encoded_items.is_empty() {
        return Ok(Vec::new());
    }

    // Partition items deterministically into chunk groups (exact ordering preserved!).
    let mut groups: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut cur_group: Vec<Vec<u8>> = Vec::new();
    let mut cur_bytes: usize = 8; // header base (4 + 4)

    for item in encoded_items {
        let item_cost = item.len() + 4; // payload + 4-byte offset entry
        let hit_bytes = !cur_group.is_empty() && max_chunk_bytes > 0 && cur_bytes + item_cost > max_chunk_bytes;
        let hit_size = !cur_group.is_empty() && max_chunk_size.is_some_and(|lim| cur_group.len() >= lim);
        if hit_bytes || hit_size {
            groups.push(std::mem::take(&mut cur_group));
            cur_bytes = 8;
        }
        cur_bytes += item_cost;
        cur_group.push(item);
    }
    if !cur_group.is_empty() {
        groups.push(cur_group);
    }

    // Build and write chunks in parallel via Rayon!
    let out_dir = Path::new(output_dir);
    let metas: Result<Vec<ChunkMeta>, String> = groups
        .into_par_iter()
        .enumerate()
        .map(|(chunk_idx, items)| {
            let num_items = items.len();
            let raw_chunk = match zstd_level {
                Some(level) => build_framed_zstd_chunk_bytes(&items, compression_batch_size, level)?,
                None => build_classic_chunk_bytes(&items)?,
            };
            let filename = format!("chunk-{rank}-{chunk_idx}.bin");
            let full_path = out_dir.join(&filename);
            let mut file =
                File::create(&full_path).map_err(|e| format!("create {full_path:?}: {e}"))?;
            file.write_all(&raw_chunk)
                .map_err(|e| format!("write {full_path:?}: {e}"))?;
            Ok(ChunkMeta {
                filename,
                chunk_size: num_items,
                chunk_bytes: raw_chunk.len(),
                dim: None,
            })
        })
        .collect();

    metas
}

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
    // Read all tar archives in parallel via Rayon while preserving deterministic archive order!
    let per_tar: Result<Vec<Vec<Vec<u8>>>, String> = tar_paths
        .par_iter()
        .map(|tp| {
            let entries = read_tar_entries(tp)?;
            entries
                .into_iter()
                .map(|(k, v)| encode_item(schema, &k, &v))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect();
    let encoded: Vec<Vec<u8>> = per_tar?.into_iter().flatten().collect();
    write_encoded_items_to_chunks(
        encoded,
        output_dir,
        max_chunk_bytes,
        max_chunk_size,
        zstd_level,
        compression_batch_size,
        rank,
    )
}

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
    // Read and encode all small files in parallel via Rayon (deterministic order preserved!).
    let encoded: Result<Vec<Vec<u8>>, String> = file_paths
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let payload = fs::read(p).map_err(|e| format!("read {p}: {e}"))?;
            let key = match keys {
                Some(ks) => ks[i].as_str(),
                None => Path::new(p)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(p.as_str()),
            };
            encode_item(schema, key, &payload)
        })
        .collect();
    write_encoded_items_to_chunks(
        encoded?,
        output_dir,
        max_chunk_bytes,
        max_chunk_size,
        zstd_level,
        compression_batch_size,
        rank,
    )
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
        metas_to_pydict(py, metas, parsed_schema, compression, compression_batch_size)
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
        metas_to_pydict(py, metas, parsed_schema, compression, compression_batch_size)
    }

    #[pyfunction]
    pub fn read_tar_entries_parallel<'py>(
        py: Python<'py>,
        tar_paths: Vec<String>,
    ) -> PyResult<Bound<'py, PyList>> {
        let entries = py
            .detach(move || -> Result<Vec<(String, Vec<u8>)>, String> {
                let per_tar: Result<Vec<Vec<(String, Vec<u8>)>>, String> =
                    tar_paths.par_iter().map(|tp| read_tar_entries(tp)).collect();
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
}
