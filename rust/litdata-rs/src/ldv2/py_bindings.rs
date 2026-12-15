//! PyO3 bindings exposing the LDV2 Rust engine to `litdata.ldv2` in Python.

use std::collections::HashMap;
use std::os::raw::c_int;
use std::path::Path;
use std::sync::Arc;

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyFileNotFoundError, PyIOError, PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PyString};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use crate::ldv2::cache::DEFAULT_CACHE_BLOCK_SIZE;
use crate::ldv2::codecs::{
    zone_map_can_prune, SimpleZoneOp, ZoneMapStats, ZonePredicate, ZoneValue,
};
use crate::ldv2::crypto::KeyRing;
use crate::ldv2::dlpack::{
    ldv2_dlpack_elem_align, ldv2_dtype_to_dlpack,
    py::{export_py_capsule, PyLdv2DlpackView},
    validate_tensor_layout, AlignedBuffer, DlpackSource, K_DL_CPU,
};
use crate::ldv2::format::{
    generate_uuid_v4, hex_to_uuid, uuid_to_hex, BlobRefRow, BlobRefTables, InitSegmentEntry,
    Ldv2Error, Ldv2Result, SidecarProvenance, VideoSegmentRow, CODEC_NONE, COL_FLAG_HAS_ZONE_MAP,
    COL_FLAG_ZONE_ALL_NULL, COL_FLAG_ZONE_HAS_NAN, COL_FLAG_ZONE_HAS_NULLS,
    ENC_PACKED_GROUP_MEMBER, FILE_KIND_BASE_CHUNK, FILE_KIND_SIDECAR_CHUNK, TYPE_FIXED_TENSOR,
    TYPE_I16, TYPE_I32, TYPE_I64, TYPE_I8, TYPE_TIMESTAMP_NS, TYPE_U16, TYPE_U32, TYPE_U64,
    TYPE_U8,
};
use crate::ldv2::manifest::{
    blake3_256, build_base_chunk_dir_entry, compute_chunks_per_page, decode_dir_page, decode_ldsm,
    decode_ldsv_page, encode_base_dir_page_opts, encode_ldsm, encode_ldsv_page_with_codec,
    encode_sidecar_dir_page_opts, hex_hash32, parse_hex_hash32, BaseChunkDirEntry, ChunkDirHeader,
    ChunkSelectionInput, DecodedDirPage, DirSpanEntry, SidecarChunkDirEntry, SidecarChunkDirHeader,
    SnapshotRoot, ZoneMapEntry, LDSV_WEIGHTS_F32,
};
use crate::ldv2::planner::{plan_ranges, ByteRange, RangePlannerConfig};
use crate::ldv2::reader::{
    Backing, ChunkReaderV2, DecodedColumn, DecodedValues, DirChunkMeta, DirColumnSpec,
};
use crate::ldv2::store::{
    check_local_fs_safety, check_not_fuse, Ldv2AsyncUploader, Ldv2Prefetcher, Ldv2Store,
};
use crate::ldv2::writer::{
    write_chunk_to_file, write_chunk_to_vec, ChunkWriteOptions, ColumnInput, ColumnPayload,
    WrittenChunk,
};
use crate::pybuf::{BufferIntKind, ReadOnlyPyBuf, WritablePyBuf};

create_exception!(litdata._litdata_rs, Ldv2CasConflictError, PyException);

fn to_py_err(e: Ldv2Error) -> PyErr {
    match e {
        Ldv2Error::CasConflict(m) => Ldv2CasConflictError::new_err(m),
        Ldv2Error::NotFound(m) => PyFileNotFoundError::new_err(m),
        Ldv2Error::Io(m) => PyIOError::new_err(m),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn parse_key_ring(dek_map: Option<&Bound<'_, PyDict>>) -> PyResult<Option<KeyRing>> {
    let Some(dict) = dek_map else {
        return Ok(None);
    };
    if dict.is_empty() {
        return Ok(None);
    }
    let mut kr = KeyRing::new();
    for (k, v) in dict.iter() {
        let kid: u32 = k.extract()?;
        if let Ok(py_bytes) = v.cast::<PyBytes>() {
            kr.insert_slice(kid, py_bytes.as_bytes())
                .map_err(to_py_err)?;
        } else {
            let raw = Zeroizing::new(v.extract::<Vec<u8>>()?);
            kr.insert_slice(kid, &raw).map_err(to_py_err)?;
        }
    }
    Ok(Some(kr))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PyChunkWriteOpts {
    num_rows: u32,
    #[serde(default)]
    chunk_uuid_hex: Option<String>,
    #[serde(default)]
    align_4k: bool,
    #[serde(default = "default_true")]
    enable_stripe_crcs: bool,
    #[serde(default)]
    stripe_shift: Option<u8>,
    #[serde(default)]
    allow_plaintext_zone_maps: bool,
    #[serde(default = "default_max_frame_rows")]
    max_frame_rows: u32,
    #[serde(default = "default_max_frame_bytes")]
    max_frame_uncompressed_bytes: usize,
    #[serde(default)]
    group_codecs: Vec<(u32, u8, u8)>,
    #[serde(default)]
    key_id: Option<u32>,
    #[serde(default)]
    pytree_spec: Option<String>,
    #[serde(default)]
    user_metadata: Vec<(String, String)>,
    #[serde(default)]
    blob_ref_tables: Option<BlobRefTablesJson>,
    #[serde(default)]
    sidecar: Option<PySidecarOpts>,
    #[serde(default = "default_true")]
    sync_file: bool,
}

/// Validates that `cmv` is a 1D, read-only, contiguous byte (`"B"`) `memoryview` pointing at
/// the exact backing slice `raw` before slicing it via `PySequence_GetSlice`.
fn validate_chunk_mv_ptr(cmv: &Bound<'_, PyAny>, raw: &[u8]) -> Option<*mut pyo3::ffi::PyObject> {
    #[allow(unsafe_code)]
    let matches_raw = unsafe {
        if pyo3::ffi::PyMemoryView_Check(cmv.as_ptr()) != 0 {
            let mut view: pyo3::ffi::Py_buffer = std::mem::zeroed();
            if pyo3::ffi::PyObject_GetBuffer(
                cmv.as_ptr(),
                &mut view,
                pyo3::ffi::PyBUF_ND | pyo3::ffi::PyBUF_FORMAT | pyo3::ffi::PyBUF_STRIDES,
            ) == 0
            {
                let fmt_ok = !view.format.is_null()
                    && std::ffi::CStr::from_ptr(view.format).to_bytes() == b"B";
                let stride_ok = view.ndim == 1 && (view.strides.is_null() || *view.strides == 1);
                let ok = view.buf == raw.as_ptr().cast_mut().cast()
                    && view.len == raw.len() as pyo3::ffi::Py_ssize_t
                    && view.itemsize == 1
                    && view.readonly != 0
                    && fmt_ok
                    && stride_ok;
                pyo3::ffi::PyBuffer_Release(&mut view);
                ok
            } else {
                pyo3::ffi::PyErr_Clear();
                false
            }
        } else {
            false
        }
    };
    if matches_raw {
        Some(cmv.as_ptr())
    } else {
        None
    }
}

fn default_true() -> bool {
    true
}
fn default_max_frame_rows() -> u32 {
    1024
}
fn default_max_frame_bytes() -> usize {
    1024 * 1024
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PySidecarOpts {
    base_chunk_uuid_hex: String,
    base_snapshot_hash_hex: String,
    base_schema_fp: u64,
    base_num_rows: u32,
}

fn default_u32_max() -> u32 {
    u32::MAX
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct InitSegmentEntryJson {
    uri_id: u32,
    version_id_idx: u32,
    etag_hint64: u64,
    ftyp_off: u64,
    ftyp_len: u32,
    moov_off: u64,
    moov_len: u32,
    #[serde(default)]
    width: u16,
    #[serde(default)]
    height: u16,
    #[serde(default)]
    timescale: u32,
    #[serde(default)]
    track_id: u32,
    extradata: Vec<u8>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BlobRefTablesJson {
    ns_table: Vec<(u32, String)>,
    uri_table: Vec<(u32, String)>,
    #[serde(default)]
    version_id_table: Vec<String>,
    #[serde(default)]
    init_segment_table: Vec<InitSegmentEntryJson>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BlobRefRowJson {
    uri_id: u32,
    version_id_idx: u32,
    byte_off: u64,
    byte_len: u64,
    etag_hint64: u64,
    #[serde(default)]
    media_flags: u16,
    #[serde(default)]
    content_type_id: u16,
    #[serde(default)]
    blake3_64: u64,
}

impl From<BlobRefRowJson> for BlobRefRow {
    fn from(r: BlobRefRowJson) -> Self {
        Self {
            uri_id: r.uri_id,
            version_id_idx: r.version_id_idx,
            byte_off: r.byte_off,
            byte_len: r.byte_len,
            etag_hint64: r.etag_hint64,
            media_flags: r.media_flags,
            content_type_id: r.content_type_id,
            reserved_u32: 0,
            blake3_64: r.blake3_64,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct VideoSegmentRowJson {
    uri_id: u32,
    init_segment_id: u32,
    media_byte_off: u64,
    media_byte_len: u32,
    flags: u16,
    decode_start_dts_us: i64,
    requested_pts_start_us: i64,
    requested_pts_end_us: i64,
    codec_fourcc: [u8; 4],
    #[serde(default = "default_u32_max")]
    version_id_idx: u32,
    #[serde(default)]
    etag_hint64: u64,
}

impl From<VideoSegmentRowJson> for VideoSegmentRow {
    fn from(r: VideoSegmentRowJson) -> Self {
        Self {
            uri_id: r.uri_id,
            init_segment_id: r.init_segment_id,
            media_byte_off: r.media_byte_off,
            media_byte_len: r.media_byte_len,
            flags: r.flags,
            reserved16: 0,
            decode_start_dts_us: r.decode_start_dts_us,
            requested_pts_start_us: r.requested_pts_start_us,
            requested_pts_end_us: r.requested_pts_end_us,
            codec_fourcc: r.codec_fourcc,
            version_id_idx: r.version_id_idx,
            etag_hint64: r.etag_hint64,
        }
    }
}

type GroupLayoutsMap = HashMap<u32, Vec<(u32, u32, u16, u32)>>;

fn packed_member_byte_width(
    c: &crate::ldv2::format::ColumnDescriptor,
    num_rows: u32,
    shape_table: &[u32],
) -> u32 {
    if c.logical_type_id == TYPE_FIXED_TENSOR {
        if c.shape_ndim > 0 {
            let start = (c.shape_off as usize) / 4;
            let end = start.saturating_add(c.shape_ndim as usize);
            if let (Some(elem_w), Some(dims)) = (
                crate::ldv2::format::primitive_byte_width(c.elem_dtype_id),
                shape_table.get(start..end),
            ) {
                let mut total = elem_w as u64;
                let mut overflow = false;
                for &d in dims {
                    match total.checked_mul(u64::from(d)) {
                        Some(v) => total = v,
                        None => {
                            overflow = true;
                            break;
                        }
                    }
                }
                if !overflow {
                    if let Ok(bw) = u32::try_from(total) {
                        return bw;
                    }
                }
            }
        }
        if num_rows > 0 && c.uncompressed_bytes > 0 {
            return (c.uncompressed_bytes / (num_rows as u64)) as u32;
        }
        return 0;
    }
    crate::ldv2::format::primitive_byte_width(c.logical_type_id).unwrap_or(0) as u32
}

fn extract_group_layouts_from_written(written: &WrittenChunk) -> GroupLayoutsMap {
    let mut out: GroupLayoutsMap = HashMap::new();
    for c in &written.columns {
        if c.encoding_id == ENC_PACKED_GROUP_MEMBER {
            let phys = if c.logical_type_id == TYPE_FIXED_TENSOR {
                c.elem_dtype_id
            } else {
                c.logical_type_id
            };
            let bw = packed_member_byte_width(c, written.header.num_rows, &written.shape_table);
            out.entry(c.group_id)
                .or_default()
                .push((c.column_id, c.group_field_off, phys, bw));
        }
    }
    for members in out.values_mut() {
        members.sort_by_key(|m| m.1);
    }
    out
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PyBaseChunkDirEntryJson {
    chunk_uuid_hex: String,
    #[serde(default)]
    footer_auth_or_blake3_hex: String,
    schema_fingerprint: u64,
    chunk_bytes: u64,
    footer_off: u64,
    num_rows: u32,
    key_id: u32,
    footer_len: u32,
    #[serde(default)]
    footer_crc32c: u32,
    #[serde(default = "default_format_major")]
    format_major: u16,
    #[serde(default)]
    file_flags: u16,
    spans: Vec<DirSpanEntry>,
    zone_maps: Vec<ZoneMapEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    group_layouts: Option<GroupLayoutsMap>,
}

fn default_format_major() -> u16 {
    crate::ldv2::format::FORMAT_MAJOR
}

impl From<&BaseChunkDirEntry> for PyBaseChunkDirEntryJson {
    fn from(e: &BaseChunkDirEntry) -> Self {
        Self {
            chunk_uuid_hex: uuid_to_hex(&e.header.chunk_uuid),
            footer_auth_or_blake3_hex: hex_hash32(&e.header.footer_auth_or_blake3),
            schema_fingerprint: e.header.schema_fingerprint,
            chunk_bytes: e.header.chunk_bytes,
            footer_off: e.header.footer_off,
            num_rows: e.header.num_rows,
            key_id: e.header.key_id,
            footer_len: e.header.footer_len,
            footer_crc32c: e.header.footer_crc32c,
            format_major: e.header.format_major,
            file_flags: e.header.file_flags,
            spans: e.spans.clone(),
            zone_maps: e.zone_maps.clone(),
            group_layouts: None,
        }
    }
}

impl TryFrom<PyBaseChunkDirEntryJson> for BaseChunkDirEntry {
    type Error = Ldv2Error;
    fn try_from(j: PyBaseChunkDirEntryJson) -> Ldv2Result<Self> {
        let footer_auth_or_blake3 = if j.footer_auth_or_blake3_hex.is_empty() {
            [0u8; 32]
        } else {
            parse_hex_hash32(&j.footer_auth_or_blake3_hex)?
        };
        let span_count = u32::try_from(j.spans.len())
            .map_err(|_| Ldv2Error::InvalidArgument("span_count exceeds u32".into()))?;
        let zone_map_count = u32::try_from(j.zone_maps.len())
            .map_err(|_| Ldv2Error::InvalidArgument("zone_map_count exceeds u32".into()))?;
        Ok(Self {
            header: ChunkDirHeader {
                chunk_uuid: hex_to_uuid(&j.chunk_uuid_hex)?,
                footer_auth_or_blake3,
                schema_fingerprint: j.schema_fingerprint,
                chunk_bytes: j.chunk_bytes,
                footer_off: j.footer_off,
                num_rows: j.num_rows,
                key_id: j.key_id,
                footer_len: j.footer_len,
                footer_crc32c: j.footer_crc32c,
                span_count,
                zone_map_count,
                format_major: j.format_major,
                file_flags: j.file_flags,
                reserved: 0,
            },
            spans: j.spans,
            zone_maps: j.zone_maps,
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PySidecarChunkDirEntryJson {
    sidecar_uuid_hex: String,
    base_chunk_uuid_hex: String,
    #[serde(default)]
    footer_auth_or_blake3_hex: String,
    schema_fingerprint: u64,
    chunk_bytes: u64,
    footer_off: u64,
    num_rows: u32,
    key_id: u32,
    footer_len: u32,
    #[serde(default)]
    footer_crc32c: u32,
    #[serde(default = "default_format_major")]
    format_major: u16,
    #[serde(default)]
    file_flags: u16,
    spans: Vec<DirSpanEntry>,
    zone_maps: Vec<ZoneMapEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    group_layouts: Option<GroupLayoutsMap>,
}

impl From<&SidecarChunkDirEntry> for PySidecarChunkDirEntryJson {
    fn from(e: &SidecarChunkDirEntry) -> Self {
        Self {
            sidecar_uuid_hex: uuid_to_hex(&e.header.sidecar_uuid),
            base_chunk_uuid_hex: uuid_to_hex(&e.header.base_chunk_uuid),
            footer_auth_or_blake3_hex: hex_hash32(&e.header.footer_auth_or_blake3),
            schema_fingerprint: e.header.schema_fingerprint,
            chunk_bytes: e.header.chunk_bytes,
            footer_off: e.header.footer_off,
            num_rows: e.header.num_rows,
            key_id: e.header.key_id,
            footer_len: e.header.footer_len,
            footer_crc32c: e.header.footer_crc32c,
            format_major: e.header.format_major,
            file_flags: e.header.file_flags,
            spans: e.spans.clone(),
            zone_maps: e.zone_maps.clone(),
            group_layouts: None,
        }
    }
}

impl TryFrom<PySidecarChunkDirEntryJson> for SidecarChunkDirEntry {
    type Error = Ldv2Error;
    fn try_from(j: PySidecarChunkDirEntryJson) -> Ldv2Result<Self> {
        let footer_auth_or_blake3 = if j.footer_auth_or_blake3_hex.is_empty() {
            [0u8; 32]
        } else {
            parse_hex_hash32(&j.footer_auth_or_blake3_hex)?
        };
        let span_count = u32::try_from(j.spans.len())
            .map_err(|_| Ldv2Error::InvalidArgument("span_count exceeds u32".into()))?;
        let zone_map_count = u32::try_from(j.zone_maps.len())
            .map_err(|_| Ldv2Error::InvalidArgument("zone_map_count exceeds u32".into()))?;
        Ok(Self {
            header: SidecarChunkDirHeader {
                sidecar_uuid: hex_to_uuid(&j.sidecar_uuid_hex)?,
                base_chunk_uuid: hex_to_uuid(&j.base_chunk_uuid_hex)?,
                footer_auth_or_blake3,
                schema_fingerprint: j.schema_fingerprint,
                chunk_bytes: j.chunk_bytes,
                footer_off: j.footer_off,
                num_rows: j.num_rows,
                key_id: j.key_id,
                footer_len: j.footer_len,
                footer_crc32c: j.footer_crc32c,
                span_count,
                zone_map_count,
                format_major: j.format_major,
                file_flags: j.file_flags,
                reserved: 0,
            },
            spans: j.spans,
            zone_maps: j.zone_maps,
        })
    }
}

/// Extracts non-negative row indices from either a contiguous integer NumPy array (`int64`,
/// `uint64`, `int32`, `uint32`) via the C buffer protocol (zero Python int boxing!) or any
/// Python sequence (`list[int]`, `tuple[int]`, `range`).
fn extract_row_indices_usize(obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(buf) = ReadOnlyPyBuf::acquire(obj) {
        if let Some(kind) = buf.int_kind() {
            let s = buf.as_send_slice();
            let raw = unsafe { s.as_bytes() };
            match kind {
                BufferIntKind::I64 => {
                    let mut out = Vec::with_capacity(raw.len() / 8);
                    for &c in raw.as_chunks::<8>().0 {
                        let v = i64::from_ne_bytes(c);
                        if v < 0 {
                            return Err(PyValueError::new_err(format!("negative row index: {v}")));
                        }
                        out.push(v as usize);
                    }
                    return Ok(out);
                }
                BufferIntKind::U64 => {
                    let mut out = Vec::with_capacity(raw.len() / 8);
                    for &c in raw.as_chunks::<8>().0 {
                        let v = u64::from_ne_bytes(c);
                        out.push(usize::try_from(v).map_err(|_| {
                            PyValueError::new_err(format!("row index overflows usize: {v}"))
                        })?);
                    }
                    return Ok(out);
                }
                BufferIntKind::I32 => {
                    let mut out = Vec::with_capacity(raw.len() / 4);
                    for &c in raw.as_chunks::<4>().0 {
                        let v = i32::from_ne_bytes(c);
                        if v < 0 {
                            return Err(PyValueError::new_err(format!("negative row index: {v}")));
                        }
                        out.push(v as usize);
                    }
                    return Ok(out);
                }
                BufferIntKind::U32 => {
                    let mut out = Vec::with_capacity(raw.len() / 4);
                    for &c in raw.as_chunks::<4>().0 {
                        out.push(u32::from_ne_bytes(c) as usize);
                    }
                    return Ok(out);
                }
                _ => {}
            }
        }
    }
    obj.extract::<Vec<usize>>()
}

/// Extracts `u32` row indices via zero-boxing C buffer protocol or Python sequence fallback.
fn extract_row_indices_u32(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    if let Ok(buf) = ReadOnlyPyBuf::acquire(obj) {
        if let Some(kind) = buf.int_kind() {
            let s = buf.as_send_slice();
            let raw = unsafe { s.as_bytes() };
            match kind {
                BufferIntKind::I64 => {
                    let mut out = Vec::with_capacity(raw.len() / 8);
                    for &c in raw.as_chunks::<8>().0 {
                        let v = i64::from_ne_bytes(c);
                        out.push(u32::try_from(v).map_err(|_| {
                            PyValueError::new_err(format!("row index out of u32 range: {v}"))
                        })?);
                    }
                    return Ok(out);
                }
                BufferIntKind::U64 => {
                    let mut out = Vec::with_capacity(raw.len() / 8);
                    for &c in raw.as_chunks::<8>().0 {
                        let v = u64::from_ne_bytes(c);
                        out.push(u32::try_from(v).map_err(|_| {
                            PyValueError::new_err(format!("row index out of u32 range: {v}"))
                        })?);
                    }
                    return Ok(out);
                }
                BufferIntKind::I32 => {
                    let mut out = Vec::with_capacity(raw.len() / 4);
                    for &c in raw.as_chunks::<4>().0 {
                        let v = i32::from_ne_bytes(c);
                        out.push(u32::try_from(v).map_err(|_| {
                            PyValueError::new_err(format!("row index out of u32 range: {v}"))
                        })?);
                    }
                    return Ok(out);
                }
                BufferIntKind::U32 => {
                    let mut out = Vec::with_capacity(raw.len() / 4);
                    for &c in raw.as_chunks::<4>().0 {
                        out.push(u32::from_ne_bytes(c));
                    }
                    return Ok(out);
                }
                _ => {}
            }
        }
    }
    obj.extract::<Vec<u32>>()
}

/// Extracts raw bytes from any C-contiguous Python buffer (`bytes`, `bytearray`, `memoryview`,
/// NumPy `ndarray`) via the C buffer protocol in a single memcpy without Python sequence iteration.
fn extract_bytes_fast(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(b.as_bytes().to_vec());
    }
    if let Ok(buf) = ReadOnlyPyBuf::acquire(obj) {
        let s = buf.as_send_slice();
        return Ok(unsafe { s.as_bytes() }.to_vec());
    }
    obj.extract::<Vec<u8>>()
}

fn parse_column_inputs(cols: &Bound<'_, PyList>) -> PyResult<Vec<ColumnInput>> {
    let mut out = Vec::with_capacity(cols.len());
    for item in cols.iter() {
        let d = item.cast::<PyDict>()?;
        let column_id: u32 = d
            .get_item("column_id")?
            .ok_or_else(|| PyValueError::new_err("column missing column_id"))?
            .extract()?;
        let name: String = d
            .get_item("name")?
            .ok_or_else(|| PyValueError::new_err("column missing name"))?
            .extract()?;
        let kind: String = d
            .get_item("kind")?
            .ok_or_else(|| PyValueError::new_err("column missing kind"))?
            .extract()?;
        let validity: Option<Vec<u8>> = match d.get_item("validity")? {
            Some(v) if !v.is_none() => Some(extract_bytes_fast(&v)?),
            _ => None,
        };
        let codec_id: u8 = d
            .get_item("codec_id")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(0);
        let codec_param: u8 = d
            .get_item("codec_param")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(0);
        let force_standalone: bool = d
            .get_item("force_standalone")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(false);
        let explicit_group_id: Option<u32> = match d.get_item("explicit_group_id")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let align_4k: bool = d
            .get_item("align_4k")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(false);

        let payload = match kind.as_str() {
            "scalar" => ColumnPayload::Scalar {
                logical_type_id: d
                    .get_item("logical_type_id")?
                    .ok_or_else(|| PyValueError::new_err("scalar needs logical_type_id"))?
                    .extract()?,
                data: extract_bytes_fast(
                    &d.get_item("data")?
                        .ok_or_else(|| PyValueError::new_err("scalar needs data"))?,
                )?,
            },
            "fixed_tensor" => ColumnPayload::FixedTensor {
                elem_dtype_id: d
                    .get_item("elem_dtype_id")?
                    .ok_or_else(|| PyValueError::new_err("fixed_tensor needs elem_dtype_id"))?
                    .extract()?,
                shape: d
                    .get_item("shape")?
                    .ok_or_else(|| PyValueError::new_err("fixed_tensor needs shape"))?
                    .extract()?,
                data: extract_bytes_fast(
                    &d.get_item("data")?
                        .ok_or_else(|| PyValueError::new_err("fixed_tensor needs data"))?,
                )?,
            },
            "varlen" => ColumnPayload::VarLen {
                is_utf8: d
                    .get_item("is_utf8")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(false),
                offsets: d
                    .get_item("offsets")?
                    .ok_or_else(|| PyValueError::new_err("varlen needs offsets"))?
                    .extract()?,
                data: extract_bytes_fast(
                    &d.get_item("data")?
                        .ok_or_else(|| PyValueError::new_err("varlen needs data"))?,
                )?,
            },
            "list_varlen" => ColumnPayload::ListVarLen {
                elem_dtype_id: d
                    .get_item("elem_dtype_id")?
                    .ok_or_else(|| PyValueError::new_err("list_varlen needs elem_dtype_id"))?
                    .extract()?,
                list_depth: d
                    .get_item("list_depth")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(1),
                offset_levels: d
                    .get_item("offset_levels")?
                    .ok_or_else(|| PyValueError::new_err("list_varlen needs offset_levels"))?
                    .extract()?,
                data: extract_bytes_fast(
                    &d.get_item("data")?
                        .ok_or_else(|| PyValueError::new_err("list_varlen needs data"))?,
                )?,
            },
            "var_tensor" => ColumnPayload::VarTensor {
                elem_dtype_id: d
                    .get_item("elem_dtype_id")?
                    .ok_or_else(|| PyValueError::new_err("var_tensor needs elem_dtype_id"))?
                    .extract()?,
                shape_dims: d
                    .get_item("shape_dims")?
                    .ok_or_else(|| PyValueError::new_err("var_tensor needs shape_dims"))?
                    .extract()?,
                row_offsets: d
                    .get_item("row_offsets")?
                    .ok_or_else(|| PyValueError::new_err("var_tensor needs row_offsets"))?
                    .extract()?,
                row_shapes: d
                    .get_item("row_shapes")?
                    .ok_or_else(|| PyValueError::new_err("var_tensor needs row_shapes"))?
                    .extract()?,
                data: extract_bytes_fast(
                    &d.get_item("data")?
                        .ok_or_else(|| PyValueError::new_err("var_tensor needs data"))?,
                )?,
            },
            "blob_ref" => {
                let rows_json: String = d
                    .get_item("rows_json")?
                    .ok_or_else(|| PyValueError::new_err("blob_ref needs rows_json"))?
                    .extract()?;
                let rows: Vec<BlobRefRowJson> = serde_json::from_str(&rows_json)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                ColumnPayload::BlobRef {
                    rows: rows.into_iter().map(Into::into).collect(),
                }
            }
            "video_segment" => {
                let rows_json: String = d
                    .get_item("rows_json")?
                    .ok_or_else(|| PyValueError::new_err("video_segment needs rows_json"))?
                    .extract()?;
                let rows: Vec<VideoSegmentRowJson> = serde_json::from_str(&rows_json)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                ColumnPayload::VideoSegment {
                    rows: rows.into_iter().map(Into::into).collect(),
                }
            }
            "temporal_array" => ColumnPayload::TemporalArray {
                clip_offsets: d
                    .get_item("clip_offsets")?
                    .ok_or_else(|| PyValueError::new_err("temporal_array needs clip_offsets"))?
                    .extract()?,
                frame_offsets: d
                    .get_item("frame_offsets")?
                    .ok_or_else(|| PyValueError::new_err("temporal_array needs frame_offsets"))?
                    .extract()?,
                data: extract_bytes_fast(
                    &d.get_item("data")?
                        .ok_or_else(|| PyValueError::new_err("temporal_array needs data"))?,
                )?,
            },
            "arrow_passthrough" => ColumnPayload::ArrowPassthrough {
                frames: d
                    .get_item("frames")?
                    .ok_or_else(|| PyValueError::new_err("arrow_passthrough needs frames"))?
                    .extract()?,
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown column payload kind: {other}"
                )));
            }
        };

        out.push(ColumnInput {
            column_id,
            name,
            payload,
            validity,
            codec_id,
            codec_param,
            force_standalone,
            explicit_group_id,
            align_4k,
        });
    }
    Ok(out)
}

fn build_write_options(opts_json: &str, dek: Option<&[u8]>) -> PyResult<(u32, ChunkWriteOptions)> {
    let opts: PyChunkWriteOpts =
        serde_json::from_str(opts_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let chunk_uuid = match opts.chunk_uuid_hex {
        Some(h) => Some(hex_to_uuid(&h).map_err(to_py_err)?),
        None => None,
    };
    let encryption = match (opts.key_id, dek) {
        (Some(kid), Some(d)) => {
            if d.len() != 32 {
                return Err(PyValueError::new_err("DEK must be 32 bytes"));
            }
            let mut arr = [0u8; 32];
            arr.copy_from_slice(d);
            Some((kid, arr))
        }
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "key_id and dek must both be set or both omitted",
            ));
        }
    };
    let (file_kind, sidecar_provenance) = match opts.sidecar {
        Some(s) => (
            FILE_KIND_SIDECAR_CHUNK,
            Some(SidecarProvenance {
                base_chunk_uuid: hex_to_uuid(&s.base_chunk_uuid_hex).map_err(to_py_err)?,
                base_snapshot_hash: hex_to_uuid(&s.base_snapshot_hash_hex).map_err(to_py_err)?,
                base_schema_fp: s.base_schema_fp,
                base_num_rows: s.base_num_rows,
                reserved: 0,
            }),
        ),
        None => (FILE_KIND_BASE_CHUNK, None),
    };
    let blob_ref_tables = opts.blob_ref_tables.map(|t| BlobRefTables {
        ns_table: t.ns_table,
        uri_table: t.uri_table,
        version_id_table: t.version_id_table,
        init_segment_table: t
            .init_segment_table
            .into_iter()
            .map(|e| InitSegmentEntry {
                uri_id: e.uri_id,
                version_id_idx: e.version_id_idx,
                etag_hint64: e.etag_hint64,
                ftyp_off: e.ftyp_off,
                ftyp_len: e.ftyp_len,
                moov_off: e.moov_off,
                moov_len: e.moov_len,
                width: e.width,
                height: e.height,
                timescale: e.timescale,
                track_id: e.track_id,
                extradata: e.extradata,
            })
            .collect(),
    });
    Ok((
        opts.num_rows,
        ChunkWriteOptions {
            chunk_uuid,
            file_kind,
            align_4k: opts.align_4k,
            enable_stripe_crcs: opts.enable_stripe_crcs,
            stripe_shift: opts.stripe_shift,
            encryption,
            allow_plaintext_zone_maps: opts.allow_plaintext_zone_maps,
            max_frame_rows: opts.max_frame_rows,
            max_frame_uncompressed_bytes: opts.max_frame_uncompressed_bytes,
            group_codecs: opts.group_codecs,
            pytree_spec: opts.pytree_spec,
            sidecar_provenance,
            user_metadata: opts.user_metadata,
            blob_ref_tables,
            extra_tlvs: Vec::new(),
            sparse_row_indices: None,
            sync_file: opts.sync_file,
        },
    ))
}

fn written_to_dir_entry_json(written: &WrittenChunk) -> PyResult<String> {
    let dir_entry = build_base_chunk_dir_entry(written).map_err(to_py_err)?;
    let mut j = PyBaseChunkDirEntryJson::from(&dir_entry);
    let gl = extract_group_layouts_from_written(written);
    if !gl.is_empty() {
        j.group_layouts = Some(gl);
    }
    serde_json::to_string(&j).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (columns, options_json, dek=None))]
pub fn ldv2_write_chunk<'py>(
    py: Python<'py>,
    columns: &Bound<'py, PyList>,
    options_json: &str,
    dek: Option<&[u8]>,
) -> PyResult<(Bound<'py, PyBytes>, String)> {
    let col_inputs = parse_column_inputs(columns)?;
    let (num_rows, mut opts) = build_write_options(options_json, dek)?;
    let written = py.detach(|| {
        let res = write_chunk_to_vec(num_rows, col_inputs, &opts);
        if let Some((_, ref mut key)) = opts.encryption {
            zeroize::Zeroize::zeroize(key);
        }
        res
    });
    let written = written.map_err(to_py_err)?;
    let dir_json = written_to_dir_entry_json(&written)?;
    Ok((PyBytes::new(py, &written.bytes), dir_json))
}

#[pyfunction]
#[pyo3(signature = (path, columns, options_json, dek=None))]
pub fn ldv2_write_chunk_file(
    py: Python<'_>,
    path: &str,
    columns: &Bound<'_, PyList>,
    options_json: &str,
    dek: Option<&[u8]>,
) -> PyResult<String> {
    let target_path = Path::new(path);
    check_not_fuse(target_path.parent().unwrap_or(target_path)).map_err(to_py_err)?;
    let col_inputs = parse_column_inputs(columns)?;
    let (num_rows, mut opts) = build_write_options(options_json, dek)?;
    let path_owned = path.to_owned();
    let written = py
        .detach(|| {
            let res = write_chunk_to_file(Path::new(&path_owned), num_rows, col_inputs, &opts);
            if let Some((_, ref mut key)) = opts.encryption {
                zeroize::Zeroize::zeroize(key);
            }
            res
        })
        .map_err(to_py_err)?;
    written_to_dir_entry_json(&written)
}

/// Zero-copy read-only Python buffer view backed by an `Arc<Mmap>` or `Arc<Vec<u8>>`
/// into an immutable `.ld2` chunk. Safe across free-threaded Python 3.14t (`GIL=0`) workers.
#[pyclass(frozen, name = "Ldv2BufferSlice", module = "litdata._litdata_rs")]
pub struct PyLdv2BufferSlice {
    backing: Backing,
    offset: usize,
    len: usize,
}

#[pymethods]
impl PyLdv2BufferSlice {
    fn __len__(&self) -> usize {
        self.len
    }

    fn __getitem__(&self, idx: isize) -> PyResult<u8> {
        let len = self.len as isize;
        let resolved = if idx < 0 { idx + len } else { idx };
        if resolved < 0 || resolved >= len {
            return Err(PyIndexError::new_err("Ldv2BufferSlice index out of range"));
        }
        Ok(self.backing.as_slice()[self.offset + (resolved as usize)])
    }

    fn tobytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let s = &self.backing.as_slice()[self.offset..self.offset + self.len];
        PyBytes::new(py, s)
    }

    #[allow(unsafe_code)]
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "Py_buffer view is null",
            ));
        }
        let this = slf.borrow();
        let slice = &this.backing.as_slice()[this.offset..this.offset + this.len];
        let ptr = slice.as_ptr() as *mut std::ffi::c_void;
        let rc = pyo3::ffi::PyBuffer_FillInfo(
            view,
            slf.as_ptr(),
            ptr,
            this.len as isize,
            1, // readonly
            flags,
        );
        if rc != 0 {
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }

    #[pyo3(signature = (dtype_id, shape, byte_offset=0))]
    fn view(
        &self,
        dtype_id: u16,
        shape: Vec<i64>,
        byte_offset: usize,
    ) -> PyResult<PyLdv2DlpackView> {
        PyLdv2DlpackView::new(
            DlpackSource::ReadOnlySlice {
                backing: self.backing.clone(),
                offset: self.offset,
                len: self.len,
            },
            dtype_id,
            &shape,
            byte_offset,
            true,
        )
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        (K_DL_CPU, 0)
    }

    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&Bound<'py, PyAny>>,
        max_version: Option<(i64, i64)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let dim = i64::try_from(self.len)
            .map_err(|_| PyValueError::new_err("Ldv2BufferSlice length exceeds i64::MAX"))?;
        let layout = validate_tensor_layout(self.len, TYPE_U8, &[dim], 0)?;
        let src = DlpackSource::ReadOnlySlice {
            backing: self.backing.clone(),
            offset: self.offset,
            len: self.len,
        };
        export_py_capsule(
            py,
            &src,
            &layout,
            true,
            stream,
            max_version,
            dl_device,
            copy,
        )
    }
}

/// Zero-copy writable buffer owning a decoded Rust `Vec<u8>`, exposed to NumPy via PEP 3118
/// (`np.frombuffer(buf, dtype=...)` yields a writable array with ZERO extra copies) and to
/// PyTorch/NumPy/JAX via zero-copy DLPack (`__dlpack__` / `__dlpack_device__` / `.view(...)`).
///
/// Backed by a pure-Rust `Arc<AlignedBuffer>` so exported DLPack tensors remain 100% memory-safe
/// and GIL-free to deallocate even after the Python `Ldv2OwnedBuffer` wrapper is garbage-collected.
#[pyclass(frozen, name = "Ldv2OwnedBuffer", module = "litdata._litdata_rs")]
pub struct PyLdv2OwnedBuffer {
    inner: Arc<AlignedBuffer>,
}

impl PyLdv2OwnedBuffer {
    pub fn from_vec(v: Vec<u8>) -> Self {
        Self {
            inner: Arc::new(AlignedBuffer::from_vec(v)),
        }
    }
}

#[pymethods]
impl PyLdv2OwnedBuffer {
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn tobytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let guard = self.inner.acquire_reader()?;
        Ok(PyBytes::new(py, guard.as_slice()))
    }

    #[pyo3(signature = (dtype_id, shape, byte_offset=0, readonly=false))]
    fn view(
        &self,
        dtype_id: u16,
        shape: Vec<i64>,
        byte_offset: usize,
        readonly: bool,
    ) -> PyResult<PyLdv2DlpackView> {
        PyLdv2DlpackView::new(
            DlpackSource::Owned(Arc::clone(&self.inner)),
            dtype_id,
            &shape,
            byte_offset,
            readonly,
        )
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        (K_DL_CPU, 0)
    }

    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&Bound<'py, PyAny>>,
        max_version: Option<(i64, i64)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let len = self.inner.len();
        let dim = i64::try_from(len)
            .map_err(|_| PyValueError::new_err("Ldv2OwnedBuffer length exceeds i64::MAX"))?;
        let layout = validate_tensor_layout(len, TYPE_U8, &[dim], 0)?;
        let src = DlpackSource::Owned(Arc::clone(&self.inner));
        export_py_capsule(
            py,
            &src,
            &layout,
            false,
            stream,
            max_version,
            dl_device,
            copy,
        )
    }

    #[allow(unsafe_code)]
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "Py_buffer view is null",
            ));
        }
        let this = slf.borrow();
        this.inner.acquire_writable_export()?;
        let ptr = this.inner.as_mut_ptr() as *mut std::ffi::c_void;
        let rc = pyo3::ffi::PyBuffer_FillInfo(
            view,
            slf.as_ptr(),
            ptr,
            this.inner.len() as isize,
            0, // writable: uniquely owned raw allocation with active-export tracking
            flags,
        );
        if rc != 0 {
            this.inner.release_writable_export();
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }

    #[allow(unsafe_code)]
    unsafe fn __releasebuffer__(&self, view: *mut pyo3::ffi::Py_buffer) {
        if view.is_null() {
            return;
        }
        self.inner.release_writable_export();
    }
}

#[pyclass(frozen, name = "ChunkReaderV2", module = "litdata._litdata_rs")]
pub struct PyChunkReaderV2 {
    inner: Arc<ChunkReaderV2>,
}

#[pymethods]
impl PyChunkReaderV2 {
    #[staticmethod]
    #[pyo3(signature = (path, dek_map=None, require_encryption=false, sequential=false))]
    pub fn open_file(
        py: Python<'_>,
        path: &str,
        dek_map: Option<&Bound<'_, PyDict>>,
        require_encryption: bool,
        sequential: bool,
    ) -> PyResult<Self> {
        let kr = parse_key_ring(dek_map)?;
        let path_owned = path.to_owned();
        let inner = py
            .detach(move || {
                ChunkReaderV2::open_file_with_advise(
                    Path::new(&path_owned),
                    kr.as_ref(),
                    require_encryption,
                    sequential,
                )
            })
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (data, dek_map=None, require_encryption=false))]
    pub fn from_bytes(
        py: Python<'_>,
        data: Vec<u8>,
        dek_map: Option<&Bound<'_, PyDict>>,
        require_encryption: bool,
    ) -> PyResult<Self> {
        let kr = parse_key_ring(dek_map)?;
        let inner = py
            .detach(move || {
                ChunkReaderV2::open_bytes_with_options(data, kr.as_ref(), require_encryption)
            })
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    pub fn num_rows(&self) -> u32 {
        self.inner.header.num_rows
    }

    pub fn chunk_uuid_hex(&self) -> String {
        uuid_to_hex(&self.inner.header.chunk_uuid)
    }

    pub fn footer_auth_or_blake3_hex(&self) -> String {
        hex_hash32(&self.inner.footer_auth_or_blake3)
    }

    pub fn verify_manifest_identity(
        &self,
        expected_chunk_uuid_hex: &str,
        expected_footer_auth_or_blake3_hex: &str,
    ) -> PyResult<()> {
        let cu = hex_to_uuid(expected_chunk_uuid_hex).map_err(to_py_err)?;
        let fa = parse_hex_hash32(expected_footer_auth_or_blake3_hex).map_err(to_py_err)?;
        self.inner
            .verify_manifest_identity(&cu, &fa)
            .map_err(to_py_err)
    }

    pub fn group_layouts_json(&self) -> PyResult<String> {
        let mut out: GroupLayoutsMap = HashMap::new();
        for c in &self.inner.columns {
            if c.encoding_id == ENC_PACKED_GROUP_MEMBER {
                let phys = if c.logical_type_id == TYPE_FIXED_TENSOR {
                    c.elem_dtype_id
                } else {
                    c.logical_type_id
                };
                let bw = if c.logical_type_id == TYPE_FIXED_TENSOR {
                    let sh = self.inner.column_shape_slice(c);
                    let prod: usize = sh.iter().map(|&d| d as usize).product();
                    crate::ldv2::format::tensor_row_byte_width(c.elem_dtype_id, prod).unwrap_or(0)
                        as u32
                } else {
                    crate::ldv2::format::primitive_byte_width(c.logical_type_id).unwrap_or(0) as u32
                };
                out.entry(c.group_id)
                    .or_default()
                    .push((c.column_id, c.group_field_off, phys, bw));
            }
        }
        for members in out.values_mut() {
            members.sort_by_key(|m| m.1);
        }
        serde_json::to_string(&out).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    pub fn schema_fingerprint(&self) -> u64 {
        self.inner.footer_header.schema_fingerprint
    }

    pub fn column_names(&self) -> Vec<String> {
        self.inner.column_names.clone()
    }

    pub fn column_id_to_name(&self) -> HashMap<u32, String> {
        self.inner
            .columns
            .iter()
            .zip(self.inner.column_names.iter())
            .map(|(c, name)| (c.column_id, name.clone()))
            .collect()
    }

    pub fn is_sparse_patch(&self) -> bool {
        self.inner.sparse_row_map.is_some()
    }

    pub fn sidecar_provenance_json(&self) -> Option<String> {
        let p = self.inner.sidecar_provenance.as_ref()?;
        #[derive(Serialize)]
        struct SidecarProvOut {
            base_chunk_uuid_hex: String,
            base_snapshot_hash_hex: String,
            base_schema_fp: u64,
            base_num_rows: u32,
        }
        serde_json::to_string(&SidecarProvOut {
            base_chunk_uuid_hex: uuid_to_hex(&p.base_chunk_uuid),
            base_snapshot_hash_hex: uuid_to_hex(&p.base_snapshot_hash),
            base_schema_fp: p.base_schema_fp,
            base_num_rows: p.base_num_rows,
        })
        .ok()
    }

    pub fn sparse_row_indices(&self, py: Python<'_>) -> Option<Vec<u32>> {
        self.inner
            .sparse_row_map
            .as_ref()
            .map(|bm| py.detach(|| bm.iter().collect()))
    }

    pub fn schema_json(&self) -> PyResult<String> {
        #[derive(Serialize)]
        struct ColSchemaEntry<'a> {
            column_id: u32,
            name: &'a str,
            logical_type_id: u16,
            elem_dtype_id: u16,
            shape: &'a [u32],
            nullable: bool,
            encoding_id: u16,
            codec_id: u8,
            list_depth: u8,
            null_count: u32,
            total_elements: u64,
            uncompressed_bytes: u64,
            stripe_shift: u8,
            group_id: u32,
            group_field_off: u32,
        }
        let entries: Vec<ColSchemaEntry<'_>> = self
            .inner
            .columns
            .iter()
            .zip(self.inner.column_names.iter())
            .map(|(c, name)| {
                let shape = self.inner.column_shape_slice(c);
                ColSchemaEntry {
                    column_id: c.column_id,
                    name: name.as_str(),
                    logical_type_id: c.logical_type_id,
                    elem_dtype_id: c.elem_dtype_id,
                    shape,
                    nullable: c.is_nullable(),
                    encoding_id: c.encoding_id,
                    codec_id: c.codec_id,
                    list_depth: c.list_depth,
                    null_count: c.null_count,
                    total_elements: c.total_elements,
                    uncompressed_bytes: c.uncompressed_bytes,
                    stripe_shift: c.stripe_shift,
                    group_id: c.group_id,
                    group_field_off: c.group_field_off,
                }
            })
            .collect();
        serde_json::to_string(&entries).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    pub fn pytree_spec_json(&self) -> Option<String> {
        self.inner.pytree_spec.clone()
    }

    pub fn verify(&self, py: Python<'_>, deep: bool) -> PyResult<()> {
        py.detach(|| self.inner.verify(deep)).map_err(to_py_err)
    }

    pub fn read_column<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Py<PyAny>> {
        let col = py
            .detach(|| self.inner.read_column(name))
            .map_err(to_py_err)?;
        decoded_column_to_py(py, col)
    }

    #[pyo3(signature = (names, fast_py=false))]
    pub fn read_columns<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
        fast_py: bool,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let cols = py
            .detach(|| {
                let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
                self.inner.read_columns(&refs)
            })
            .map_err(to_py_err)?;
        cols.into_iter()
            .map(|c| decoded_column_to_py_ex(py, c, fast_py))
            .collect()
    }

    /// Zero-copy DLPack export for fixed-width columns.
    /// When `readonly` is `None` or `Some(true)`, unframed uncompressed unencrypted standalone
    /// columns are exported directly from `Backing::Mmap` / `Backing::SharedBytes` with zero
    /// heap copy (`DlpackSource::ReadOnlySlice`, DLPack v1.0 `DLPACK_FLAG_BITMASK_READ_ONLY`).
    /// Compressed, encrypted, packed-group, unaligned, or `readonly=Some(false)` columns fall
    /// back transparently to an aligned `Owned` DLPack buffer.
    #[pyo3(signature = (names, readonly=None, expected_ltypes=None))]
    pub fn read_columns_dlpack<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
        readonly: Option<bool>,
        expected_ltypes: Option<Vec<u16>>,
    ) -> PyResult<Vec<Py<PyLdv2DlpackView>>> {
        if let Some(ref exp) = expected_ltypes {
            if exp.len() != names.len() {
                return Err(PyValueError::new_err(format!(
                    "expected_ltypes length {} != names length {}",
                    exp.len(),
                    names.len()
                )));
            }
        }
        let allow_ro_slice = readonly != Some(false);
        let fallback_readonly = readonly.unwrap_or(false);

        enum PreparedDlpack {
            ZeroCopy {
                source: DlpackSource,
                dtype_id: u16,
                shape: Vec<i64>,
            },
            Owned {
                source: DlpackSource,
                dtype_id: u16,
                shape: Vec<i64>,
            },
        }

        let prepared: Vec<PreparedDlpack> = py
            .detach(|| -> Ldv2Result<Vec<PreparedDlpack>> {
                let mut slots: Vec<Option<PreparedDlpack>> = (0..names.len()).map(|_| None).collect();
                let mut fallback_indices: Vec<usize> = Vec::new();
                for (i, name) in names.iter().enumerate() {
                    if allow_ro_slice {
                        if let Some(zc) = self.inner.read_column_dlpack_slice(name)? {
                            if let Some(ref exp) = expected_ltypes {
                                if zc.logical_type_id != exp[i] {
                                    return Err(Ldv2Error::InvalidArgument(format!(
                                        "column '{name}' logical_type_id {} != expected {}",
                                        zc.logical_type_id, exp[i]
                                    )));
                                }
                            }
                            slots[i] = Some(PreparedDlpack::ZeroCopy {
                                source: DlpackSource::ReadOnlySlice {
                                    backing: zc.backing,
                                    offset: zc.offset,
                                    len: zc.len,
                                },
                                dtype_id: zc.dlpack_dtype_id,
                                shape: zc.shape,
                            });
                            continue;
                        }
                    }
                    fallback_indices.push(i);
                }

                if !fallback_indices.is_empty() {
                    let fb_names: Vec<&str> =
                        fallback_indices.iter().map(|&i| names[i].as_str()).collect();
                    let cols = self.inner.read_columns(&fb_names)?;
                    for (&i, col) in fallback_indices.iter().zip(cols) {
                        let name = &names[i];
                        if let Some(ref exp) = expected_ltypes {
                            if col.logical_type_id != exp[i] {
                                return Err(Ldv2Error::InvalidArgument(format!(
                                    "column '{name}' logical_type_id {} != expected {}",
                                    col.logical_type_id, exp[i]
                                )));
                            }
                        }
                        if col.validity.is_some() {
                            return Err(Ldv2Error::InvalidArgument(format!(
                                "column '{name}' has null validity bitmap and cannot be exported via DLPack"
                            )));
                        }
                        let dlpack_dtype_id = if col.logical_type_id == TYPE_FIXED_TENSOR {
                            col.elem_dtype_id
                        } else {
                            col.logical_type_id
                        };
                        if ldv2_dtype_to_dlpack(dlpack_dtype_id).is_none() {
                            return Err(Ldv2Error::InvalidArgument(format!(
                                "column '{name}' dtype {} is unsupported by DLPack",
                                dlpack_dtype_id
                            )));
                        }
                        let elem_align = ldv2_dlpack_elem_align(dlpack_dtype_id).unwrap_or(1);
                        match col.values {
                            DecodedValues::Fixed { shape, data, .. } => {
                                let mut full_shape = Vec::with_capacity(1 + shape.len());
                                full_shape.push(i64::try_from(col.num_rows).map_err(|_| {
                                    Ldv2Error::InvalidFormat("num_rows exceeds i64::MAX".into())
                                })?);
                                if col.logical_type_id == TYPE_FIXED_TENSOR {
                                    for d in shape {
                                        full_shape.push(i64::from(d));
                                    }
                                }
                                let aligned = AlignedBuffer::from_vec_aligned(data, elem_align)
                                    .map_err(|e| Ldv2Error::InvalidFormat(format!("DLPack align failed: {e}")))?;
                                let buf = Arc::new(aligned);
                                slots[i] = Some(PreparedDlpack::Owned {
                                    source: DlpackSource::Owned(buf),
                                    dtype_id: dlpack_dtype_id,
                                    shape: full_shape,
                                });
                            }
                            _ => {
                                return Err(Ldv2Error::InvalidArgument(format!(
                                    "column '{name}' is not a fixed-width column and cannot be exported via DLPack"
                                )));
                            }
                        }
                    }
                }
                Ok(slots.into_iter().map(|s| s.expect("slot populated")).collect())
            })
            .map_err(to_py_err)?;

        let mut views = Vec::with_capacity(prepared.len());
        for item in prepared {
            let (source, dtype_id, shape, ro) = match item {
                PreparedDlpack::ZeroCopy {
                    source,
                    dtype_id,
                    shape,
                } => (source, dtype_id, shape, true),
                PreparedDlpack::Owned {
                    source,
                    dtype_id,
                    shape,
                } => (source, dtype_id, shape, fallback_readonly),
            };
            let view = PyLdv2DlpackView::new(source, dtype_id, &shape, 0, ro)?;
            views.push(Py::new(py, view)?);
        }
        Ok(views)
    }

    /// Zero-copy Arrow buffer export: returns `VarLen` columns as `(offsets_buf, data_buf)`
    /// (`PyLdv2OwnedBuffer` PEP 3118 views, zero per-row Python `str`/`bytes` allocations) and
    /// `Fixed` columns as zero-copy `data` buffers for O(1) `pyarrow.Array.from_buffers(...)`.
    pub fn read_columns_arrow_buffers<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let cols = py
            .detach(|| {
                let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
                self.inner.read_columns(&refs)
            })
            .map_err(to_py_err)?;
        cols.into_iter()
            .map(|c| decoded_column_to_arrow_bufs(py, c))
            .collect()
    }

    #[pyo3(signature = (name, row_indices, fast_py=false))]
    pub fn take_column_rows<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        row_indices: &Bound<'_, PyAny>,
        fast_py: bool,
    ) -> PyResult<Py<PyAny>> {
        let indices = extract_row_indices_u32(row_indices)?;
        let col = py
            .detach(|| self.inner.take_column_rows(name, &indices))
            .map_err(to_py_err)?;
        decoded_column_to_py_ex(py, col, fast_py)
    }

    #[pyo3(signature = (names, row_indices, fast_py=false))]
    pub fn take_columns_rows<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
        row_indices: &Bound<'_, PyAny>,
        fast_py: bool,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let indices = extract_row_indices_u32(row_indices)?;
        let cols = py
            .detach(|| {
                let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
                self.inner.take_columns_rows(&refs, &indices)
            })
            .map_err(to_py_err)?;
        cols.into_iter()
            .map(|c| decoded_column_to_py_ex(py, c, fast_py))
            .collect()
    }

    /// GIL-free fast batch read of an unencrypted, unframed `CODEC_NONE` fixed-width column
    /// (e.g., `text_4096` `FIXED_TENSOR[4096]`). Returns `None` if fallback is required.
    pub fn take_fixed_bytes_batch<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        row_indices: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyByteArray>>> {
        let Some(layout) = self.inner.fast_fixed_layout(name).map_err(to_py_err)? else {
            return Ok(None);
        };
        let indices = extract_row_indices_usize(row_indices)?;
        let total = indices
            .len()
            .checked_mul(layout.elem_width)
            .ok_or_else(|| PyValueError::new_err("batch byte size overflow"))?;
        let inner = Arc::clone(&self.inner);
        let out = py
            .detach(move || -> Ldv2Result<Vec<u8>> {
                let mut buf = vec![0u8; total];
                inner.take_fixed_bytes_into_layout(&layout, &indices, &mut buf)?;
                Ok(buf)
            })
            .map_err(to_py_err)?;
        Ok(Some(PyByteArray::new(py, &out)))
    }

    /// GIL-free zero-allocation batch copy of a fixed-width column directly into a caller-owned
    /// writable buffer (`torch.Tensor` / `PinnedBatchRing` slot). Returns `False` if fallback needed.
    #[pyo3(signature = (name, row_indices, dst_buf, dst_row_offset=0, expected_row_bytes=None))]
    pub fn take_fixed_bytes_into(
        &self,
        py: Python<'_>,
        name: &str,
        row_indices: &Bound<'_, PyAny>,
        dst_buf: &Bound<'_, PyAny>,
        dst_row_offset: usize,
        expected_row_bytes: Option<usize>,
    ) -> PyResult<bool> {
        let Some(layout) = self.inner.fast_fixed_layout(name).map_err(to_py_err)? else {
            return Ok(false);
        };
        if let Some(exp) = expected_row_bytes {
            if layout.elem_width != exp {
                return Ok(false);
            }
        }
        let indices = extract_row_indices_usize(row_indices)?;
        if indices.is_empty() {
            return Ok(true);
        }
        let wbuf = WritablePyBuf::acquire(dst_buf)?;
        let dst_slice = wbuf.as_send_slice();
        let start_byte = dst_row_offset
            .checked_mul(layout.elem_width)
            .ok_or_else(|| PyValueError::new_err("dst_row_offset overflow"))?;
        let needed = indices
            .len()
            .checked_mul(layout.elem_width)
            .ok_or_else(|| PyValueError::new_err("batch byte size overflow"))?;
        if start_byte
            .checked_add(needed)
            .is_none_or(|end| end > dst_slice.len)
        {
            drop(wbuf);
            return Err(PyValueError::new_err(format!(
                "destination buffer too small: need {} bytes at offset {}, got {}",
                needed, start_byte, dst_slice.len
            )));
        }
        // Guard against aliasing the chunk reader's backing buffer with the destination buffer.
        let dst_ptr = unsafe { dst_slice.as_mut_ptr().add(start_byte) };
        if self.inner.backing_overlaps(dst_ptr, needed) {
            drop(wbuf);
            return Err(PyValueError::new_err(
                "destination buffer aliases ChunkReaderV2 backing memory",
            ));
        }
        let inner = Arc::clone(&self.inner);
        let res = py.detach(move || -> Ldv2Result<bool> {
            let dst = dst_slice;
            // SAFETY: `wbuf` keeps the pinned Py_buffer alive until after `py.detach` returns,
            // `needed > 0` (since `indices` is non-empty and `elem_width > 0`), and bounds
            // were validated above.
            let target =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().add(start_byte), needed) };
            inner.take_fixed_bytes_into_layout(&layout, &indices, target)?;
            Ok(true)
        });
        drop(wbuf);
        res.map_err(to_py_err)
    }

    /// Copy multiple fixed-width columns directly into caller-owned writable byte buffers
    /// (e.g. a dict/tuple `PinnedBatchRing` slot) in a single GIL-free FFI call.
    ///
    /// Returns `False` (without mutating any destination buffer) if any column does not have a
    /// direct unframed unencrypted fixed-width layout or if any destination buffer is too small.
    #[pyo3(signature = (col_names, row_indices, dst_bufs, dst_row_offset=0, expected_row_bytes=None))]
    pub fn take_fixed_columns_into(
        &self,
        py: Python<'_>,
        col_names: Vec<String>,
        row_indices: &Bound<'_, PyAny>,
        dst_bufs: Vec<Bound<'_, PyAny>>,
        dst_row_offset: usize,
        expected_row_bytes: Option<Vec<usize>>,
    ) -> PyResult<bool> {
        let ncols = col_names.len();
        if ncols == 0 || dst_bufs.len() != ncols {
            return Ok(false);
        }
        if let Some(ref exp) = expected_row_bytes {
            if exp.len() != ncols {
                return Ok(false);
            }
        }
        let mut layouts = Vec::with_capacity(ncols);
        for (i, cname) in col_names.iter().enumerate() {
            let Some(layout) = self.inner.fast_fixed_layout(cname).map_err(to_py_err)? else {
                return Ok(false);
            };
            if let Some(ref exp) = expected_row_bytes {
                if layout.elem_width != exp[i] {
                    return Ok(false);
                }
            }
            layouts.push(layout);
        }
        let indices = extract_row_indices_usize(row_indices)?;
        if indices.is_empty() {
            return Ok(true);
        }
        let num_rows = self.inner.header.num_rows as usize;
        for &r in &indices {
            if r >= num_rows {
                return Err(PyIndexError::new_err(format!("row {r} >= {num_rows}")));
            }
        }
        // Acquire all writable buffers and validate capacities + non-aliasing before any write (two-phase).
        let mut wbufs = Vec::with_capacity(ncols);
        let mut targets: Vec<(crate::pybuf::SendMutSlice, usize, usize)> =
            Vec::with_capacity(ncols);
        for (i, dst) in dst_bufs.iter().enumerate() {
            let wbuf = WritablePyBuf::acquire(dst)?;
            let dst_slice = wbuf.as_send_slice();
            let row_w = layouts[i].elem_width;
            let start = dst_row_offset
                .checked_mul(row_w)
                .ok_or_else(|| PyValueError::new_err("dst_row_offset overflow"))?;
            let needed = indices
                .len()
                .checked_mul(row_w)
                .ok_or_else(|| PyValueError::new_err("batch byte length overflow"))?;
            let end = start
                .checked_add(needed)
                .ok_or_else(|| PyValueError::new_err("dst buffer end overflow"))?;
            if end > dst_slice.len {
                drop(wbuf);
                drop(wbufs);
                return Ok(false);
            }
            // SAFETY: `start + needed <= dst_slice.len` checked above.
            #[allow(unsafe_code)]
            let dst_ptr = unsafe { dst_slice.as_mut_ptr().add(start) };
            if self.inner.backing_overlaps(dst_ptr, needed) {
                drop(wbuf);
                drop(wbufs);
                return Err(PyValueError::new_err(
                    "destination buffer aliases ChunkReaderV2 backing memory",
                ));
            }
            targets.push((dst_slice, start, needed));
            wbufs.push(wbuf);
        }
        // Reject pairwise overlapping destination buffers so disjoint columns never corrupt each
        // other (and no aliased `&mut [u8]` slices can ever be formed).
        for i in 0..targets.len() {
            let (ds_i, st_i, len_i) = targets[i];
            if len_i == 0 {
                continue;
            }
            // SAFETY: `st_i + len_i <= ds_i.len` verified above.
            #[allow(unsafe_code)]
            let a_start = unsafe { ds_i.as_mut_ptr().add(st_i) } as usize;
            let a_end = a_start.saturating_add(len_i);
            for &(ds_j, st_j, len_j) in &targets[i + 1..] {
                if len_j == 0 {
                    continue;
                }
                // SAFETY: `st_j + len_j <= ds_j.len` verified above.
                #[allow(unsafe_code)]
                let b_start = unsafe { ds_j.as_mut_ptr().add(st_j) } as usize;
                let b_end = b_start.saturating_add(len_j);
                if a_start < b_end && b_start < a_end {
                    drop(wbufs);
                    return Err(PyValueError::new_err(
                        "destination buffers overlap in take_fixed_columns_into",
                    ));
                }
            }
        }
        let inner = Arc::clone(&self.inner);
        let res: Result<bool, Ldv2Error> = py.detach(move || {
            for (layout, (dst_slice, start, needed)) in layouts.iter().zip(targets) {
                // SAFETY: each `wbuf` stays pinned until after `py.detach`, and `[start..start+needed]` is in bounds.
                #[allow(unsafe_code)]
                let target = unsafe {
                    std::slice::from_raw_parts_mut(dst_slice.as_mut_ptr().add(start), needed)
                };
                inner.take_fixed_bytes_into_layout(layout, &indices, target)?;
            }
            Ok(true)
        });
        drop(wbufs);
        res.map_err(to_py_err)
    }

    /// O(1) / offsets-only total element count across all rows of a non-nullable column.
    /// Returns `None` if payload inspection is required (e.g. framed or nullable variable-length).
    pub fn column_total_elements(&self, name: &str) -> PyResult<Option<u64>> {
        self.inner.column_total_elements(name).map_err(to_py_err)
    }

    /// Offsets-only total element count across `row_indices` of a non-nullable column.
    /// Returns `None` if payload inspection is required.
    pub fn column_rows_elements(
        &self,
        name: &str,
        row_indices: &Bound<'_, PyAny>,
    ) -> PyResult<Option<u64>> {
        let indices = extract_row_indices_usize(row_indices)?;
        self.inner
            .column_rows_elements(name, &indices)
            .map_err(to_py_err)
    }

    /// Zero-copy `Ldv2BufferSlice` batch for an unencrypted `CODEC_NONE` `BINARY` column.
    pub fn take_bytes_slices(
        &self,
        name: &str,
        row_indices: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Vec<PyLdv2BufferSlice>>> {
        let Some(layout) = self.inner.fast_varlen_layout(name).map_err(to_py_err)? else {
            return Ok(None);
        };
        let indices = extract_row_indices_usize(row_indices)?;
        let backing = self.inner.backing_clone();
        let mut out = Vec::with_capacity(indices.len());
        for r in indices {
            let (off, len) = self.inner.fast_varlen_span(&layout, r).map_err(to_py_err)?;
            out.push(PyLdv2BufferSlice {
                backing: backing.clone(),
                offset: off,
                len,
            });
        }
        Ok(Some(out))
    }

    /// Single-call zero-copy `(list[Ldv2BufferSlice], list[int])` batch for ImageNet/Vision
    /// (`image`/`jpeg`: BINARY, `label`: INT32 or INT64). Returns `None` if fallback is required.
    pub fn take_bytes_slices_and_i32(
        &self,
        bytes_col: &str,
        i32_col: &str,
        row_indices: &Bound<'_, PyAny>,
    ) -> PyResult<Option<(Vec<PyLdv2BufferSlice>, Vec<i64>)>> {
        let Some(bl) = self
            .inner
            .fast_varlen_layout(bytes_col)
            .map_err(to_py_err)?
        else {
            return Ok(None);
        };
        if bl.is_utf8 {
            return Ok(None);
        }
        let Some(il) = self.inner.fast_fixed_layout(i32_col).map_err(to_py_err)? else {
            return Ok(None);
        };
        let is_i64 = match (il.logical_type_id, il.elem_width) {
            (TYPE_I32, 4) => false,
            (TYPE_I64, 8) => true,
            _ => return Ok(None),
        };
        let indices = extract_row_indices_usize(row_indices)?;
        let raw = self.inner.raw_bytes();
        let backing = self.inner.backing_clone();
        let num_rows = self.inner.header.num_rows as usize;
        let mut slices = Vec::with_capacity(indices.len());
        let mut labels = Vec::with_capacity(indices.len());
        for r in indices {
            if r >= num_rows {
                return Err(PyIndexError::new_err(format!("row {r} >= {num_rows}")));
            }
            let (off, len) = self.inner.fast_varlen_span(&bl, r).map_err(to_py_err)?;
            self.inner
                .verify_fast_fixed_row(&il, r)
                .map_err(to_py_err)?;
            slices.push(PyLdv2BufferSlice {
                backing: backing.clone(),
                offset: off,
                len,
            });
            let lo = il.base_off + r * il.row_stride;
            let lbl = if is_i64 {
                i64::from_le_bytes(raw[lo..lo + 8].try_into().unwrap())
            } else {
                i32::from_le_bytes(raw[lo..lo + 4].try_into().unwrap()) as i64
            };
            labels.push(lbl);
        }
        Ok(Some((slices, labels)))
    }

    /// Single-call `(list[memoryview | bytes], list[int])` batch for ImageNet/Vision
    /// (`image`/`jpeg`: BINARY, `label`: INT32 or INT64).
    ///
    /// When `copy_bytes=false` and a validated worker-local `chunk_mv` (`raw_mmap_memoryview()`)
    /// is provided, slices `chunk_mv` directly via `PySequence_GetSlice` to avoid per-row
    /// `PyLdv2BufferSlice` allocations and cross-socket `Arc<Mmap>` atomic refcount contention.
    /// When `copy_bytes=true` (e.g. `BytesSerializer`), returns owned `bytes` directly without
    /// touching `Arc<Mmap>` refcounts.
    #[pyo3(signature = (bytes_col, i32_col, row_indices, copy_bytes=false, chunk_mv=None))]
    pub fn take_bytes_views_and_i64<'py>(
        &self,
        py: Python<'py>,
        bytes_col: &str,
        i32_col: &str,
        row_indices: &Bound<'_, PyAny>,
        copy_bytes: bool,
        chunk_mv: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<(Bound<'py, PyList>, Bound<'py, PyList>)>> {
        let Some(bl) = self
            .inner
            .fast_varlen_layout(bytes_col)
            .map_err(to_py_err)?
        else {
            return Ok(None);
        };
        if bl.is_utf8 {
            return Ok(None);
        }
        let Some(il) = self.inner.fast_fixed_layout(i32_col).map_err(to_py_err)? else {
            return Ok(None);
        };
        let is_i64 = match (il.logical_type_id, il.elem_width) {
            (TYPE_I32, 4) => false,
            (TYPE_I64, 8) => true,
            _ => return Ok(None),
        };
        let indices = extract_row_indices_usize(row_indices)?;
        let raw = self.inner.raw_bytes();
        let num_rows = self.inner.header.num_rows as usize;
        let mv_ptr = if !copy_bytes {
            chunk_mv.and_then(|cmv| validate_chunk_mv_ptr(cmv, raw))
        } else {
            None
        };
        let fallback_backing = if !copy_bytes && mv_ptr.is_none() {
            Some(self.inner.backing_clone())
        } else {
            None
        };
        let n_out = indices.len();
        #[allow(unsafe_code)]
        let views_list: Bound<'py, PyList> = unsafe {
            let ptr = pyo3::ffi::PyList_New(n_out as pyo3::ffi::Py_ssize_t);
            Bound::from_owned_ptr_or_err(py, ptr)?.cast_into_unchecked()
        };
        #[allow(unsafe_code)]
        let labels_list: Bound<'py, PyList> = unsafe {
            let ptr = pyo3::ffi::PyList_New(n_out as pyo3::ffi::Py_ssize_t);
            Bound::from_owned_ptr_or_err(py, ptr)?.cast_into_unchecked()
        };
        for (out_idx, r) in indices.into_iter().enumerate() {
            if r >= num_rows {
                return Err(PyIndexError::new_err(format!("row {r} >= {num_rows}")));
            }
            let (off, len) = self.inner.fast_varlen_span(&bl, r).map_err(to_py_err)?;
            self.inner
                .verify_fast_fixed_row(&il, r)
                .map_err(to_py_err)?;
            let lo_lbl = il.base_off + r * il.row_stride;
            let lbl = if is_i64 {
                i64::from_le_bytes(raw[lo_lbl..lo_lbl + 8].try_into().unwrap())
            } else {
                i32::from_le_bytes(raw[lo_lbl..lo_lbl + 4].try_into().unwrap()) as i64
            };
            let py_item: Bound<'_, PyAny> = if copy_bytes {
                PyBytes::new(py, &raw[off..off + len]).into_any()
            } else if let Some(cmv_ptr) = mv_ptr {
                let lo = pyo3::ffi::Py_ssize_t::try_from(off)
                    .map_err(|_| PyValueError::new_err("slice offset overflow"))?;
                let hi = pyo3::ffi::Py_ssize_t::try_from(off + len)
                    .map_err(|_| PyValueError::new_err("slice end overflow"))?;
                #[allow(unsafe_code)]
                unsafe {
                    let ptr = pyo3::ffi::PySequence_GetSlice(cmv_ptr, lo, hi);
                    Bound::from_owned_ptr_or_err(py, ptr)?
                }
            } else {
                let backing = fallback_backing.as_ref().unwrap();
                let s = Bound::new(
                    py,
                    PyLdv2BufferSlice {
                        backing: backing.clone(),
                        offset: off,
                        len,
                    },
                )?;
                #[allow(unsafe_code)]
                unsafe {
                    let ptr = pyo3::ffi::PyMemoryView_FromObject(s.as_ptr());
                    Bound::from_owned_ptr_or_err(py, ptr)?
                }
            };
            #[allow(unsafe_code)]
            let py_lbl = unsafe {
                let ptr = pyo3::ffi::PyLong_FromLongLong(lbl);
                Bound::from_owned_ptr_or_err(py, ptr)?
            };
            #[allow(unsafe_code)]
            unsafe {
                pyo3::ffi::PyList_SET_ITEM(
                    views_list.as_ptr(),
                    out_idx as pyo3::ffi::Py_ssize_t,
                    py_item.into_ptr(),
                );
                pyo3::ffi::PyList_SET_ITEM(
                    labels_list.as_ptr(),
                    out_idx as pyo3::ffi::Py_ssize_t,
                    py_lbl.into_ptr(),
                );
            }
        }
        Ok(Some((views_list, labels_list)))
    }

    /// Single-call owned `list[bytes]` + direct contiguous `int64`/`int32` label write into a
    /// caller-owned buffer for raw-bytes `image_label` direct batch mode (`BytesSerializer`).
    /// Eliminates per-row `PyLdv2BufferSlice` allocations, `Arc<Mmap>` atomic contention,
    /// per-row Python tuples, and `default_collate` overhead while preserving stripe CRC32C checks.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (bytes_col, i32_col, row_indices, dst_lbl_buf, dst_row_offset=0, label_itemsize=8))]
    pub fn take_bytes_and_i64_into<'py>(
        &self,
        py: Python<'py>,
        bytes_col: &str,
        i32_col: &str,
        row_indices: &Bound<'_, PyAny>,
        dst_lbl_buf: &Bound<'_, PyAny>,
        dst_row_offset: usize,
        label_itemsize: usize,
    ) -> PyResult<Option<Bound<'py, PyList>>> {
        if label_itemsize != 4 && label_itemsize != 8 {
            return Ok(None);
        }
        let Some(bl) = self
            .inner
            .fast_varlen_layout(bytes_col)
            .map_err(to_py_err)?
        else {
            return Ok(None);
        };
        if bl.is_utf8 {
            return Ok(None);
        }
        let Some(il) = self.inner.fast_fixed_layout(i32_col).map_err(to_py_err)? else {
            return Ok(None);
        };
        let is_i64 = match (il.logical_type_id, il.elem_width) {
            (TYPE_I32, 4) => false,
            (TYPE_I64, 8) => true,
            _ => return Ok(None),
        };
        let indices = extract_row_indices_usize(row_indices)?;
        if indices.is_empty() {
            #[allow(unsafe_code)]
            let empty_list: Bound<'py, PyList> = unsafe {
                let ptr = pyo3::ffi::PyList_New(0);
                Bound::from_owned_ptr_or_err(py, ptr)?.cast_into_unchecked()
            };
            return Ok(Some(empty_list));
        }
        let wbuf = WritablePyBuf::acquire(dst_lbl_buf)?;
        let dst_slice = wbuf.as_send_slice();
        let start = dst_row_offset
            .checked_mul(label_itemsize)
            .ok_or_else(|| PyValueError::new_err("dst_row_offset overflow"))?;
        let needed = indices
            .len()
            .checked_mul(label_itemsize)
            .ok_or_else(|| PyValueError::new_err("label buffer byte length overflow"))?;
        let end = start
            .checked_add(needed)
            .ok_or_else(|| PyValueError::new_err("label buffer end overflow"))?;
        if end > dst_slice.len {
            drop(wbuf);
            return Ok(None);
        }
        #[allow(unsafe_code)]
        let dst_ptr = unsafe { dst_slice.as_mut_ptr().add(start) };
        if self.inner.backing_overlaps(dst_ptr, needed) {
            drop(wbuf);
            return Err(PyValueError::new_err(
                "destination label buffer aliases ChunkReaderV2 backing memory",
            ));
        }
        let raw = self.inner.raw_bytes();
        let num_rows = self.inner.header.num_rows as usize;
        // Phase 1: validate every row index, span, and stripe CRC32C before mutating `dst_lbl_buf`.
        let mut staged: Vec<(usize, usize, i64)> = Vec::with_capacity(indices.len());
        for &r in &indices {
            if r >= num_rows {
                drop(wbuf);
                return Err(PyIndexError::new_err(format!("row {r} >= {num_rows}")));
            }
            let (off, len) = self.inner.fast_varlen_span(&bl, r).map_err(to_py_err)?;
            self.inner
                .verify_fast_fixed_row(&il, r)
                .map_err(to_py_err)?;
            let lo = il.base_off + r * il.row_stride;
            let lbl = if is_i64 {
                let v = i64::from_le_bytes(raw[lo..lo + 8].try_into().unwrap());
                if label_itemsize == 4 && i32::try_from(v).is_err() {
                    drop(wbuf);
                    return Ok(None);
                }
                v
            } else {
                i32::from_le_bytes(raw[lo..lo + 4].try_into().unwrap()) as i64
            };
            staged.push((off, len, lbl));
        }
        // Phase 2: build owned `list[bytes]` and commit validated labels into `dst_bytes`.
        #[allow(unsafe_code)]
        let out_list: Bound<'py, PyList> = unsafe {
            let ptr = pyo3::ffi::PyList_New(staged.len() as pyo3::ffi::Py_ssize_t);
            Bound::from_owned_ptr_or_err(py, ptr)?.cast_into_unchecked()
        };
        // SAFETY: `wbuf` is pinned writable for the duration of this loop, `needed > 0` implies
        // `dst_ptr` is non-null, and `[start..end]` is in bounds.
        #[allow(unsafe_code)]
        let dst_bytes = unsafe { std::slice::from_raw_parts_mut(dst_ptr, needed) };
        for (i, (off, len, lbl)) in staged.into_iter().enumerate() {
            let py_b = PyBytes::new(py, &raw[off..off + len]);
            #[allow(unsafe_code)]
            unsafe {
                pyo3::ffi::PyList_SET_ITEM(
                    out_list.as_ptr(),
                    i as pyo3::ffi::Py_ssize_t,
                    py_b.into_ptr(),
                );
            }
            let doff = i * label_itemsize;
            if label_itemsize == 8 {
                dst_bytes[doff..doff + 8].copy_from_slice(&lbl.to_ne_bytes());
            } else {
                dst_bytes[doff..doff + 4].copy_from_slice(&(lbl as i32).to_ne_bytes());
            }
        }
        drop(wbuf);
        Ok(Some(out_list))
    }

    /// Single-call zero-copy JPEG slices + direct write of `INT32`/`INT64` labels into a caller-owned
    /// contiguous `int64` (`label_itemsize=8`) or `int32` (`label_itemsize=4`) buffer
    /// (e.g. a `PinnedBatchRing` label slot), avoiding Python `list[int]` + `torch.as_tensor`.
    #[pyo3(signature = (bytes_col, i32_col, row_indices, dst_lbl_buf, dst_row_offset=0, label_itemsize=8))]
    pub fn take_bytes_slices_and_i32_into(
        &self,
        bytes_col: &str,
        i32_col: &str,
        row_indices: &Bound<'_, PyAny>,
        dst_lbl_buf: &Bound<'_, PyAny>,
        dst_row_offset: usize,
        label_itemsize: usize,
    ) -> PyResult<Option<Vec<PyLdv2BufferSlice>>> {
        if label_itemsize != 4 && label_itemsize != 8 {
            return Ok(None);
        }
        let Some(bl) = self
            .inner
            .fast_varlen_layout(bytes_col)
            .map_err(to_py_err)?
        else {
            return Ok(None);
        };
        if bl.is_utf8 {
            return Ok(None);
        }
        let Some(il) = self.inner.fast_fixed_layout(i32_col).map_err(to_py_err)? else {
            return Ok(None);
        };
        let is_i64 = match (il.logical_type_id, il.elem_width) {
            (TYPE_I32, 4) => false,
            (TYPE_I64, 8) => true,
            _ => return Ok(None),
        };
        let indices = extract_row_indices_usize(row_indices)?;
        if indices.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let wbuf = WritablePyBuf::acquire(dst_lbl_buf)?;
        let dst_slice = wbuf.as_send_slice();
        let start = dst_row_offset
            .checked_mul(label_itemsize)
            .ok_or_else(|| PyValueError::new_err("dst_row_offset overflow"))?;
        let needed = indices
            .len()
            .checked_mul(label_itemsize)
            .ok_or_else(|| PyValueError::new_err("label buffer byte length overflow"))?;
        let end = start
            .checked_add(needed)
            .ok_or_else(|| PyValueError::new_err("label buffer end overflow"))?;
        if end > dst_slice.len {
            drop(wbuf);
            return Ok(None);
        }
        // SAFETY: `indices` is non-empty and `needed > 0`, so `dst_slice.len > 0` guarantees
        // `as_mut_ptr()` is non-null, and `start + needed <= dst_slice.len` is checked above.
        #[allow(unsafe_code)]
        let dst_ptr = unsafe { dst_slice.as_mut_ptr().add(start) };
        if self.inner.backing_overlaps(dst_ptr, needed) {
            drop(wbuf);
            return Err(PyValueError::new_err(
                "destination label buffer aliases ChunkReaderV2 backing memory",
            ));
        }
        let raw = self.inner.raw_bytes();
        let backing = self.inner.backing_clone();
        let num_rows = self.inner.header.num_rows as usize;
        // Phase 1: validate all row indices and spans BEFORE writing to `dst_lbl_buf` so any error
        // leaves the caller's destination buffer untouched.
        let mut staged: Vec<(usize, usize, i64)> = Vec::with_capacity(indices.len());
        for &r in &indices {
            if r >= num_rows {
                drop(wbuf);
                return Err(PyIndexError::new_err(format!("row {r} >= {num_rows}")));
            }
            let (off, len) = self.inner.fast_varlen_span(&bl, r).map_err(to_py_err)?;
            self.inner
                .verify_fast_fixed_row(&il, r)
                .map_err(to_py_err)?;
            let lo = il.base_off + r * il.row_stride;
            let lbl = if is_i64 {
                let v = i64::from_le_bytes(raw[lo..lo + 8].try_into().unwrap());
                if label_itemsize == 4 && i32::try_from(v).is_err() {
                    drop(wbuf);
                    return Ok(None);
                }
                v
            } else {
                i32::from_le_bytes(raw[lo..lo + 4].try_into().unwrap()) as i64
            };
            staged.push((off, len, lbl));
        }
        // Phase 2: commit validated slices and labels into `dst_bytes`.
        let mut slices = Vec::with_capacity(staged.len());
        // SAFETY: `wbuf` is pinned writable for the duration of this loop, `needed > 0` implies
        // `dst_ptr` is non-null, and `[start..end]` is in bounds.
        #[allow(unsafe_code)]
        let dst_bytes = unsafe { std::slice::from_raw_parts_mut(dst_ptr, needed) };
        for (i, (off, len, lbl)) in staged.into_iter().enumerate() {
            slices.push(PyLdv2BufferSlice {
                backing: backing.clone(),
                offset: off,
                len,
            });
            let doff = i * label_itemsize;
            if label_itemsize == 8 {
                dst_bytes[doff..doff + 8].copy_from_slice(&lbl.to_ne_bytes());
            } else {
                dst_bytes[doff..doff + 4].copy_from_slice(&(lbl as i32).to_ne_bytes());
            }
        }
        drop(wbuf);
        Ok(Some(slices))
    }

    /// Zero-Python-object GIL-free vision fast path: writes raw `(ptr, len)` pairs for all
    /// `row_indices` of a `BINARY` column directly into caller-provided `usize`-width buffers
    /// (`np.uintp`) AND writes `INT32`/`INT64` labels straight into `dst_lbl_buf` (`int64`/`int32`),
    /// returning ONE keepalive `PyLdv2BufferSlice` that pins the mmap backing during C++ decode.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (bytes_col, i32_col, row_indices, dst_ptrs_buf, dst_lens_buf, dst_lbl_buf, dst_row_offset=0, label_itemsize=8))]
    pub fn take_bytes_ptrs_and_i32_into(
        &self,
        py: Python<'_>,
        bytes_col: &str,
        i32_col: &str,
        row_indices: &Bound<'_, PyAny>,
        dst_ptrs_buf: &Bound<'_, PyAny>,
        dst_lens_buf: &Bound<'_, PyAny>,
        dst_lbl_buf: &Bound<'_, PyAny>,
        dst_row_offset: usize,
        label_itemsize: usize,
    ) -> PyResult<Option<PyLdv2BufferSlice>> {
        if label_itemsize != 4 && label_itemsize != 8 {
            return Ok(None);
        }
        let Some(bl) = self
            .inner
            .fast_varlen_layout(bytes_col)
            .map_err(to_py_err)?
        else {
            return Ok(None);
        };
        if bl.is_utf8 {
            return Ok(None);
        }
        let Some(il) = self.inner.fast_fixed_layout(i32_col).map_err(to_py_err)? else {
            return Ok(None);
        };
        let is_i64 = match (il.logical_type_id, il.elem_width) {
            (TYPE_I32, 4) => false,
            (TYPE_I64, 8) => true,
            _ => return Ok(None),
        };
        let indices = extract_row_indices_usize(row_indices)?;
        let raw_len = self.inner.raw_bytes().len();
        let backing = self.inner.backing_clone();
        if indices.is_empty() {
            return Ok(Some(PyLdv2BufferSlice {
                backing,
                offset: 0,
                len: raw_len,
            }));
        }
        let ptr_wbuf = WritablePyBuf::acquire(dst_ptrs_buf)?;
        let len_wbuf = WritablePyBuf::acquire(dst_lens_buf)?;
        let lbl_wbuf = WritablePyBuf::acquire(dst_lbl_buf)?;

        let ptr_slice = ptr_wbuf.as_send_slice();
        let len_slice = len_wbuf.as_send_slice();
        let lbl_slice = lbl_wbuf.as_send_slice();

        let word_sz = std::mem::size_of::<usize>();
        let ptr_bytes_needed = indices
            .len()
            .checked_mul(word_sz)
            .ok_or_else(|| PyValueError::new_err("ptr buffer byte length overflow"))?;
        let lbl_start = dst_row_offset
            .checked_mul(label_itemsize)
            .ok_or_else(|| PyValueError::new_err("dst_row_offset overflow"))?;
        let lbl_needed = indices
            .len()
            .checked_mul(label_itemsize)
            .ok_or_else(|| PyValueError::new_err("label buffer byte length overflow"))?;
        let lbl_end = lbl_start
            .checked_add(lbl_needed)
            .ok_or_else(|| PyValueError::new_err("label buffer end overflow"))?;
        if ptr_slice.len < ptr_bytes_needed
            || len_slice.len < ptr_bytes_needed
            || lbl_end > lbl_slice.len
        {
            drop(lbl_wbuf);
            drop(len_wbuf);
            drop(ptr_wbuf);
            return Ok(None);
        }
        #[allow(unsafe_code)]
        let lbl_ptr = unsafe { lbl_slice.as_mut_ptr().add(lbl_start) };
        if self
            .inner
            .backing_overlaps(ptr_slice.as_mut_ptr(), ptr_bytes_needed)
            || self
                .inner
                .backing_overlaps(len_slice.as_mut_ptr(), ptr_bytes_needed)
            || self.inner.backing_overlaps(lbl_ptr, lbl_needed)
        {
            drop(lbl_wbuf);
            drop(len_wbuf);
            drop(ptr_wbuf);
            return Err(PyValueError::new_err(
                "destination buffer aliases ChunkReaderV2 backing memory",
            ));
        }
        if crate::pybuf::ranges_overlap(
            ptr_slice.as_mut_ptr(),
            ptr_bytes_needed,
            len_slice.as_mut_ptr(),
            ptr_bytes_needed,
        ) || crate::pybuf::ranges_overlap(
            ptr_slice.as_mut_ptr(),
            ptr_bytes_needed,
            lbl_ptr,
            lbl_needed,
        ) || crate::pybuf::ranges_overlap(
            len_slice.as_mut_ptr(),
            ptr_bytes_needed,
            lbl_ptr,
            lbl_needed,
        ) {
            drop(lbl_wbuf);
            drop(len_wbuf);
            drop(ptr_wbuf);
            return Err(PyValueError::new_err(
                "destination buffers must not alias one another",
            ));
        }

        let inner = Arc::clone(&self.inner);
        let ptr_addr = ptr_slice.as_mut_ptr() as usize;
        let len_addr = len_slice.as_mut_ptr() as usize;
        let lbl_addr = lbl_ptr as usize;

        let res: Ldv2Result<bool> = py.detach(move || {
            let raw = inner.raw_bytes();
            let raw_base = raw.as_ptr() as usize;
            let num_rows = inner.header.num_rows as usize;
            // Phase 1: validate all row indices & spans before mutating any destination buffer.
            let mut staged: Vec<(usize, usize, i64)> = Vec::with_capacity(indices.len());
            for &r in &indices {
                if r >= num_rows {
                    return Err(Ldv2Error::InvalidArgument(format!("row {r} >= {num_rows}")));
                }
                let (off, len) = inner.fast_varlen_span(&bl, r)?;
                inner.verify_fast_fixed_row(&il, r)?;
                let lo = il.base_off + r * il.row_stride;
                let lbl = if is_i64 {
                    let v = i64::from_le_bytes(raw[lo..lo + 8].try_into().unwrap());
                    if label_itemsize == 4 && i32::try_from(v).is_err() {
                        return Ok(false);
                    }
                    v
                } else {
                    i32::from_le_bytes(raw[lo..lo + 4].try_into().unwrap()) as i64
                };
                staged.push((off, len, lbl));
            }
            // Phase 2: write validated pointers, lengths, and labels directly into C buffers.
            #[allow(unsafe_code)]
            let (dst_ptrs, dst_lens, dst_lbl) = unsafe {
                (
                    std::slice::from_raw_parts_mut(ptr_addr as *mut u8, ptr_bytes_needed),
                    std::slice::from_raw_parts_mut(len_addr as *mut u8, ptr_bytes_needed),
                    std::slice::from_raw_parts_mut(lbl_addr as *mut u8, lbl_needed),
                )
            };
            for (i, (off, len, lbl)) in staged.into_iter().enumerate() {
                let p_val = if len > 0 { raw_base + off } else { 0usize };
                let woff = i * word_sz;
                dst_ptrs[woff..woff + word_sz].copy_from_slice(&p_val.to_ne_bytes());
                dst_lens[woff..woff + word_sz].copy_from_slice(&len.to_ne_bytes());
                let doff = i * label_itemsize;
                if label_itemsize == 8 {
                    dst_lbl[doff..doff + 8].copy_from_slice(&lbl.to_ne_bytes());
                } else {
                    dst_lbl[doff..doff + 4].copy_from_slice(&(lbl as i32).to_ne_bytes());
                }
            }
            Ok(true)
        });
        drop(lbl_wbuf);
        drop(len_wbuf);
        drop(ptr_wbuf);
        if !res.map_err(to_py_err)? {
            return Ok(None);
        }
        Ok(Some(PyLdv2BufferSlice {
            backing,
            offset: 0,
            len: raw_len,
        }))
    }

    /// Zero-copy pointer-table extraction for a single uncompressed `TYPE_BINARY` column
    /// (e.g. a column typed as `types.Image` / `types.Jpeg` during optimization).
    #[pyo3(signature = (bytes_col, row_indices, dst_ptrs_buf, dst_lens_buf))]
    pub fn take_bytes_ptrs_into(
        &self,
        py: Python<'_>,
        bytes_col: &str,
        row_indices: &Bound<'_, PyAny>,
        dst_ptrs_buf: &Bound<'_, PyAny>,
        dst_lens_buf: &Bound<'_, PyAny>,
    ) -> PyResult<Option<PyLdv2BufferSlice>> {
        let Some(bl) = self
            .inner
            .fast_varlen_layout(bytes_col)
            .map_err(to_py_err)?
        else {
            return Ok(None);
        };
        if bl.is_utf8 {
            return Ok(None);
        }
        let indices = extract_row_indices_usize(row_indices)?;
        let raw_len = self.inner.raw_bytes().len();
        let backing = self.inner.backing_clone();
        if indices.is_empty() {
            return Ok(Some(PyLdv2BufferSlice {
                backing,
                offset: 0,
                len: raw_len,
            }));
        }
        let ptr_wbuf = WritablePyBuf::acquire(dst_ptrs_buf)?;
        let len_wbuf = WritablePyBuf::acquire(dst_lens_buf)?;
        let ptr_slice = ptr_wbuf.as_send_slice();
        let len_slice = len_wbuf.as_send_slice();

        let word_sz = std::mem::size_of::<usize>();
        let ptr_bytes_needed = indices
            .len()
            .checked_mul(word_sz)
            .ok_or_else(|| PyValueError::new_err("ptr buffer byte length overflow"))?;
        if ptr_slice.len < ptr_bytes_needed || len_slice.len < ptr_bytes_needed {
            drop(len_wbuf);
            drop(ptr_wbuf);
            return Ok(None);
        }
        if self
            .inner
            .backing_overlaps(ptr_slice.as_mut_ptr(), ptr_bytes_needed)
            || self
                .inner
                .backing_overlaps(len_slice.as_mut_ptr(), ptr_bytes_needed)
        {
            drop(len_wbuf);
            drop(ptr_wbuf);
            return Err(PyValueError::new_err(
                "destination buffer aliases ChunkReaderV2 backing memory",
            ));
        }
        if crate::pybuf::ranges_overlap(
            ptr_slice.as_mut_ptr(),
            ptr_bytes_needed,
            len_slice.as_mut_ptr(),
            ptr_bytes_needed,
        ) {
            drop(len_wbuf);
            drop(ptr_wbuf);
            return Err(PyValueError::new_err(
                "destination buffers must not alias one another",
            ));
        }

        let inner = Arc::clone(&self.inner);
        let ptr_addr = ptr_slice.as_mut_ptr() as usize;
        let len_addr = len_slice.as_mut_ptr() as usize;

        let res: Ldv2Result<()> = py.detach(move || {
            let raw = inner.raw_bytes();
            let raw_base = raw.as_ptr() as usize;
            let num_rows = inner.header.num_rows as usize;
            let mut staged: Vec<(usize, usize)> = Vec::with_capacity(indices.len());
            for &r in &indices {
                if r >= num_rows {
                    return Err(Ldv2Error::InvalidArgument(format!("row {r} >= {num_rows}")));
                }
                let (off, len) = inner.fast_varlen_span(&bl, r)?;
                staged.push((off, len));
            }
            #[allow(unsafe_code)]
            let (dst_ptrs, dst_lens) = unsafe {
                (
                    std::slice::from_raw_parts_mut(ptr_addr as *mut u8, ptr_bytes_needed),
                    std::slice::from_raw_parts_mut(len_addr as *mut u8, ptr_bytes_needed),
                )
            };
            for (i, (off, len)) in staged.into_iter().enumerate() {
                let p_val = if len > 0 { raw_base + off } else { 0usize };
                let woff = i * word_sz;
                dst_ptrs[woff..woff + word_sz].copy_from_slice(&p_val.to_ne_bytes());
                dst_lens[woff..woff + word_sz].copy_from_slice(&len.to_ne_bytes());
            }
            Ok(())
        });

        drop(len_wbuf);
        drop(ptr_wbuf);
        res.map_err(to_py_err)?;
        Ok(Some(PyLdv2BufferSlice {
            backing,
            offset: 0,
            len: raw_len,
        }))
    }

    /// Single-call columnar batch reader for unencrypted, non-nullable `BINARY`/`UTF8` columns.
    /// Returns a list of Python lists (one per column: `list[bytes]` or `list[str]`) directly from
    /// mmap without per-row dict allocation, full-chunk decode, or `default_collate` transposition.
    #[pyo3(signature = (col_names, row_indices))]
    pub fn take_varlen_columns_batch<'py>(
        &self,
        py: Python<'py>,
        col_names: Vec<String>,
        row_indices: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Vec<Bound<'py, PyList>>>> {
        let mut layouts = Vec::with_capacity(col_names.len());
        for cname in &col_names {
            let Some(l) = self.inner.fast_varlen_layout(cname).map_err(to_py_err)? else {
                return Ok(None);
            };
            layouts.push(l);
        }
        let indices = extract_row_indices_usize(row_indices)?;
        let raw = self.inner.raw_bytes();
        let num_rows = self.inner.header.num_rows as usize;
        let n_out = indices.len();
        for &r in &indices {
            if r >= num_rows {
                return Err(PyIndexError::new_err(format!("row {r} >= {num_rows}")));
            }
        }
        let mut out_cols = Vec::with_capacity(layouts.len());
        for l in &layouts {
            #[allow(unsafe_code)]
            let col_list: Bound<'py, PyList> = unsafe {
                let ptr = pyo3::ffi::PyList_New(n_out as pyo3::ffi::Py_ssize_t);
                Bound::from_owned_ptr_or_err(py, ptr)?.cast_into_unchecked()
            };
            if l.is_utf8 {
                for (out_idx, &r) in indices.iter().enumerate() {
                    let (off, len) = self.inner.fast_varlen_span(l, r).map_err(to_py_err)?;
                    let s = std::str::from_utf8(&raw[off..off + len])
                        .map_err(|e| PyValueError::new_err(format!("invalid UTF-8: {e}")))?;
                    let py_s = PyString::new(py, s);
                    #[allow(unsafe_code)]
                    unsafe {
                        pyo3::ffi::PyList_SET_ITEM(
                            col_list.as_ptr(),
                            out_idx as pyo3::ffi::Py_ssize_t,
                            py_s.into_ptr(),
                        );
                    }
                }
            } else {
                for (out_idx, &r) in indices.iter().enumerate() {
                    let (off, len) = self.inner.fast_varlen_span(l, r).map_err(to_py_err)?;
                    let py_b = PyBytes::new(py, &raw[off..off + len]);
                    #[allow(unsafe_code)]
                    unsafe {
                        pyo3::ffi::PyList_SET_ITEM(
                            col_list.as_ptr(),
                            out_idx as pyo3::ffi::Py_ssize_t,
                            py_b.into_ptr(),
                        );
                    }
                }
            }
            out_cols.push(col_list);
        }
        Ok(Some(out_cols))
    }

    /// Returns ONE zero-copy CPython `memoryview` over the chunk's contiguous backing memory.
    /// Workers can cache this once per shard and pass it to `take_vlm_batch_fast(..., chunk_mv=...)`
    /// so image slices avoid per-image `PyLdv2BufferSlice` allocations and cross-socket `Arc` atomic contention.
    pub fn raw_mmap_memoryview<'py>(&self, py: Python<'py>) -> PyResult<Option<Py<PyAny>>> {
        let raw = self.inner.raw_bytes();
        if raw.is_empty() {
            return Ok(None);
        }
        let s = Bound::new(
            py,
            PyLdv2BufferSlice {
                backing: self.inner.backing_clone(),
                offset: 0,
                len: raw.len(),
            },
        )?;
        #[allow(unsafe_code)]
        let mv = unsafe {
            let ptr = pyo3::ffi::PyMemoryView_FromObject(s.as_ptr());
            Bound::from_owned_ptr_or_err(py, ptr)?
        };
        Ok(Some(mv.unbind()))
    }

    /// Single-call zero-copy VLM batch (`id: INT64`, `text: UTF8`, `images: LIST<BINARY>`).
    /// Returns `list[{"id": int, "text": str, "images": list[memoryview | bytes]}]`.
    /// When `copy_bytes=False` (default, for thread workers), returns zero-copy `memoryview`s
    /// over the mmap backing (slicing `chunk_mv` directly when provided to avoid cross-thread
    /// `Arc` atomic refcount contention). When `copy_bytes=True` (for multiprocessing workers where
    /// `memoryview` is not picklable), returns `bytes` objects.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (id_col, text_col, images_col, row_indices, copy_bytes=false, chunk_mv=None))]
    pub fn take_vlm_batch_fast<'py>(
        &self,
        py: Python<'py>,
        id_col: &str,
        text_col: &str,
        images_col: &str,
        row_indices: &Bound<'_, PyAny>,
        copy_bytes: bool,
        chunk_mv: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyList>>> {
        let Some(idl) = self.inner.fast_fixed_layout(id_col).map_err(to_py_err)? else {
            return Ok(None);
        };
        if idl.logical_type_id != TYPE_I64 || idl.elem_width != 8 {
            return Ok(None);
        }
        let Some(tl) = self.inner.fast_varlen_layout(text_col).map_err(to_py_err)? else {
            return Ok(None);
        };
        if !tl.is_utf8 {
            return Ok(None);
        }
        let Some(iml) = self
            .inner
            .fast_list_binary_layout(images_col)
            .map_err(to_py_err)?
        else {
            return Ok(None);
        };
        let indices = extract_row_indices_usize(row_indices)?;
        let raw = self.inner.raw_bytes();
        let num_rows = self.inner.header.num_rows as usize;
        // Validate optional worker-local `chunk_mv` is a 1D, read-only, contiguous byte ("B")
        // memoryview pointing at this exact backing.
        let mv_ptr: Option<*mut pyo3::ffi::PyObject> = if !copy_bytes {
            chunk_mv.and_then(|cmv| validate_chunk_mv_ptr(cmv, raw))
        } else {
            None
        };
        // Only clone `Arc<Mmap>` if we actually need fallback per-image `PyLdv2BufferSlice` objects.
        let fallback_backing = if !copy_bytes && mv_ptr.is_none() {
            Some(self.inner.backing_clone())
        } else {
            None
        };
        // Avoid PyString::intern() here: under free-threaded Py3.14t (GIL=0), interning
        // acquires CPython's global string-intern mutex on every batch across all worker threads.
        let k_id = PyString::new(py, id_col);
        let k_text = PyString::new(py, text_col);
        let k_images = PyString::new(py, images_col);
        let n_out = indices.len();
        #[allow(unsafe_code)]
        let out_list: Bound<'py, PyList> = unsafe {
            let ptr = pyo3::ffi::PyList_New(n_out as pyo3::ffi::Py_ssize_t);
            Bound::from_owned_ptr_or_err(py, ptr)?.cast_into_unchecked()
        };
        let mut img_spans: Vec<(usize, usize)> = Vec::with_capacity(8);

        for (out_idx, r) in indices.into_iter().enumerate() {
            if r >= num_rows {
                return Err(PyIndexError::new_err(format!("row {r} >= {num_rows}")));
            }
            self.inner
                .verify_fast_fixed_row(&idl, r)
                .map_err(to_py_err)?;
            let io = idl.base_off + r * idl.row_stride;
            let id_val = i64::from_le_bytes(raw[io..io + 8].try_into().unwrap());
            let (toff, tlen) = self.inner.fast_varlen_span(&tl, r).map_err(to_py_err)?;
            let txt = std::str::from_utf8(&raw[toff..toff + tlen])
                .map_err(|e| PyValueError::new_err(format!("invalid UTF-8: {e}")))?;
            self.inner
                .fast_list_binary_spans(&iml, r, &mut img_spans)
                .map_err(to_py_err)?;
            let n_imgs = img_spans.len();
            #[allow(unsafe_code)]
            let py_imgs: Bound<'py, PyList> = unsafe {
                let ptr = pyo3::ffi::PyList_New(n_imgs as pyo3::ffi::Py_ssize_t);
                Bound::from_owned_ptr_or_err(py, ptr)?.cast_into_unchecked()
            };
            if copy_bytes {
                for (j, &(off, len)) in img_spans.iter().enumerate() {
                    let b = PyBytes::new(py, &raw[off..off + len]);
                    #[allow(unsafe_code)]
                    unsafe {
                        pyo3::ffi::PyList_SET_ITEM(
                            py_imgs.as_ptr(),
                            j as pyo3::ffi::Py_ssize_t,
                            b.into_ptr(),
                        );
                    }
                }
            } else if let Some(cmv_ptr) = mv_ptr {
                for (j, &(off, len)) in img_spans.iter().enumerate() {
                    let lo = pyo3::ffi::Py_ssize_t::try_from(off)
                        .map_err(|_| PyValueError::new_err("slice offset overflow"))?;
                    let hi = pyo3::ffi::Py_ssize_t::try_from(off + len)
                        .map_err(|_| PyValueError::new_err("slice end overflow"))?;
                    #[allow(unsafe_code)]
                    let sub_mv = unsafe {
                        let ptr = pyo3::ffi::PySequence_GetSlice(cmv_ptr, lo, hi);
                        Bound::from_owned_ptr_or_err(py, ptr)?
                    };
                    #[allow(unsafe_code)]
                    unsafe {
                        pyo3::ffi::PyList_SET_ITEM(
                            py_imgs.as_ptr(),
                            j as pyo3::ffi::Py_ssize_t,
                            sub_mv.into_ptr(),
                        );
                    }
                }
            } else {
                let backing = fallback_backing.as_ref().unwrap();
                for (j, &(off, len)) in img_spans.iter().enumerate() {
                    let s = Bound::new(
                        py,
                        PyLdv2BufferSlice {
                            backing: backing.clone(),
                            offset: off,
                            len,
                        },
                    )?;
                    #[allow(unsafe_code)]
                    let mv = unsafe {
                        let ptr = pyo3::ffi::PyMemoryView_FromObject(s.as_ptr());
                        Bound::from_owned_ptr_or_err(py, ptr)?
                    };
                    #[allow(unsafe_code)]
                    unsafe {
                        pyo3::ffi::PyList_SET_ITEM(
                            py_imgs.as_ptr(),
                            j as pyo3::ffi::Py_ssize_t,
                            mv.into_ptr(),
                        );
                    }
                }
            }
            let d = PyDict::new(py);
            d.set_item(&k_id, id_val)?;
            d.set_item(&k_text, PyString::new(py, txt))?;
            d.set_item(&k_images, py_imgs)?;
            #[allow(unsafe_code)]
            unsafe {
                pyo3::ffi::PyList_SET_ITEM(
                    out_list.as_ptr(),
                    out_idx as pyo3::ffi::Py_ssize_t,
                    d.into_ptr(),
                );
            }
        }
        Ok(Some(out_list))
    }

    /// Single-call fast batch for text/metadata rows (`str` + `i64` columns, e.g. RL prompts / online pretrain).
    pub fn take_text_meta_batch<'py>(
        &self,
        py: Python<'py>,
        str_cols: Vec<String>,
        i64_cols: Vec<String>,
        row_indices: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyList>>> {
        let mut slayouts = Vec::with_capacity(str_cols.len());
        for c in &str_cols {
            let Some(l) = self.inner.fast_varlen_layout(c).map_err(to_py_err)? else {
                return Ok(None);
            };
            if !l.is_utf8 {
                return Ok(None);
            }
            slayouts.push((PyString::new(py, c), l));
        }
        let mut ilayouts = Vec::with_capacity(i64_cols.len());
        for c in &i64_cols {
            let Some(l) = self.inner.fast_fixed_layout(c).map_err(to_py_err)? else {
                return Ok(None);
            };
            if l.logical_type_id != TYPE_I64 || l.elem_width != 8 {
                return Ok(None);
            }
            ilayouts.push((PyString::new(py, c), l));
        }
        let indices = extract_row_indices_usize(row_indices)?;
        let raw = self.inner.raw_bytes();
        let num_rows = self.inner.header.num_rows as usize;
        let n_out = indices.len();
        #[allow(unsafe_code)]
        let out_list: Bound<'py, PyList> = unsafe {
            let ptr = pyo3::ffi::PyList_New(n_out as pyo3::ffi::Py_ssize_t);
            Bound::from_owned_ptr_or_err(py, ptr)?.cast_into_unchecked()
        };
        for (out_idx, r) in indices.into_iter().enumerate() {
            if r >= num_rows {
                return Err(PyIndexError::new_err(format!("row {r} >= {num_rows}")));
            }
            let d = PyDict::new(py);
            for (k, sl) in &slayouts {
                let (off, len) = self.inner.fast_varlen_span(sl, r).map_err(to_py_err)?;
                let s = std::str::from_utf8(&raw[off..off + len])
                    .map_err(|e| PyValueError::new_err(format!("invalid UTF-8: {e}")))?;
                d.set_item(k, PyString::new(py, s))?;
            }
            for (k, il) in &ilayouts {
                self.inner.verify_fast_fixed_row(il, r).map_err(to_py_err)?;
                let off = il.base_off + r * il.row_stride;
                let v = i64::from_le_bytes(raw[off..off + 8].try_into().unwrap());
                d.set_item(k, v)?;
            }
            #[allow(unsafe_code)]
            unsafe {
                pyo3::ffi::PyList_SET_ITEM(
                    out_list.as_ptr(),
                    out_idx as pyo3::ffi::Py_ssize_t,
                    d.into_ptr(),
                );
            }
        }
        Ok(Some(out_list))
    }
}

fn decoded_column_to_py(py: Python<'_>, col: DecodedColumn) -> PyResult<Py<PyAny>> {
    decoded_column_to_py_ex(py, col, false)
}

fn pack_arrow_validity_bitmap(validity: &[u8]) -> (Vec<u8>, usize) {
    let n = validity.len();
    let mut out = vec![0u8; n.div_ceil(8)];
    let mut nulls = 0usize;
    for (i, &v) in validity.iter().enumerate() {
        if v != 0 {
            out[i >> 3] |= 1u8 << (i & 7);
        } else {
            nulls += 1;
        }
    }
    (out, nulls)
}

fn decoded_column_to_arrow_bufs(py: Python<'_>, col: DecodedColumn) -> PyResult<Py<PyAny>> {
    if let DecodedValues::VarLen {
        is_utf8,
        offsets,
        data,
    } = col.values
    {
        let d = PyDict::new(py);
        d.set_item("column_id", col.column_id)?;
        d.set_item("name", col.name)?;
        d.set_item("logical_type_id", col.logical_type_id)?;
        d.set_item("elem_dtype_id", col.elem_dtype_id)?;
        d.set_item("num_rows", col.num_rows)?;
        d.set_item("kind", "varlen_buf")?;
        d.set_item("is_utf8", is_utf8)?;
        if let Some(ref v) = col.validity {
            let (bm, null_count) = pack_arrow_validity_bitmap(v);
            d.set_item(
                "validity_bitmap",
                Bound::new(py, PyLdv2OwnedBuffer::from_vec(bm))?,
            )?;
            d.set_item("null_count", null_count)?;
        } else {
            d.set_item("validity_bitmap", py.None())?;
            d.set_item("null_count", 0usize)?;
        }
        let mut offs_bytes = Vec::with_capacity(offsets.len() * 8);
        for &o in &offsets {
            offs_bytes.extend_from_slice(&o.to_le_bytes());
        }
        d.set_item(
            "offsets_buf",
            Bound::new(py, PyLdv2OwnedBuffer::from_vec(offs_bytes))?,
        )?;
        d.set_item(
            "data_buf",
            Bound::new(py, PyLdv2OwnedBuffer::from_vec(data))?,
        )?;
        return Ok(d.into_any().unbind());
    }
    decoded_column_to_py_ex(py, col, false)
}

fn decoded_column_to_py_ex(
    py: Python<'_>,
    col: DecodedColumn,
    fast_py: bool,
) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("column_id", col.column_id)?;
    d.set_item("name", col.name)?;
    d.set_item("logical_type_id", col.logical_type_id)?;
    d.set_item("elem_dtype_id", col.elem_dtype_id)?;
    d.set_item("num_rows", col.num_rows)?;

    if fast_py {
        match &col.values {
            DecodedValues::VarLen {
                is_utf8,
                offsets,
                data,
            } => {
                let n = col.num_rows;
                let validity = col.validity.as_deref();
                #[allow(unsafe_code)]
                let py_list: Bound<'_, PyList> = unsafe {
                    let ptr = pyo3::ffi::PyList_New(n as pyo3::ffi::Py_ssize_t);
                    Bound::from_owned_ptr_or_err(py, ptr)?.cast_into_unchecked()
                };
                for i in 0..n {
                    let obj: Py<PyAny> = if validity.is_some_and(|v| v[i] == 0) {
                        py.None()
                    } else {
                        let s = offsets[i] as usize;
                        let e = offsets[i + 1] as usize;
                        let slice = &data[s..e];
                        if *is_utf8 {
                            let st = std::str::from_utf8(slice).map_err(|err| {
                                PyValueError::new_err(format!("invalid UTF-8: {err}"))
                            })?;
                            PyString::new(py, st).into_any().unbind()
                        } else {
                            PyBytes::new(py, slice).into_any().unbind()
                        }
                    };
                    #[allow(unsafe_code)]
                    unsafe {
                        pyo3::ffi::PyList_SET_ITEM(
                            py_list.as_ptr(),
                            i as pyo3::ffi::Py_ssize_t,
                            obj.into_ptr(),
                        );
                    }
                }
                d.set_item("kind", "varlen")?;
                d.set_item("is_utf8", *is_utf8)?;
                d.set_item("validity", py.None())?;
                d.set_item("py_values", py_list)?;
                return Ok(d.into_any().unbind());
            }
            DecodedValues::ListVarLen {
                elem_dtype_id,
                list_depth,
                offset_levels,
                data,
            } if *list_depth == 1
                && matches!(
                    *elem_dtype_id,
                    crate::ldv2::format::TYPE_BINARY | crate::ldv2::format::TYPE_UTF8
                )
                && offset_levels.len() >= 2 =>
            {
                let n = col.num_rows;
                let validity = col.validity.as_deref();
                let row_offs = &offset_levels[0];
                let byte_offs = &offset_levels[1];
                let is_utf8 = *elem_dtype_id == crate::ldv2::format::TYPE_UTF8;
                #[allow(unsafe_code)]
                let py_list: Bound<'_, PyList> = unsafe {
                    let ptr = pyo3::ffi::PyList_New(n as pyo3::ffi::Py_ssize_t);
                    Bound::from_owned_ptr_or_err(py, ptr)?.cast_into_unchecked()
                };
                for i in 0..n {
                    let obj: Py<PyAny> = if validity.is_some_and(|v| v[i] == 0) {
                        py.None()
                    } else {
                        let rs = row_offs[i] as usize;
                        let re = row_offs[i + 1] as usize;
                        #[allow(unsafe_code)]
                        let inner: Bound<'_, PyList> = unsafe {
                            let ptr = pyo3::ffi::PyList_New((re - rs) as pyo3::ffi::Py_ssize_t);
                            Bound::from_owned_ptr_or_err(py, ptr)?.cast_into_unchecked()
                        };
                        for (k, j) in (rs..re).enumerate() {
                            let bs = byte_offs[j] as usize;
                            let be = byte_offs[j + 1] as usize;
                            let item: Py<PyAny> = if is_utf8 {
                                let st = std::str::from_utf8(&data[bs..be]).map_err(|err| {
                                    PyValueError::new_err(format!("invalid UTF-8: {err}"))
                                })?;
                                PyString::new(py, st).into_any().unbind()
                            } else {
                                PyBytes::new(py, &data[bs..be]).into_any().unbind()
                            };
                            #[allow(unsafe_code)]
                            unsafe {
                                pyo3::ffi::PyList_SET_ITEM(
                                    inner.as_ptr(),
                                    k as pyo3::ffi::Py_ssize_t,
                                    item.into_ptr(),
                                );
                            }
                        }
                        inner.into_any().unbind()
                    };
                    #[allow(unsafe_code)]
                    unsafe {
                        pyo3::ffi::PyList_SET_ITEM(
                            py_list.as_ptr(),
                            i as pyo3::ffi::Py_ssize_t,
                            obj.into_ptr(),
                        );
                    }
                }
                d.set_item("kind", "list_varlen")?;
                d.set_item("elem_dtype_id", *elem_dtype_id)?;
                d.set_item("list_depth", *list_depth)?;
                d.set_item("validity", py.None())?;
                d.set_item("py_values", py_list)?;
                return Ok(d.into_any().unbind());
            }
            _ => {}
        }
    }

    d.set_item("validity", col.validity)?;

    match col.values {
        DecodedValues::Fixed {
            row_byte_width,
            shape,
            data,
        } => {
            d.set_item("kind", "fixed")?;
            d.set_item("row_byte_width", row_byte_width)?;
            d.set_item("shape", shape)?;
            let buf = Bound::new(py, PyLdv2OwnedBuffer::from_vec(data))?;
            d.set_item("data", buf)?;
        }
        DecodedValues::VarLen {
            is_utf8,
            offsets,
            data,
        } => {
            d.set_item("kind", "varlen")?;
            d.set_item("is_utf8", is_utf8)?;
            d.set_item("offsets", offsets)?;
            d.set_item("data", PyBytes::new(py, &data))?;
        }
        DecodedValues::ListVarLen {
            elem_dtype_id,
            list_depth,
            offset_levels,
            data,
        } => {
            d.set_item("kind", "list_varlen")?;
            d.set_item("elem_dtype_id", elem_dtype_id)?;
            d.set_item("list_depth", list_depth)?;
            d.set_item("offset_levels", offset_levels)?;
            if matches!(
                elem_dtype_id,
                crate::ldv2::format::TYPE_BINARY | crate::ldv2::format::TYPE_UTF8
            ) {
                d.set_item("data", PyBytes::new(py, &data))?;
            } else {
                let buf = Bound::new(py, PyLdv2OwnedBuffer::from_vec(data))?;
                d.set_item("data", buf)?;
            }
        }
        DecodedValues::VarTensor {
            elem_dtype_id,
            shape_dims,
            row_offsets,
            row_shapes,
            data,
        } => {
            d.set_item("kind", "var_tensor")?;
            d.set_item("elem_dtype_id", elem_dtype_id)?;
            d.set_item("shape_dims", shape_dims)?;
            d.set_item("row_offsets", row_offsets)?;
            d.set_item("row_shapes", row_shapes)?;
            let buf = Bound::new(py, PyLdv2OwnedBuffer::from_vec(data))?;
            d.set_item("data", buf)?;
        }
        DecodedValues::BlobRef(rows) => {
            d.set_item("kind", "blob_ref")?;
            let j: Vec<BlobRefRowJson> = rows
                .into_iter()
                .map(|r| BlobRefRowJson {
                    uri_id: r.uri_id,
                    version_id_idx: r.version_id_idx,
                    byte_off: r.byte_off,
                    byte_len: r.byte_len,
                    etag_hint64: r.etag_hint64,
                    media_flags: r.media_flags,
                    content_type_id: r.content_type_id,
                    blake3_64: r.blake3_64,
                })
                .collect();
            d.set_item(
                "rows_json",
                serde_json::to_string(&j).map_err(|e| PyValueError::new_err(e.to_string()))?,
            )?;
        }
        DecodedValues::VideoSegment(rows) => {
            d.set_item("kind", "video_segment")?;
            let j: Vec<VideoSegmentRowJson> = rows
                .into_iter()
                .map(|r| VideoSegmentRowJson {
                    uri_id: r.uri_id,
                    init_segment_id: r.init_segment_id,
                    media_byte_off: r.media_byte_off,
                    media_byte_len: r.media_byte_len,
                    flags: r.flags,
                    decode_start_dts_us: r.decode_start_dts_us,
                    requested_pts_start_us: r.requested_pts_start_us,
                    requested_pts_end_us: r.requested_pts_end_us,
                    codec_fourcc: r.codec_fourcc,
                    version_id_idx: r.version_id_idx,
                    etag_hint64: r.etag_hint64,
                })
                .collect();
            d.set_item(
                "rows_json",
                serde_json::to_string(&j).map_err(|e| PyValueError::new_err(e.to_string()))?,
            )?;
        }
        DecodedValues::TemporalArray {
            clip_offsets,
            frame_offsets,
            data,
        } => {
            d.set_item("kind", "temporal_array")?;
            d.set_item("clip_offsets", clip_offsets)?;
            d.set_item("frame_offsets", frame_offsets)?;
            d.set_item("data", PyBytes::new(py, &data))?;
        }
        DecodedValues::ArrowPassthrough(frames) => {
            d.set_item("kind", "arrow_passthrough")?;
            let py_frames = PyList::empty(py);
            for (rc, bytes) in frames {
                py_frames.append((rc, PyBytes::new(py, &bytes)))?;
            }
            d.set_item("frames", py_frames)?;
        }
    }
    Ok(d.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (snapshot_json, auth_key_id=None, auth_dek=None))]
pub fn ldv2_encode_ldsm<'py>(
    py: Python<'py>,
    snapshot_json: &str,
    auth_key_id: Option<u32>,
    auth_dek: Option<&[u8]>,
) -> PyResult<Bound<'py, PyBytes>> {
    let auth_arr: Option<Zeroizing<[u8; 32]>> = match (auth_key_id, auth_dek) {
        (Some(_), Some(d)) => {
            if d.len() != 32 {
                return Err(PyValueError::new_err("LDSM DEK must be 32 bytes"));
            }
            let mut a = Zeroizing::new([0u8; 32]);
            a.copy_from_slice(d);
            Some(a)
        }
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "auth_key_id and auth_dek must both be set or both omitted",
            ));
        }
    };
    let snap_owned = snapshot_json.to_owned();
    let bytes = py
        .detach(move || -> Ldv2Result<Vec<u8>> {
            let snap: SnapshotRoot = serde_json::from_str(&snap_owned)
                .map_err(|e| Ldv2Error::InvalidArgument(e.to_string()))?;
            let auth = match (auth_key_id, auth_arr.as_deref()) {
                (Some(kid), Some(a)) => Some((kid, a)),
                _ => None,
            };
            encode_ldsm(&snap, auth)
        })
        .map_err(to_py_err)?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
#[pyo3(signature = (bytes, dek_map=None, require_encryption=false))]
pub fn ldv2_decode_ldsm(
    py: Python<'_>,
    bytes: &[u8],
    dek_map: Option<&Bound<'_, PyDict>>,
    require_encryption: bool,
) -> PyResult<String> {
    let kr = parse_key_ring(dek_map)?;
    let raw = bytes.to_vec();
    py.detach(move || -> Ldv2Result<String> {
        let (_hdr, snap) = decode_ldsm(&raw, kr.as_ref(), require_encryption)?;
        serde_json::to_string(&snap).map_err(|e| Ldv2Error::InvalidArgument(e.to_string()))
    })
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (entries_json, omit_spans=false))]
pub fn ldv2_encode_base_dir_page<'py>(
    py: Python<'py>,
    entries_json: &str,
    omit_spans: bool,
) -> PyResult<(Bound<'py, PyBytes>, String)> {
    let raw_json = entries_json.to_owned();
    let (bytes, hash) = py
        .detach(move || -> Ldv2Result<(Vec<u8>, [u8; 32])> {
            let raw: Vec<PyBaseChunkDirEntryJson> = serde_json::from_str(&raw_json)
                .map_err(|e| Ldv2Error::InvalidArgument(e.to_string()))?;
            let mut entries = Vec::with_capacity(raw.len());
            for r in raw {
                entries.push(r.try_into()?);
            }
            encode_base_dir_page_opts(&entries, omit_spans)
        })
        .map_err(to_py_err)?;
    Ok((PyBytes::new(py, &bytes), hex_hash32(&hash)))
}

#[pyfunction]
#[pyo3(signature = (slots_json, omit_spans=false))]
pub fn ldv2_encode_sidecar_dir_page<'py>(
    py: Python<'py>,
    slots_json: &str,
    omit_spans: bool,
) -> PyResult<(Bound<'py, PyBytes>, String)> {
    let raw_json = slots_json.to_owned();
    let (bytes, hash) = py
        .detach(move || -> Ldv2Result<(Vec<u8>, [u8; 32])> {
            let raw: Vec<Option<PySidecarChunkDirEntryJson>> = serde_json::from_str(&raw_json)
                .map_err(|e| Ldv2Error::InvalidArgument(e.to_string()))?;
            let mut slots = Vec::with_capacity(raw.len());
            for r in raw {
                slots.push(r.map(TryInto::try_into).transpose()?);
            }
            encode_sidecar_dir_page_opts(&slots, omit_spans)
        })
        .map_err(to_py_err)?;
    Ok((PyBytes::new(py, &bytes), hex_hash32(&hash)))
}

#[pyfunction]
pub fn ldv2_decode_dir_page(py: Python<'_>, bytes: &[u8]) -> PyResult<(String, String)> {
    let raw = bytes.to_vec();
    py.detach(move || -> Ldv2Result<(String, String)> {
        match decode_dir_page(&raw)? {
            DecodedDirPage::Base { entries, .. } => {
                let j: Vec<PyBaseChunkDirEntryJson> = entries.iter().map(Into::into).collect();
                let s = serde_json::to_string(&j)
                    .map_err(|e| Ldv2Error::InvalidArgument(e.to_string()))?;
                Ok(("base".to_string(), s))
            }
            DecodedDirPage::Sidecar { slots, .. } => {
                let j: Vec<Option<PySidecarChunkDirEntryJson>> =
                    slots.iter().map(|s| s.as_ref().map(Into::into)).collect();
                let s = serde_json::to_string(&j)
                    .map_err(|e| Ldv2Error::InvalidArgument(e.to_string()))?;
                Ok(("sidecar".to_string(), s))
            }
        }
    })
    .map_err(to_py_err)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PySelChunk {
    chunk_uuid_hex: String,
    rows: Vec<u32>,
    #[serde(default)]
    weights: Option<Vec<f32>>,
    #[serde(default)]
    chunk_weight_sum: f64,
}

#[pyfunction]
#[pyo3(signature = (chunks_json, has_weights, weights_codec=LDSV_WEIGHTS_F32))]
pub fn ldv2_encode_ldsv_page<'py>(
    py: Python<'py>,
    chunks_json: &str,
    has_weights: bool,
    weights_codec: u8,
) -> PyResult<(Bound<'py, PyBytes>, String)> {
    let raw_json = chunks_json.to_owned();
    let (bytes, hash) = py
        .detach(move || -> Ldv2Result<(Vec<u8>, [u8; 32])> {
            let raw: Vec<PySelChunk> = serde_json::from_str(&raw_json)
                .map_err(|e| Ldv2Error::InvalidArgument(e.to_string()))?;
            let mut inputs = Vec::with_capacity(raw.len());
            for ch in raw {
                let mut bm = RoaringBitmap::new();
                for r in ch.rows {
                    bm.insert(r);
                }
                inputs.push(ChunkSelectionInput {
                    chunk_uuid: hex_to_uuid(&ch.chunk_uuid_hex)?,
                    bitmap: bm,
                    weights: ch.weights,
                });
            }
            encode_ldsv_page_with_codec(&inputs, has_weights, weights_codec)
        })
        .map_err(to_py_err)?;
    Ok((PyBytes::new(py, &bytes), hex_hash32(&hash)))
}

#[pyfunction]
#[pyo3(signature = (bytes, base_chunk_rows=None))]
pub fn ldv2_decode_ldsv_page(
    py: Python<'_>,
    bytes: &[u8],
    base_chunk_rows: Option<HashMap<String, u32>>,
) -> PyResult<String> {
    let raw = bytes.to_vec();
    py.detach(move || -> Ldv2Result<String> {
        let bmap = match base_chunk_rows {
            Some(m) => {
                let mut out = HashMap::with_capacity(m.len());
                for (k, v) in m {
                    out.insert(hex_to_uuid(&k)?, v);
                }
                Some(out)
            }
            None => None,
        };
        let page = decode_ldsv_page(&raw, bmap.as_ref())?;
        const MAX_FLAT_JSON_ROWS: u64 = 16_777_216;
        let total_rows: u64 = page.chunks.iter().map(|c| c.bitmap.len()).sum();
        if total_rows > MAX_FLAT_JSON_ROWS {
            return Err(Ldv2Error::InvalidFormat(format!(
                "LDSV flat JSON export exceeds {MAX_FLAT_JSON_ROWS} rows ({total_rows}); use Ldv2LdsvPage.decode() instead"
            )));
        }
        let out: Vec<PySelChunk> = page
            .chunks
            .into_iter()
            .zip(page.chunk_weight_sums)
            .map(|(c, wsum)| PySelChunk {
                chunk_uuid_hex: uuid_to_hex(&c.chunk_uuid),
                rows: c.bitmap.iter().collect(),
                weights: c.weights,
                chunk_weight_sum: wsum,
            })
            .collect();
        serde_json::to_string(&out).map_err(|e| Ldv2Error::InvalidArgument(e.to_string()))
    })
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (ranges, chunk_bytes, coalesce_gap=262144, max_merged_range=16777216, collapse_threshold=0.70, min_range_chunk_bytes=0))]
pub fn ldv2_plan_ranges(
    ranges: Vec<(u64, u64)>,
    chunk_bytes: u64,
    coalesce_gap: u64,
    max_merged_range: u64,
    collapse_threshold: f64,
    min_range_chunk_bytes: u64,
) -> (Vec<(u64, u64)>, bool, f64) {
    let req: Vec<ByteRange> = ranges
        .into_iter()
        .map(|(s, e)| ByteRange::new(s, e))
        .collect();
    let cfg = RangePlannerConfig {
        coalesce_gap,
        max_merged_range,
        collapse_threshold,
        min_range_chunk_bytes,
    };
    let plan = plan_ranges(&req, chunk_bytes, cfg);
    (
        plan.ranges.into_iter().map(|r| (r.start, r.end)).collect(),
        plan.collapsed_to_full_object,
        plan.collapse_ratio,
    )
}

#[pyclass(frozen, name = "Ldv2Store", module = "litdata._litdata_rs")]
pub struct PyLdv2Store {
    inner: Arc<Ldv2Store>,
    uploader: Ldv2AsyncUploader,
}

#[pymethods]
impl PyLdv2Store {
    #[new]
    #[pyo3(signature = (uri, storage_options=None, allow_unsafe_local_fs=false, cache_dir=None, cache_block_size=None, cache_max_bytes=None))]
    pub fn new(
        uri: &str,
        storage_options: Option<HashMap<String, String>>,
        allow_unsafe_local_fs: bool,
        cache_dir: Option<&str>,
        cache_block_size: Option<u64>,
        cache_max_bytes: Option<u64>,
    ) -> PyResult<Self> {
        let opts = storage_options.unwrap_or_default();
        let inner = Arc::new(
            Ldv2Store::open_with_cache_dir(
                uri,
                &opts,
                allow_unsafe_local_fs,
                cache_dir.map(Path::new),
                cache_block_size.unwrap_or(DEFAULT_CACHE_BLOCK_SIZE),
                cache_max_bytes.unwrap_or(10 * 1024 * 1024 * 1024),
            )
            .map_err(to_py_err)?,
        );
        let uploader = Ldv2AsyncUploader::new(Arc::clone(&inner), 2);
        Ok(Self { inner, uploader })
    }

    pub fn uri(&self) -> &str {
        self.inner.uri()
    }

    pub fn is_local(&self) -> bool {
        self.inner.is_local()
    }

    pub fn check_write_safety(&self) -> PyResult<()> {
        self.inner.check_write_safety().map_err(to_py_err)
    }

    pub fn get<'py>(
        &self,
        py: Python<'py>,
        rel_path: &str,
    ) -> PyResult<(Bound<'py, PyBytes>, String)> {
        let res = py.detach(|| self.inner.get(rel_path)).map_err(to_py_err)?;
        let meta_json =
            serde_json::to_string(&res.meta).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((PyBytes::new(py, &res.data), meta_json))
    }

    pub fn get_immutable_cached<'py>(
        &self,
        py: Python<'py>,
        rel_path: &str,
        cache_key: &str,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let data = py
            .detach(|| self.inner.get_immutable_cached(rel_path, cache_key))
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, &data))
    }

    pub fn get_immutable_cached_blake3<'py>(
        &self,
        py: Python<'py>,
        rel_path: &str,
        cache_key: &str,
        expected_blake3_hex: &str,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let data = py
            .detach(|| {
                self.inner
                    .get_immutable_cached_blake3(rel_path, cache_key, expected_blake3_hex)
            })
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, &data))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rel_path, cache_key, dek_map=None, require_encryption=false, expected_uuid_hex=None, expected_footer_auth_hex=None))]
    pub fn open_chunk_reader_remote_verified(
        &self,
        py: Python<'_>,
        rel_path: &str,
        cache_key: &str,
        dek_map: Option<&Bound<'_, PyDict>>,
        require_encryption: bool,
        expected_uuid_hex: Option<&str>,
        expected_footer_auth_hex: Option<&str>,
    ) -> PyResult<PyChunkReaderV2> {
        let key_ring = parse_key_ring(dek_map)?;
        let expected_identity: Option<([u8; 16], [u8; 32])> =
            match (expected_uuid_hex, expected_footer_auth_hex) {
                (Some(u), Some(a)) if !u.is_empty() && !a.is_empty() => {
                    let uid = hex_to_uuid(u).map_err(to_py_err)?;
                    let auth = crate::ldv2::manifest::parse_hex_hash32(a).map_err(to_py_err)?;
                    Some((uid, auth))
                }
                _ => None,
            };
        let reader = py
            .detach(|| {
                self.inner.open_chunk_reader_remote_verified(
                    rel_path,
                    cache_key,
                    key_ring.as_ref(),
                    require_encryption,
                    expected_identity,
                )
            })
            .map_err(to_py_err)?;
        Ok(PyChunkReaderV2 {
            inner: Arc::new(reader),
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rel_path, cache_key, chunk_bytes, col_flids, fallback_names, row_indices=None, dek_map=None, require_encryption=false, dir_spans_json=None, footer_off=0, footer_len=0, expected_uuid_hex=None, expected_footer_auth_hex=None))]
    pub fn read_chunk_columns_remote(
        &self,
        py: Python<'_>,
        rel_path: &str,
        cache_key: &str,
        chunk_bytes: u64,
        col_flids: Vec<usize>,
        fallback_names: Vec<String>,
        row_indices: Option<Vec<u32>>,
        dek_map: Option<&Bound<'_, PyDict>>,
        require_encryption: bool,
        dir_spans_json: Option<&str>,
        footer_off: u64,
        footer_len: u32,
        expected_uuid_hex: Option<&str>,
        expected_footer_auth_hex: Option<&str>,
    ) -> PyResult<(Vec<Py<PyAny>>, u64, usize)> {
        let key_ring = parse_key_ring(dek_map)?;
        let expected_identity: Option<([u8; 16], [u8; 32])> =
            match (expected_uuid_hex, expected_footer_auth_hex) {
                (Some(u), Some(a)) if !u.is_empty() && !a.is_empty() => {
                    let uid = hex_to_uuid(u).map_err(to_py_err)?;
                    let auth = crate::ldv2::manifest::parse_hex_hash32(a).map_err(to_py_err)?;
                    Some((uid, auth))
                }
                _ => None,
            };
        let parsed_spans: Option<Vec<DirSpanEntry>> = match dir_spans_json {
            Some(js) if !js.is_empty() => Some(
                serde_json::from_str::<Vec<DirSpanEntry>>(js)
                    .map_err(|e| PyValueError::new_err(format!("invalid dir_spans_json: {e}")))?,
            ),
            _ => None,
        };
        let (cols, bytes_fetched, http_reqs) = py
            .detach(|| {
                self.inner.read_chunk_columns_remote_with_spans_verified(
                    rel_path,
                    cache_key,
                    chunk_bytes,
                    &col_flids,
                    &fallback_names,
                    row_indices.as_deref(),
                    parsed_spans.as_deref(),
                    footer_off,
                    footer_len,
                    key_ring.as_ref(),
                    require_encryption,
                    expected_identity,
                )
            })
            .map_err(to_py_err)?;
        let py_cols = cols
            .into_iter()
            .map(|c| decoded_column_to_py(py, c))
            .collect::<PyResult<Vec<_>>>()?;
        Ok((py_cols, bytes_fetched, http_reqs))
    }

    /// TRUE Zero-Footer 1-RTT/2-RTT remote read directly from `LDPG` chunk entry + `LDSM` column specs (Rev 10 M2/D5).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rel_path, cache_key, chunk_meta_json, dir_spans_json, col_specs_json, row_indices=None, dek_map=None, require_encryption=false, fast_py=false))]
    pub fn read_chunk_columns_zero_footer(
        &self,
        py: Python<'_>,
        rel_path: &str,
        cache_key: &str,
        chunk_meta_json: &str,
        dir_spans_json: &str,
        col_specs_json: &str,
        row_indices: Option<Vec<u32>>,
        dek_map: Option<&Bound<'_, PyDict>>,
        require_encryption: bool,
        fast_py: bool,
    ) -> PyResult<(Vec<Py<PyAny>>, u64, usize)> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct PyDirChunkMetaJson {
            chunk_uuid_hex: String,
            footer_auth_or_blake3_hex: String,
            schema_fingerprint: u64,
            chunk_bytes: u64,
            footer_off: u64,
            footer_len: u32,
            #[serde(default)]
            footer_crc32c: u32,
            num_rows: u32,
            #[serde(default)]
            key_id: u32,
            #[serde(default = "default_format_major")]
            format_major: u16,
            #[serde(default)]
            file_flags: u16,
            #[serde(default)]
            is_sidecar: bool,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct PyDirColumnSpecJson {
            file_local_column_id: u32,
            name: String,
            logical_type_id: u16,
            #[serde(default)]
            elem_dtype_id: u16,
            #[serde(default)]
            list_depth: u8,
            #[serde(default)]
            shape: Vec<u32>,
            #[serde(default)]
            group_id: Option<u32>,
            #[serde(default)]
            group_field_off: u32,
            #[serde(default)]
            byte_width: u32,
        }
        let key_ring = parse_key_ring(dek_map)?;
        let mj: PyDirChunkMetaJson = serde_json::from_str(chunk_meta_json)
            .map_err(|e| PyValueError::new_err(format!("invalid chunk_meta_json: {e}")))?;
        let meta = DirChunkMeta {
            chunk_uuid: hex_to_uuid(&mj.chunk_uuid_hex).map_err(to_py_err)?,
            footer_auth_or_blake3: if mj.footer_auth_or_blake3_hex.is_empty() {
                [0u8; 32]
            } else {
                parse_hex_hash32(&mj.footer_auth_or_blake3_hex).map_err(to_py_err)?
            },
            schema_fingerprint: mj.schema_fingerprint,
            chunk_bytes: mj.chunk_bytes,
            footer_off: mj.footer_off,
            footer_len: mj.footer_len,
            footer_crc32c: mj.footer_crc32c,
            num_rows: mj.num_rows,
            key_id: mj.key_id,
            format_major: mj.format_major,
            file_flags: mj.file_flags,
            is_sidecar: mj.is_sidecar,
        };
        let spans: Vec<DirSpanEntry> = serde_json::from_str(dir_spans_json)
            .map_err(|e| PyValueError::new_err(format!("invalid dir_spans_json: {e}")))?;
        let raw_specs: Vec<PyDirColumnSpecJson> = serde_json::from_str(col_specs_json)
            .map_err(|e| PyValueError::new_err(format!("invalid col_specs_json: {e}")))?;
        let col_specs: Vec<DirColumnSpec> = raw_specs
            .into_iter()
            .map(|s| DirColumnSpec {
                file_local_column_id: s.file_local_column_id,
                name: s.name,
                logical_type_id: s.logical_type_id,
                elem_dtype_id: s.elem_dtype_id,
                list_depth: s.list_depth,
                shape: s.shape,
                group_id: s.group_id,
                group_field_off: s.group_field_off,
                byte_width: s.byte_width,
            })
            .collect();
        let (cols, bytes_fetched, http_reqs) = py
            .detach(|| {
                self.inner.read_chunk_columns_zero_footer(
                    rel_path,
                    cache_key,
                    &meta,
                    &spans,
                    &col_specs,
                    row_indices.as_deref(),
                    key_ring.as_ref(),
                    require_encryption,
                )
            })
            .map_err(to_py_err)?;
        let py_cols = cols
            .into_iter()
            .map(|c| decoded_column_to_py_ex(py, c, fast_py))
            .collect::<PyResult<Vec<_>>>()?;
        Ok((py_cols, bytes_fetched, http_reqs))
    }

    /// Fused zero-bounce chunk write + upload directly from Rust (avoids 128 MB Rust->PyBytes->Rust copy).
    /// When `async_upload=True` on cloud stores, enqueues the PUT on a bounded background Tokio queue;
    /// call `flush_uploads()` before writing checkpoints or staging manifests.
    #[pyo3(signature = (rel_path, columns, opts_json, dek=None, async_upload=false))]
    pub fn write_and_put_chunk(
        &self,
        py: Python<'_>,
        rel_path: &str,
        columns: &Bound<'_, PyList>,
        opts_json: &str,
        dek: Option<&[u8]>,
        async_upload: bool,
    ) -> PyResult<String> {
        let cols = parse_column_inputs(columns)?;
        let (num_rows, mut opts) = build_write_options(opts_json, dek)?;
        let rel = rel_path.to_string();
        let dir_entry = py
            .detach(|| -> Ldv2Result<PyBaseChunkDirEntryJson> {
                let res = write_chunk_to_vec(num_rows, cols, &opts);
                if let Some((_, ref mut key)) = opts.encryption {
                    zeroize::Zeroize::zeroize(key);
                }
                let written = res?;
                let dir_entry = build_base_chunk_dir_entry(&written)?;
                let mut entry_json = PyBaseChunkDirEntryJson::from(&dir_entry);
                let gl = extract_group_layouts_from_written(&written);
                if !gl.is_empty() {
                    entry_json.group_layouts = Some(gl);
                }
                if async_upload {
                    self.uploader.submit(rel, written.bytes, false)?;
                } else if !opts.sync_file && self.inner.is_local() {
                    self.inner.put_nosync(&rel, written.bytes, false)?;
                } else {
                    self.inner.put(&rel, written.bytes, false)?;
                }
                Ok(entry_json)
            })
            .map_err(to_py_err)?;
        serde_json::to_string(&dir_entry).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Parallel local durability barrier: fsyncs all written files and their unique parent
    /// directories before manifest/ref publication (no-op on cloud stores).
    pub fn sync_paths(&self, py: Python<'_>, rel_paths: Vec<String>) -> PyResult<()> {
        py.detach(|| self.inner.sync_local_paths(&rel_paths))
            .map_err(to_py_err)
    }

    pub fn flush_uploads(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.uploader.flush()).map_err(to_py_err)
    }

    #[pyo3(signature = (items, concurrency=32))]
    pub fn put_many(
        &self,
        py: Python<'_>,
        items: Vec<(String, Vec<u8>, bool)>,
        concurrency: usize,
    ) -> PyResult<usize> {
        let prepared: Vec<(String, bytes::Bytes, bool)> = items
            .into_iter()
            .map(|(rel, data, no_cache)| (rel, bytes::Bytes::from(data), no_cache))
            .collect();
        let n = prepared.len();
        py.detach(|| self.inner.put_many(prepared, concurrency))
            .map_err(to_py_err)?;
        Ok(n)
    }

    #[pyo3(signature = (rel_paths, concurrency=32))]
    pub fn get_many<'py>(
        &self,
        py: Python<'py>,
        rel_paths: Vec<String>,
        concurrency: usize,
    ) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        let bufs = py
            .detach(|| self.inner.get_many(&rel_paths, concurrency))
            .map_err(to_py_err)?;
        Ok(bufs.into_iter().map(|b| PyBytes::new(py, &b)).collect())
    }

    #[pyo3(signature = (rel_paths, concurrency=32))]
    pub fn delete_many(
        &self,
        py: Python<'_>,
        rel_paths: Vec<String>,
        concurrency: usize,
    ) -> PyResult<()> {
        py.detach(|| self.inner.delete_many(&rel_paths, concurrency))
            .map_err(to_py_err)
    }

    pub fn get_range<'py>(
        &self,
        py: Python<'py>,
        rel_path: &str,
        start: u64,
        end: u64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let data = py
            .detach(|| self.inner.get_range(rel_path, start, end))
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, &data))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rel_path, ranges, chunk_bytes, coalesce_gap=262144, max_merged_range=16777216, collapse_threshold=0.70, min_range_chunk_bytes=0))]
    pub fn get_ranges_planned<'py>(
        &self,
        py: Python<'py>,
        rel_path: &str,
        ranges: Vec<(u64, u64)>,
        chunk_bytes: u64,
        coalesce_gap: u64,
        max_merged_range: u64,
        collapse_threshold: f64,
        min_range_chunk_bytes: u64,
    ) -> PyResult<(Vec<Bound<'py, PyBytes>>, bool, usize)> {
        let req: Vec<ByteRange> = ranges
            .into_iter()
            .map(|(s, e)| ByteRange::new(s, e))
            .collect();
        let cfg = RangePlannerConfig {
            coalesce_gap,
            max_merged_range,
            collapse_threshold,
            min_range_chunk_bytes,
        };
        let (bufs, collapsed, http_reqs) = py
            .detach(|| {
                self.inner
                    .get_ranges_planned(rel_path, &req, chunk_bytes, cfg)
            })
            .map_err(to_py_err)?;
        let py_bufs: Vec<Bound<'py, PyBytes>> =
            bufs.into_iter().map(|b| PyBytes::new(py, &b)).collect();
        Ok((py_bufs, collapsed, http_reqs))
    }

    pub fn head(&self, py: Python<'_>, rel_path: &str) -> PyResult<String> {
        let meta = py.detach(|| self.inner.head(rel_path)).map_err(to_py_err)?;
        serde_json::to_string(&meta).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (rel_paths, concurrency=32))]
    pub fn head_many(
        &self,
        py: Python<'_>,
        rel_paths: Vec<String>,
        concurrency: usize,
    ) -> PyResult<String> {
        let metas = py
            .detach(|| self.inner.head_many(&rel_paths, concurrency))
            .map_err(to_py_err)?;
        serde_json::to_string(&metas).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (rel_path, data, no_cache=false))]
    pub fn put(
        &self,
        py: Python<'_>,
        rel_path: &str,
        data: Vec<u8>,
        no_cache: bool,
    ) -> PyResult<String> {
        let res = py
            .detach(|| self.inner.put(rel_path, data, no_cache))
            .map_err(to_py_err)?;
        serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (rel_path, data, no_cache=true))]
    pub fn put_if_not_exists(
        &self,
        py: Python<'_>,
        rel_path: &str,
        data: Vec<u8>,
        no_cache: bool,
    ) -> PyResult<String> {
        let res = py
            .detach(|| self.inner.put_if_not_exists(rel_path, data, no_cache))
            .map_err(to_py_err)?;
        serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (rel_path, data, expected_etag=None, expected_version=None, no_cache=true))]
    pub fn put_if_match(
        &self,
        py: Python<'_>,
        rel_path: &str,
        data: Vec<u8>,
        expected_etag: Option<String>,
        expected_version: Option<String>,
        no_cache: bool,
    ) -> PyResult<String> {
        let res = py
            .detach(|| {
                self.inner
                    .put_if_match(rel_path, data, expected_etag, expected_version, no_cache)
            })
            .map_err(to_py_err)?;
        serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    pub fn delete(&self, py: Python<'_>, rel_path: &str) -> PyResult<()> {
        py.detach(|| self.inner.delete(rel_path)).map_err(to_py_err)
    }

    pub fn list_prefix(&self, py: Python<'_>, prefix: &str) -> PyResult<String> {
        let items = py
            .detach(|| self.inner.list_prefix(prefix))
            .map_err(to_py_err)?;
        serde_json::to_string(&items).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    pub fn server_time_unix_ms(&self, py: Python<'_>) -> PyResult<i64> {
        py.detach(|| self.inner.server_time_unix_ms())
            .map_err(to_py_err)
    }

    pub fn verify_cas_support(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.verify_cas_support())
            .map_err(to_py_err)
    }

    pub fn cache_stats_json(&self) -> PyResult<Option<String>> {
        match self.inner.cache() {
            Some(c) => {
                let s = serde_json::to_string(&c.stats.snapshot())
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                Ok(Some(s))
            }
            None => Ok(None),
        }
    }

    #[pyo3(signature = (target_bytes=None))]
    pub fn evict_cache(&self, py: Python<'_>, target_bytes: Option<u64>) -> PyResult<u64> {
        match self.inner.cache() {
            Some(c) => py.detach(|| c.evict(target_bytes)).map_err(to_py_err),
            None => Ok(0),
        }
    }
}

#[pyfunction]
pub fn ldv2_compute_chunks_per_page(chunk_entry_bytes: usize) -> usize {
    compute_chunks_per_page(chunk_entry_bytes)
}

#[pyfunction]
pub fn ldv2_blake3_256_hex(bytes: &[u8]) -> String {
    hex_hash32(&blake3_256(bytes))
}

fn extract_zone_value(
    physical_type_id: u16,
    value: &Bound<'_, PyAny>,
) -> PyResult<Option<ZoneValue>> {
    if value.is_none() {
        return Ok(None);
    }
    let is_py_int = value.is_instance_of::<pyo3::types::PyInt>();
    match physical_type_id {
        crate::ldv2::format::TYPE_BOOL
        | TYPE_I8
        | TYPE_I16
        | TYPE_I32
        | TYPE_I64
        | crate::ldv2::format::TYPE_TIMESTAMP_US
        | TYPE_TIMESTAMP_NS => {
            if let Ok(v) = value.extract::<i64>() {
                return Ok(Some(ZoneValue::I64(v)));
            }
            if let Ok(v) = value.extract::<u64>() {
                return Ok(Some(ZoneValue::U64(v)));
            }
            if is_py_int {
                return Ok(None);
            }
            Ok(Some(ZoneValue::F64(value.extract::<f64>()?)))
        }
        TYPE_U8 | TYPE_U16 | TYPE_U32 | TYPE_U64 => {
            if let Ok(v) = value.extract::<u64>() {
                return Ok(Some(ZoneValue::U64(v)));
            }
            if let Ok(v) = value.extract::<i64>() {
                return Ok(Some(ZoneValue::I64(v)));
            }
            if is_py_int {
                return Ok(None);
            }
            Ok(Some(ZoneValue::F64(value.extract::<f64>()?)))
        }
        _ => {
            // Check exact integer extraction BEFORE f64 on float columns so >2^53 Python/NumPy
            // ints hit `codecs.rs`'s `ZoneValue::I64`/`U64` precision guard instead of silently
            // rounding via PyO3's `PyInt -> f64` coercion!
            if let Ok(v) = value.extract::<i64>() {
                return Ok(Some(ZoneValue::I64(v)));
            }
            if let Ok(v) = value.extract::<u64>() {
                return Ok(Some(ZoneValue::U64(v)));
            }
            if is_py_int {
                // Out-of-i64/u64 Python int (e.g. -(1<<63)-1 or (1<<64)+1): never round to f64.
                return Ok(None);
            }
            Ok(Some(ZoneValue::F64(value.extract::<f64>()?)))
        }
    }
}

#[pyfunction]
pub fn ldv2_zone_map_can_prune(
    physical_type_id: u16,
    zm_flags: u16,
    min_bytes: &[u8],
    max_bytes: &[u8],
    op: &str,
    value: &Bound<'_, PyAny>,
    negated: bool,
) -> PyResult<bool> {
    if min_bytes.len() != 8 || max_bytes.len() != 8 {
        return Err(PyValueError::new_err("min/max must be 8 bytes"));
    }
    let mut col_flags = COL_FLAG_HAS_ZONE_MAP;
    if (zm_flags & 1) != 0 {
        col_flags |= COL_FLAG_ZONE_HAS_NULLS;
    }
    if (zm_flags & 2) != 0 {
        col_flags |= COL_FLAG_ZONE_ALL_NULL;
    }
    if (zm_flags & 4) != 0 {
        col_flags |= COL_FLAG_ZONE_HAS_NAN;
    }
    let stats = ZoneMapStats {
        flags: col_flags,
        min: min_bytes.try_into().unwrap(),
        max: max_bytes.try_into().unwrap(),
    };
    let pred = if matches!(op, "is_null" | "is_not_null" | "is_nan") {
        match (op, negated) {
            ("is_null", false) | ("is_not_null", true) => ZonePredicate::IsNull,
            ("is_not_null", false) | ("is_null", true) => ZonePredicate::IsNotNull,
            ("is_nan", false) => ZonePredicate::IsNan,
            ("is_nan", true) => return Ok(false),
            _ => unreachable!(),
        }
    } else {
        let Some(zval) = extract_zone_value(physical_type_id, value)? else {
            // Conservatively decline pruning for None on comparison ops or arbitrary-precision ints.
            return Ok(false);
        };
        if negated {
            let inner = match op {
                "eq" | "==" => SimpleZoneOp::Eq(zval),
                "ne" | "!=" => SimpleZoneOp::Ne(zval),
                "lt" | "<" => SimpleZoneOp::Lt(zval),
                "le" | "<=" => SimpleZoneOp::Le(zval),
                "gt" | ">" => SimpleZoneOp::Gt(zval),
                "ge" | ">=" => SimpleZoneOp::Ge(zval),
                _ => return Err(PyValueError::new_err(format!("unknown predicate op: {op}"))),
            };
            ZonePredicate::Not(inner)
        } else {
            match op {
                "eq" | "==" => ZonePredicate::Eq(zval),
                "ne" | "!=" => ZonePredicate::Ne(zval),
                "lt" | "<" => ZonePredicate::Lt(zval),
                "le" | "<=" => ZonePredicate::Le(zval),
                "gt" | ">" => ZonePredicate::Gt(zval),
                "ge" | ">=" => ZonePredicate::Ge(zval),
                _ => return Err(PyValueError::new_err(format!("unknown predicate op: {op}"))),
            }
        }
    };
    Ok(zone_map_can_prune(physical_type_id, &stats, pred))
}

#[pyfunction]
#[pyo3(signature = (paths, max_concurrency=64))]
pub fn ldv2_find_non_jpeg_indices(
    py: Python<'_>,
    paths: Vec<String>,
    max_concurrency: usize,
) -> PyResult<Vec<usize>> {
    let threads = max_concurrency.max(1);
    py.detach(move || -> Ldv2Result<Vec<usize>> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| Ldv2Error::Io(format!("rayon pool init failed: {e}")))?;
        pool.install(|| {
            let mut bad: Vec<usize> = paths
                .par_iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    use std::io::Read;
                    let mut hdr = [0u8; 2];
                    match std::fs::File::open(p).and_then(|mut f| f.read_exact(&mut hdr)) {
                        Ok(()) if hdr[0] == 0xFF && hdr[1] == 0xD8 => None,
                        _ => Some(i),
                    }
                })
                .collect();
            bad.sort_unstable();
            Ok(bad)
        })
    })
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (paths, labels, repo_root, target_shard_bytes=67_108_864, max_concurrency=48, key_id=None, dek=None, enable_stripe_crcs=true, overrides=None, sync_files=false))]
#[allow(clippy::too_many_arguments)]
pub fn ldv2_ingest_image_files(
    py: Python<'_>,
    paths: Vec<String>,
    labels: Vec<i32>,
    repo_root: &str,
    target_shard_bytes: u64,
    max_concurrency: usize,
    key_id: Option<u32>,
    dek: Option<Vec<u8>>,
    enable_stripe_crcs: bool,
    overrides: Option<HashMap<usize, Vec<u8>>>,
    sync_files: bool,
) -> PyResult<String> {
    if paths.len() != labels.len() {
        return Err(PyValueError::new_err(
            "paths and labels must have equal length",
        ));
    }
    if paths.is_empty() {
        return Ok("[]".to_string());
    }
    let encryption = match (key_id, dek) {
        (Some(kid), Some(raw)) => {
            let raw = Zeroizing::new(raw);
            if raw.len() != 32 {
                return Err(PyValueError::new_err("DEK must be exactly 32 bytes"));
            }
            let mut arr = Zeroizing::new([0u8; 32]);
            arr.copy_from_slice(&raw);
            Some((kid, arr))
        }
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "key_id and dek must either both be set or both be None",
            ))
        }
    };
    let chunks_root = Path::new(repo_root).join("chunks");
    check_local_fs_safety(Path::new(repo_root), false).map_err(to_py_err)?;
    check_not_fuse(&chunks_root).map_err(to_py_err)?;
    let target = target_shard_bytes.max(1024 * 1024);
    let threads = max_concurrency.max(1);
    let overrides_map = overrides.unwrap_or_default();

    let entries: Vec<PyBaseChunkDirEntryJson> = py
        .detach(move || -> Ldv2Result<Vec<PyBaseChunkDirEntryJson>> {
            std::fs::create_dir_all(&chunks_root)?;
            for b in 0u16..256 {
                std::fs::create_dir_all(chunks_root.join(format!("{b:02x}")))?;
            }
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|e| Ldv2Error::Io(format!("rayon pool init failed: {e}")))?;

            // Phase 1: Parallel stat to size shards cleanly (~0.5s for 1.28M files on NVMe).
            let sizes: Vec<u64> = pool.install(|| {
                paths
                    .par_iter()
                    .enumerate()
                    .map(|(i, p)| {
                        if let Some(ov) = overrides_map.get(&i) {
                            Ok(ov.len() as u64)
                        } else {
                            std::fs::metadata(p)
                                .map(|m| m.len())
                                .map_err(Ldv2Error::from)
                        }
                    })
                    .collect::<Ldv2Result<Vec<u64>>>()
            })?;

            // Partition into contiguous shard ranges ~target_shard_bytes each.
            let mut ranges: Vec<(usize, usize, usize)> = Vec::new();
            let mut start = 0usize;
            let mut acc: u64 = 0;
            for (i, &sz) in sizes.iter().enumerate() {
                if i > start && acc.saturating_add(sz) > target {
                    ranges.push((start, i, acc as usize));
                    start = i;
                    acc = 0;
                }
                acc = acc.saturating_add(sz);
            }
            if start < paths.len() {
                ranges.push((start, paths.len(), acc as usize));
            }

            // Phase 2: Bounded-concurrency parallel shard build & atomic flush (RSS capped!).
            pool.install(|| {
                ranges
                    .into_par_iter()
                    .map(|(s, e, est_bytes)| -> Ldv2Result<PyBaseChunkDirEntryJson> {
                        use std::io::Read;
                        let n = e - s;
                        let mut offsets = Vec::with_capacity(n + 1);
                        offsets.push(0u64);
                        let mut img_data = Vec::with_capacity(est_bytes.saturating_add(4096));
                        let mut lbl_bytes = Vec::with_capacity(n * 4);
                        for idx in s..e {
                            if let Some(ov) = overrides_map.get(&idx) {
                                img_data.extend_from_slice(ov);
                            } else {
                                let mut f = std::fs::File::open(&paths[idx])?;
                                f.read_to_end(&mut img_data)?;
                            }
                            offsets.push(img_data.len() as u64);
                            lbl_bytes.extend_from_slice(&labels[idx].to_le_bytes());
                        }
                        let chunk_uuid = generate_uuid_v4()?;
                        let uuid_hex = uuid_to_hex(&chunk_uuid);
                        let shard_path = chunks_root
                            .join(&uuid_hex[0..2])
                            .join(format!("{uuid_hex}.ld2"));
                        let cols = vec![
                            ColumnInput {
                                column_id: 0,
                                name: "image".to_string(),
                                payload: ColumnPayload::VarLen {
                                    is_utf8: false,
                                    offsets,
                                    data: img_data,
                                },
                                validity: None,
                                codec_id: CODEC_NONE,
                                codec_param: 0,
                                explicit_group_id: None,
                                force_standalone: false,
                                align_4k: false,
                            },
                            ColumnInput {
                                column_id: 1,
                                name: "label".to_string(),
                                payload: ColumnPayload::Scalar {
                                    logical_type_id: TYPE_I32,
                                    data: lbl_bytes,
                                },
                                validity: None,
                                codec_id: CODEC_NONE,
                                codec_param: 0,
                                explicit_group_id: None,
                                force_standalone: false,
                                align_4k: false,
                            },
                        ];
                        let mut opts = ChunkWriteOptions::default();
                        opts.chunk_uuid = Some(chunk_uuid);
                        opts.file_kind = FILE_KIND_BASE_CHUNK;
                        opts.align_4k = false;
                        opts.enable_stripe_crcs = enable_stripe_crcs;
                        opts.encryption = encryption.as_ref().map(|(kid, z)| (*kid, **z));
                        opts.sync_file = sync_files;
                        let written = write_chunk_to_file(&shard_path, n as u32, cols, &opts)?;
                        let dir_entry = build_base_chunk_dir_entry(&written)?;
                        let mut ej = PyBaseChunkDirEntryJson::from(&dir_entry);
                        let gl = extract_group_layouts_from_written(&written);
                        if !gl.is_empty() {
                            ej.group_layouts = Some(gl);
                        }
                        Ok(ej)
                    })
                    .collect::<Ldv2Result<Vec<PyBaseChunkDirEntryJson>>>()
            })
        })
        .map_err(to_py_err)?;

    serde_json::to_string(&entries).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyclass(frozen, name = "Ldv2Prefetcher", module = "litdata._litdata_rs")]
pub struct PyLdv2Prefetcher {
    inner: Ldv2Prefetcher,
}

#[pymethods]
impl PyLdv2Prefetcher {
    #[new]
    #[pyo3(signature = (store, max_inflight=3, dek_map=None, require_encryption=false))]
    pub fn new(
        store: &PyLdv2Store,
        max_inflight: usize,
        dek_map: Option<&Bound<'_, PyDict>>,
        require_encryption: bool,
    ) -> PyResult<Self> {
        let key_ring = parse_key_ring(dek_map)?.map(Arc::new);
        Ok(Self {
            inner: Ldv2Prefetcher::new(
                Arc::clone(&store.inner),
                key_ring,
                require_encryption,
                max_inflight,
            ),
        })
    }

    pub fn schedule(&self, key: usize, rel_path: String, cache_key: String) -> PyResult<bool> {
        self.inner
            .schedule(key, rel_path, cache_key)
            .map_err(to_py_err)
    }

    pub fn take_reader(&self, py: Python<'_>, key: usize) -> PyResult<Option<PyChunkReaderV2>> {
        let reader = py
            .detach(|| self.inner.take_reader(key))
            .map_err(to_py_err)?;
        Ok(reader.map(|inner| PyChunkReaderV2 { inner }))
    }

    pub fn open_now(
        &self,
        py: Python<'_>,
        rel_path: String,
        cache_key: String,
    ) -> PyResult<PyChunkReaderV2> {
        let inner = py
            .detach(|| self.inner.open_now(&rel_path, &cache_key))
            .map_err(to_py_err)?;
        Ok(PyChunkReaderV2 { inner })
    }

    pub fn cancel_all(&self) {
        self.inner.cancel_all();
    }
}

#[pyfunction]
pub fn ldv2_crc32c(data: &[u8]) -> u32 {
    crc32c::crc32c(data)
}

#[pyfunction]
#[pyo3(signature = (base_reader, base_col_id, sparse_reader, sparse_col_id, row_indices=None, fast_py=true))]
pub fn ldv2_read_column_with_sparse_overlay(
    py: Python<'_>,
    base_reader: &PyChunkReaderV2,
    base_col_id: u32,
    sparse_reader: &PyChunkReaderV2,
    sparse_col_id: u32,
    row_indices: Option<&Bound<'_, PyAny>>,
    fast_py: bool,
) -> PyResult<Py<PyAny>> {
    let rows_opt = match row_indices {
        Some(obj) => Some(extract_row_indices_u32(obj)?),
        None => None,
    };
    let br = Arc::clone(&base_reader.inner);
    let sr = Arc::clone(&sparse_reader.inner);
    let col = py
        .detach(move || {
            crate::ldv2::crud::ops::take_merged_sparse_overlay(
                &br,
                base_col_id,
                &sr,
                sparse_col_id,
                rows_opt.as_deref(),
            )
        })
        .map_err(to_py_err)?;
    decoded_column_to_py_ex(py, col, fast_py)
}

#[pyfunction]
#[pyo3(signature = (store, plan_json, dek_map=None, require_encryption=false))]
pub fn ldv2_crud_overlay_update(
    py: Python<'_>,
    store: &PyLdv2Store,
    plan_json: &str,
    dek_map: Option<&Bound<'_, PyDict>>,
    require_encryption: bool,
) -> PyResult<String> {
    let kr = parse_key_ring(dek_map)?;
    let st = Arc::clone(&store.inner);
    let owned_json = plan_json.to_owned();
    py.detach(move || {
        let plan: crate::ldv2::crud::engine::OverlayUpdatePlan = serde_json::from_str(&owned_json)
            .map_err(|e| {
                Ldv2Error::InvalidArgument(format!("invalid OverlayUpdatePlan JSON: {e}"))
            })?;
        let res = crate::ldv2::crud::engine::execute_overlay_update(
            &st,
            plan,
            kr.as_ref(),
            require_encryption,
        )?;
        serde_json::to_string(&res).map_err(|e| Ldv2Error::InvalidFormat(e.to_string()))
    })
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (store, plan_json, dek_map=None, require_encryption=false))]
pub fn ldv2_crud_delete_dv(
    py: Python<'_>,
    store: &PyLdv2Store,
    plan_json: &str,
    dek_map: Option<&Bound<'_, PyDict>>,
    require_encryption: bool,
) -> PyResult<String> {
    let kr = parse_key_ring(dek_map)?;
    let st = Arc::clone(&store.inner);
    let owned_json = plan_json.to_owned();
    py.detach(move || {
        let plan: crate::ldv2::crud::engine::DeleteDvPlan = serde_json::from_str(&owned_json)
            .map_err(|e| Ldv2Error::InvalidArgument(format!("invalid DeleteDvPlan JSON: {e}")))?;
        let res = crate::ldv2::crud::engine::execute_delete_dv(
            &st,
            plan,
            kr.as_ref(),
            require_encryption,
        )?;
        serde_json::to_string(&res).map_err(|e| Ldv2Error::InvalidFormat(e.to_string()))
    })
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (store, plan_json, dek_map=None, require_encryption=false))]
pub fn ldv2_crud_transform_chunks(
    py: Python<'_>,
    store: &PyLdv2Store,
    plan_json: &str,
    dek_map: Option<&Bound<'_, PyDict>>,
    require_encryption: bool,
) -> PyResult<String> {
    let kr = parse_key_ring(dek_map)?;
    let st = Arc::clone(&store.inner);
    let owned_json = plan_json.to_owned();
    py.detach(move || {
        let plan: crate::ldv2::crud::engine::TransformPlan = serde_json::from_str(&owned_json)
            .map_err(|e| Ldv2Error::InvalidArgument(format!("invalid TransformPlan JSON: {e}")))?;
        let res = crate::ldv2::crud::engine::execute_transform_chunks(
            &st,
            plan,
            kr.as_ref(),
            require_encryption,
        )?;
        serde_json::to_string(&res).map_err(|e| Ldv2Error::InvalidFormat(e.to_string()))
    })
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (store, plan_json, dek_map=None, require_encryption=false))]
pub fn ldv2_crud_find_keys(
    py: Python<'_>,
    store: &PyLdv2Store,
    plan_json: &str,
    dek_map: Option<&Bound<'_, PyDict>>,
    require_encryption: bool,
) -> PyResult<String> {
    let kr = parse_key_ring(dek_map)?;
    let st = Arc::clone(&store.inner);
    let owned_json = plan_json.to_owned();
    py.detach(move || {
        let plan: crate::ldv2::crud::engine::FindKeysPlan = serde_json::from_str(&owned_json)
            .map_err(|e| Ldv2Error::InvalidArgument(format!("invalid FindKeysPlan JSON: {e}")))?;
        let res = crate::ldv2::crud::engine::execute_find_keys(
            &st,
            plan,
            kr.as_ref(),
            require_encryption,
        )?;
        serde_json::to_string(&res).map_err(|e| Ldv2Error::InvalidFormat(e.to_string()))
    })
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (store, plan_json, dek_map=None, require_encryption=false))]
pub fn ldv2_crud_compact(
    py: Python<'_>,
    store: &PyLdv2Store,
    plan_json: &str,
    dek_map: Option<&Bound<'_, PyDict>>,
    require_encryption: bool,
) -> PyResult<String> {
    let kr = parse_key_ring(dek_map)?;
    let st = Arc::clone(&store.inner);
    let owned_json = plan_json.to_owned();
    py.detach(move || {
        let plan: crate::ldv2::crud::engine::CompactPlan = serde_json::from_str(&owned_json)
            .map_err(|e| Ldv2Error::InvalidArgument(format!("invalid CompactPlan JSON: {e}")))?;
        let res =
            crate::ldv2::crud::engine::execute_compact(&st, plan, kr.as_ref(), require_encryption)?;
        serde_json::to_string(&res).map_err(|e| Ldv2Error::InvalidFormat(e.to_string()))
    })
    .map_err(to_py_err)
}

fn u32_slice_to_owned_buf(vals: &[u32]) -> PyLdv2OwnedBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    PyLdv2OwnedBuffer::from_vec(bytes)
}

fn f32_slice_to_owned_buf(vals: &[f32]) -> PyLdv2OwnedBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    PyLdv2OwnedBuffer::from_vec(bytes)
}

struct LdsvChunkEntry {
    bitmap: RoaringBitmap,
    weights: Option<Vec<f32>>,
    weight_sum: f64,
}

type PyViewRowsAndWeights<'py> = Option<(
    Bound<'py, PyLdv2OwnedBuffer>,
    Option<Bound<'py, PyLdv2OwnedBuffer>>,
)>;

/// Native Rust RoaringBitmap wrapper for a decoded LDSV deletion or selection-view page
///. Avoids JSON round-trips and materializing giant Python sets of deleted rows!
#[pyclass(frozen, name = "Ldv2LdsvPage", module = "litdata._litdata_rs")]
pub struct PyLdv2LdsvPage {
    has_weights: bool,
    total_rows: u64,
    chunks: HashMap<[u8; 16], LdsvChunkEntry>,
}

#[pymethods]
impl PyLdv2LdsvPage {
    #[staticmethod]
    #[pyo3(signature = (bytes, base_chunk_rows=None))]
    pub fn decode(
        py: Python<'_>,
        bytes: &[u8],
        base_chunk_rows: Option<HashMap<String, u32>>,
    ) -> PyResult<Self> {
        let raw = bytes.to_vec();
        py.detach(move || -> Ldv2Result<Self> {
            let bmap = match base_chunk_rows {
                Some(m) => {
                    let mut out = HashMap::with_capacity(m.len());
                    for (k, v) in m {
                        out.insert(hex_to_uuid(&k)?, v);
                    }
                    Some(out)
                }
                None => None,
            };
            let page = decode_ldsv_page(&raw, bmap.as_ref())?;
            let has_weights =
                (page.header.flags & crate::ldv2::manifest::LDSV_FLAG_HAS_WEIGHTS) != 0;
            let mut total_rows = 0u64;
            let mut chunks = HashMap::with_capacity(page.chunks.len());
            for (c, wsum) in page.chunks.into_iter().zip(page.chunk_weight_sums) {
                total_rows += c.bitmap.len();
                chunks.insert(
                    c.chunk_uuid,
                    LdsvChunkEntry {
                        bitmap: c.bitmap,
                        weights: c.weights,
                        weight_sum: wsum,
                    },
                );
            }
            Ok(Self {
                has_weights,
                total_rows,
                chunks,
            })
        })
        .map_err(to_py_err)
    }

    #[getter]
    pub fn has_weights(&self) -> bool {
        self.has_weights
    }

    #[getter]
    pub fn total_rows(&self) -> u64 {
        self.total_rows
    }

    pub fn chunk_uuids(&self) -> Vec<String> {
        self.chunks.keys().map(uuid_to_hex).collect()
    }

    pub fn contains_chunk(&self, uuid_hex: &str) -> PyResult<bool> {
        let u = hex_to_uuid(uuid_hex).map_err(to_py_err)?;
        Ok(self.chunks.contains_key(&u))
    }

    pub fn chunk_count(&self, uuid_hex: &str) -> PyResult<u64> {
        let u = hex_to_uuid(uuid_hex).map_err(to_py_err)?;
        Ok(self.chunks.get(&u).map(|e| e.bitmap.len()).unwrap_or(0))
    }

    pub fn chunk_weight_sum(&self, uuid_hex: &str) -> PyResult<f64> {
        let u = hex_to_uuid(uuid_hex).map_err(to_py_err)?;
        Ok(self.chunks.get(&u).map(|e| e.weight_sum).unwrap_or(0.0))
    }

    /// Returns a zero-copy `Ldv2OwnedBuffer` of little-endian `uint32` rows present in the bitmap
    /// (for selection views or deleted rows), or `None` if absent/empty.
    pub fn chunk_bitmap_rows_u32<'py>(
        &self,
        py: Python<'py>,
        uuid_hex: &str,
    ) -> PyResult<Option<Bound<'py, PyLdv2OwnedBuffer>>> {
        let u = hex_to_uuid(uuid_hex).map_err(to_py_err)?;
        let Some(entry) = self.chunks.get(&u) else {
            return Ok(None);
        };
        if entry.bitmap.is_empty() {
            return Ok(None);
        }
        let rows: Vec<u32> = py.detach(|| entry.bitmap.iter().collect());
        Ok(Some(Bound::new(py, u32_slice_to_owned_buf(&rows))?))
    }

    /// Returns `(rows_u32_buf, weights_f32_buf_or_None)` for a selection-view chunk, or `None`.
    pub fn chunk_view_rows_and_weights<'py>(
        &self,
        py: Python<'py>,
        uuid_hex: &str,
    ) -> PyResult<PyViewRowsAndWeights<'py>> {
        let u = hex_to_uuid(uuid_hex).map_err(to_py_err)?;
        let Some(entry) = self.chunks.get(&u) else {
            return Ok(None);
        };
        if entry.bitmap.is_empty() {
            return Ok(None);
        }
        let rows: Vec<u32> = py.detach(|| entry.bitmap.iter().collect());
        let rbuf = Bound::new(py, u32_slice_to_owned_buf(&rows))?;
        let wbuf = match &entry.weights {
            Some(ws) => Some(Bound::new(py, f32_slice_to_owned_buf(ws))?),
            None => None,
        };
        Ok(Some((rbuf, wbuf)))
    }

    /// For a deletion-vector page: returns `None` if NO rows are deleted (all `0..num_rows`
    /// survive), else a zero-copy `Ldv2OwnedBuffer` of surviving physical `uint32` row IDs.
    pub fn chunk_surviving_rows_u32<'py>(
        &self,
        py: Python<'py>,
        uuid_hex: &str,
        num_rows: u32,
    ) -> PyResult<Option<Bound<'py, PyLdv2OwnedBuffer>>> {
        let u = hex_to_uuid(uuid_hex).map_err(to_py_err)?;
        let Some(entry) = self.chunks.get(&u) else {
            return Ok(None);
        };
        let bm = &entry.bitmap;
        if bm.is_empty() {
            return Ok(None);
        }
        let live_cap = (num_rows as u64).saturating_sub(bm.len()) as usize;
        let rows: Vec<u32> = py.detach(|| {
            let mut out = Vec::with_capacity(live_cap);
            let mut cursor = 0u32;
            for d in bm.iter() {
                if d >= num_rows {
                    break;
                }
                if cursor < d {
                    out.extend(cursor..d);
                }
                cursor = d.saturating_add(1);
            }
            if cursor < num_rows {
                out.extend(cursor..num_rows);
            }
            out
        });
        Ok(Some(Bound::new(py, u32_slice_to_owned_buf(&rows))?))
    }

    /// Maps logical live row indices (`0..live_rows`) directly to physical row IDs via
    /// O(log N) `RoaringBitmap::rank` binary search — without materializing all surviving rows!
    pub fn select_surviving_indices<'py>(
        &self,
        py: Python<'py>,
        uuid_hex: &str,
        num_rows: u32,
        logical_indices: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyLdv2OwnedBuffer>> {
        let u = hex_to_uuid(uuid_hex).map_err(to_py_err)?;
        let idxs = extract_row_indices_u32(logical_indices)?;
        let Some(entry) = self.chunks.get(&u) else {
            for &li in &idxs {
                if li >= num_rows {
                    return Err(PyValueError::new_err(format!(
                        "logical index {li} out of range for {num_rows} rows"
                    )));
                }
            }
            return Bound::new(py, u32_slice_to_owned_buf(&idxs));
        };
        let bm = &entry.bitmap;
        if bm.is_empty() {
            for &li in &idxs {
                if li >= num_rows {
                    return Err(PyValueError::new_err(format!(
                        "logical index {li} out of range for {num_rows} rows"
                    )));
                }
            }
            return Bound::new(py, u32_slice_to_owned_buf(&idxs));
        }
        let deleted_in_range = if num_rows == 0 {
            0
        } else {
            bm.rank(num_rows - 1)
        };
        let live_total = (num_rows as u64).saturating_sub(deleted_in_range);
        let mapped: Vec<u32> = py
            .detach(|| -> Ldv2Result<Vec<u32>> {
                if idxs.len() * 16 >= num_rows as usize {
                    // Dense selection: linear scan + index.
                    let mut live = Vec::with_capacity(live_total as usize);
                    let mut cursor = 0u32;
                    for d in bm.iter() {
                        if d >= num_rows {
                            break;
                        }
                        if cursor < d {
                            live.extend(cursor..d);
                        }
                        cursor = d.saturating_add(1);
                    }
                    if cursor < num_rows {
                        live.extend(cursor..num_rows);
                    }
                    let mut out = Vec::with_capacity(idxs.len());
                    for &li in &idxs {
                        let Some(&phys) = live.get(li as usize) else {
                            return Err(Ldv2Error::InvalidArgument(format!(
                                "logical index {li} out of range for {live_total} live rows"
                            )));
                        };
                        out.push(phys);
                    }
                    Ok(out)
                } else {
                    // Sparse selection: O(log N) binary search via RoaringBitmap::rank!
                    // For any phys in 0..num_rows, surviving_up_to(phys) = (phys + 1) - bm.rank(phys).
                    // We find smallest phys such that surviving_up_to(phys) >= li + 1.
                    let mut out = Vec::with_capacity(idxs.len());
                    for &li in &idxs {
                        if (li as u64) >= live_total {
                            return Err(Ldv2Error::InvalidArgument(format!(
                                "logical index {li} out of range for {live_total} live rows"
                            )));
                        }
                        let target = (li as u64) + 1;
                        let mut lo: u32 = li;
                        let mut hi: u32 = num_rows - 1;
                        while lo < hi {
                            let mid = lo + (hi - lo) / 2;
                            let surv = (mid as u64 + 1) - bm.rank(mid);
                            if surv < target {
                                lo = mid + 1;
                            } else {
                                hi = mid;
                            }
                        }
                        out.push(lo);
                    }
                    Ok(out)
                }
            })
            .map_err(to_py_err)?;
        Bound::new(py, u32_slice_to_owned_buf(&mapped))
    }
}

pub fn register_ldv2_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "Ldv2CasConflictError",
        m.py().get_type::<Ldv2CasConflictError>(),
    )?;
    m.add_class::<PyLdv2BufferSlice>()?;
    m.add_class::<PyLdv2OwnedBuffer>()?;
    m.add_class::<PyLdv2DlpackView>()?;
    m.add_class::<PyChunkReaderV2>()?;
    m.add_class::<PyLdv2Store>()?;
    m.add_class::<PyLdv2Prefetcher>()?;
    m.add_class::<PyLdv2LdsvPage>()?;
    m.add_function(wrap_pyfunction!(ldv2_write_chunk, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_write_chunk_file, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_find_non_jpeg_indices, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_ingest_image_files, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_encode_ldsm, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_decode_ldsm, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_encode_base_dir_page, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_encode_sidecar_dir_page, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_decode_dir_page, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_encode_ldsv_page, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_decode_ldsv_page, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_plan_ranges, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_compute_chunks_per_page, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_blake3_256_hex, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_crc32c, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_zone_map_can_prune, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_read_column_with_sparse_overlay, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_crud_overlay_update, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_crud_delete_dv, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_crud_transform_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_crud_find_keys, m)?)?;
    m.add_function(wrap_pyfunction!(ldv2_crud_compact, m)?)?;
    Ok(())
}
