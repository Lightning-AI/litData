//! Native Rust LDV2 CRUD Engine (Xet-style Sparse/Dense Column Overlays,
//! Iceberg/Lance-style Roaring Deletion Vectors, Parallel Fused CoW Transactions,
//! Parallel Key Scanning, and Parallel Zero-Copy Compaction).

pub mod engine;
pub mod ops;

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::ldv2::format::{
    hex_to_uuid, primitive_byte_width, uuid_to_hex, Ldv2Error, Ldv2Result, ENC_PACKED_GROUP_MEMBER,
    FORMAT_MAJOR, TYPE_FIXED_TENSOR,
};
use crate::ldv2::ldv2_rayon_pool;
use crate::ldv2::manifest::{
    hex_hash32, BaseChunkDirEntry, DirSpanEntry, SidecarChunkDirEntry, ZoneMapEntry,
};
use crate::ldv2::writer::WrittenChunk;

pub type GroupLayoutsMap = HashMap<u32, Vec<(u32, u32, u16, u32)>>;

/// Extracts per-group member layouts from a `WrittenChunk` for `LDSM.schema.group_layouts_json`.
pub fn extract_group_layouts(written: &WrittenChunk) -> GroupLayoutsMap {
    let mut out: GroupLayoutsMap = HashMap::new();
    for c in &written.columns {
        if c.encoding_id == ENC_PACKED_GROUP_MEMBER {
            let phys = if c.logical_type_id == TYPE_FIXED_TENSOR {
                c.elem_dtype_id
            } else {
                c.logical_type_id
            };
            let bw = if c.logical_type_id == TYPE_FIXED_TENSOR {
                if written.header.num_rows > 0 && c.uncompressed_bytes > 0 {
                    (c.uncompressed_bytes / (written.header.num_rows as u64)) as u32
                } else {
                    0
                }
            } else {
                primitive_byte_width(c.logical_type_id).unwrap_or(0) as u32
            };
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

/// Fork-safe lock-free cached bounded Rayon pools keyed by `(pid, threads)`.
/// Ensures `max_workers=Some(1)` NEVER falls through to Rayon's non-fork-safe global pool
/// (which would spawn `num_cpus` threads and deadlock after `os.fork()`) AND avoids
/// holding any `Mutex` that could deadlock a forked child.
fn bounded_crud_pool(threads: usize) -> Ldv2Result<&'static rayon::ThreadPool> {
    use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
    const MAX_SLOTS: usize = 64;
    static SLOT_PIDS: [AtomicU32; MAX_SLOTS] = [const { AtomicU32::new(0) }; MAX_SLOTS];
    static SLOT_PTRS: [AtomicPtr<rayon::ThreadPool>; MAX_SLOTS] =
        [const { AtomicPtr::new(std::ptr::null_mut()) }; MAX_SLOTS];
    static SLOT_INIT_OWNERS: [AtomicU32; MAX_SLOTS] = [const { AtomicU32::new(0) }; MAX_SLOTS];

    let clamped = threads.clamp(1, MAX_SLOTS);
    let idx = clamped - 1;
    let pid = std::process::id();
    loop {
        if SLOT_PIDS[idx].load(Ordering::Acquire) == pid {
            let ptr = SLOT_PTRS[idx].load(Ordering::Acquire);
            if !ptr.is_null() {
                // SAFETY: `SLOT_PTRS[idx]` is published via `Box::into_raw` before `SLOT_PIDS[idx]`
                // (Release) and intentionally never freed.
                return Ok(unsafe { &*ptr });
            }
        }
        let owner = SLOT_INIT_OWNERS[idx].load(Ordering::Acquire);
        if owner == pid {
            std::thread::yield_now();
            continue;
        }
        if SLOT_INIT_OWNERS[idx]
            .compare_exchange(owner, pid, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            std::thread::yield_now();
            continue;
        }
        if SLOT_PIDS[idx].load(Ordering::Acquire) == pid {
            let ptr = SLOT_PTRS[idx].load(Ordering::Acquire);
            let _ = SLOT_INIT_OWNERS[idx].compare_exchange(
                pid,
                0,
                Ordering::Release,
                Ordering::Relaxed,
            );
            if !ptr.is_null() {
                // SAFETY: see above.
                return Ok(unsafe { &*ptr });
            }
            continue;
        }
        let built = match rayon::ThreadPoolBuilder::new()
            .num_threads(clamped)
            .thread_name(move |i| format!("ldv2-crud-{clamped}-{i}"))
            .build()
        {
            Ok(p) => p,
            Err(e) => {
                let _ = SLOT_INIT_OWNERS[idx].compare_exchange(
                    pid,
                    0,
                    Ordering::Release,
                    Ordering::Relaxed,
                );
                return Err(Ldv2Error::Io(format!("crud rayon pool init failed: {e}")));
            }
        };
        let leaked: *mut rayon::ThreadPool = Box::into_raw(Box::new(built));
        SLOT_PTRS[idx].store(leaked, Ordering::Release);
        SLOT_PIDS[idx].store(pid, Ordering::Release);
        let _ =
            SLOT_INIT_OWNERS[idx].compare_exchange(pid, 0, Ordering::Release, Ordering::Relaxed);
        // SAFETY: `leaked` was allocated via `Box::into_raw` and is intentionally never freed.
        return Ok(unsafe { &*leaked });
    }
}

/// Runs `f` on `ldv2_rayon_pool()` (or a cached fork-safe bounded pool when `max_workers` is explicit).
pub(crate) fn run_in_pool<R: Send>(
    max_workers: Option<usize>,
    f: impl FnOnce() -> R + Send,
) -> Ldv2Result<R> {
    if rayon::current_thread_index().is_some() {
        return Ok(f());
    }
    let default_pool = ldv2_rayon_pool();
    match max_workers {
        Some(n) if n >= 1 => {
            let clamped = n.clamp(1, 64);
            if clamped >= default_pool.current_num_threads() {
                Ok(default_pool.install(f))
            } else {
                let pool = bounded_crud_pool(clamped)?;
                Ok(pool.install(f))
            }
        }
        _ => Ok(default_pool.install(f)),
    }
}

/// JSON-compatible BaseChunkDirEntry matching `PyBaseChunkDirEntryJson`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrudBaseDirEntryJson {
    pub chunk_uuid_hex: String,
    pub footer_auth_or_blake3_hex: String,
    pub schema_fingerprint: u64,
    pub chunk_bytes: u64,
    pub footer_off: u64,
    pub num_rows: u32,
    pub key_id: u32,
    pub footer_len: u32,
    pub footer_crc32c: u32,
    pub format_major: u16,
    pub file_flags: u16,
    pub spans: Vec<DirSpanEntry>,
    pub zone_maps: Vec<ZoneMapEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_layouts: Option<GroupLayoutsMap>,
}

impl CrudBaseDirEntryJson {
    pub fn from_written(e: &BaseChunkDirEntry, written: &WrittenChunk) -> Self {
        let gl = extract_group_layouts(written);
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
            format_major: if e.header.format_major == 0 {
                FORMAT_MAJOR
            } else {
                e.header.format_major
            },
            file_flags: e.header.file_flags,
            spans: e.spans.clone(),
            zone_maps: e.zone_maps.clone(),
            group_layouts: if gl.is_empty() { None } else { Some(gl) },
        }
    }
}

/// JSON-compatible SidecarChunkDirEntry matching `PySidecarChunkDirEntryJson`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrudSidecarDirEntryJson {
    pub sidecar_uuid_hex: String,
    pub base_chunk_uuid_hex: String,
    pub footer_auth_or_blake3_hex: String,
    pub schema_fingerprint: u64,
    pub chunk_bytes: u64,
    pub footer_off: u64,
    pub num_rows: u32,
    pub key_id: u32,
    pub footer_len: u32,
    pub footer_crc32c: u32,
    pub format_major: u16,
    pub file_flags: u16,
    pub spans: Vec<DirSpanEntry>,
    pub zone_maps: Vec<ZoneMapEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_layouts: Option<GroupLayoutsMap>,
}

impl CrudSidecarDirEntryJson {
    pub fn from_written(e: &SidecarChunkDirEntry, written: &WrittenChunk) -> Self {
        let gl = extract_group_layouts(written);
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
            format_major: if e.header.format_major == 0 {
                FORMAT_MAJOR
            } else {
                e.header.format_major
            },
            file_flags: e.header.file_flags,
            spans: e.spans.clone(),
            zone_maps: e.zone_maps.clone(),
            group_layouts: if gl.is_empty() { None } else { Some(gl) },
        }
    }
}

mod serde_bytes_or_b64 {
    use serde::de::{self, SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;

    const B64_ENC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    fn encode_b64(input: &[u8]) -> String {
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        let mut i = 0;
        while i + 3 <= input.len() {
            let n =
                ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
            out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
            out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
            out.push(B64_ENC[((n >> 6) & 63) as usize] as char);
            out.push(B64_ENC[(n & 63) as usize] as char);
            i += 3;
        }
        let rem = input.len() - i;
        if rem == 1 {
            let n = (input[i] as u32) << 16;
            out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
            out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
            out.push('=');
            out.push('=');
        } else if rem == 2 {
            let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
            out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
            out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
            out.push(B64_ENC[((n >> 6) & 63) as usize] as char);
            out.push('=');
        }
        out
    }

    #[inline]
    fn b64_val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    fn decode_b64(s: &str) -> Result<Vec<u8>, &'static str> {
        let b = s.as_bytes();
        if !b.len().is_multiple_of(4) {
            return Err("invalid base64 length");
        }
        let mut out = Vec::with_capacity((b.len() / 4) * 3);
        let mut i = 0;
        while i < b.len() {
            let c0 = b64_val(b[i]).ok_or("invalid base64 char")?;
            let c1 = b64_val(b[i + 1]).ok_or("invalid base64 char")?;
            let p2 = b[i + 2] == b'=';
            let p3 = b[i + 3] == b'=';
            if p2 && !p3 {
                return Err("invalid base64 padding");
            }
            if (p2 || p3) && i + 4 != b.len() {
                return Err("base64 padding before end");
            }
            out.push((c0 << 2) | (c1 >> 4));
            if !p2 {
                let c2 = b64_val(b[i + 2]).ok_or("invalid base64 char")?;
                out.push((c1 << 4) | (c2 >> 2));
                if !p3 {
                    let c3 = b64_val(b[i + 3]).ok_or("invalid base64 char")?;
                    out.push((c2 << 6) | c3);
                }
            }
            i += 4;
        }
        Ok(out)
    }

    pub fn serialize<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&encode_b64(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        struct BytesOrB64Visitor;
        impl<'de> Visitor<'de> for BytesOrB64Visitor {
            type Value = Vec<u8>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a base64 string or byte array")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Vec<u8>, E> {
                decode_b64(v).map_err(E::custom)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<u8>, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(b) = seq.next_element::<u8>()? {
                    out.push(b);
                }
                Ok(out)
            }
        }
        d.deserialize_any(BytesOrB64Visitor)
    }
}

/// Typed scalar / cell value passed from Python into Rust CRUD predicates & patches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "val")]
pub enum ScalarValue {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Utf8(String),
    #[serde(with = "serde_bytes_or_b64")]
    Binary(Vec<u8>),
    #[serde(with = "serde_bytes_or_b64")]
    RawFixed(Vec<u8>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Declarative predicate AST compiled from Python `ColumnExpr` for GIL-free Rust evaluation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
pub enum CrudPred {
    AlwaysTrue,
    AlwaysFalse,
    And {
        left: Box<CrudPred>,
        right: Box<CrudPred>,
    },
    Or {
        left: Box<CrudPred>,
        right: Box<CrudPred>,
    },
    Not {
        inner: Box<CrudPred>,
    },
    Cmp {
        col: String,
        cmp: CmpOp,
        val: ScalarValue,
    },
    CmpCols {
        left: String,
        cmp: CmpOp,
        right: String,
    },
    IsIn {
        col: String,
        vals: Vec<ScalarValue>,
    },
    IsNull {
        col: String,
    },
    IsNotNull {
        col: String,
    },
}

impl CrudPred {
    pub fn referenced_columns(&self, out: &mut Vec<String>) {
        match self {
            Self::AlwaysTrue | Self::AlwaysFalse => {}
            Self::And { left, right } | Self::Or { left, right } => {
                left.referenced_columns(out);
                right.referenced_columns(out);
            }
            Self::Not { inner } => inner.referenced_columns(out),
            Self::Cmp { col, .. }
            | Self::IsIn { col, .. }
            | Self::IsNull { col }
            | Self::IsNotNull { col } => {
                if !out.contains(col) {
                    out.push(col.clone());
                }
            }
            Self::CmpCols { left, right, .. } => {
                if !out.contains(left) {
                    out.push(left.clone());
                }
                if !out.contains(right) {
                    out.push(right.clone());
                }
            }
        }
    }
}

/// Schema specification for a column (used for default synthesis, type coercion & writing).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColSchemaSpec {
    pub name: String,
    pub file_local_column_id: u32,
    pub logical_type_id: u16,
    #[serde(default)]
    pub elem_dtype_id: u16,
    #[serde(default)]
    pub list_depth: u8,
    #[serde(default)]
    pub shape: Vec<u32>,
    #[serde(default)]
    pub nullable: bool,
    #[serde(default)]
    pub default_val: Option<ScalarValue>,
    #[serde(default)]
    pub codec_id: Option<u8>,
    #[serde(default)]
    pub codec_param: Option<u8>,
}

/// Describes where to read a column for a specific chunk.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "src")]
pub enum ColReadSource {
    Base {
        file_local_column_id: u32,
    },
    Sidecar {
        layer_id: u32,
        rel_path: String,
        file_local_column_id: u32,
        /// If present and sidecar slot is absent or sparse, fall back to base chunk column.
        #[serde(default)]
        fallback_base_flid: Option<u32>,
        /// Expected sidecar chunk UUID hex for manifest identity enforcement.
        #[serde(default)]
        expected_uuid_hex: Option<String>,
        /// Expected sidecar footer auth / BLAKE3 hex for manifest identity enforcement.
        #[serde(default)]
        expected_footer_auth_hex: Option<String>,
        /// Optional sidecar file size hint in bytes to skip redundant HEAD requests.
        #[serde(default)]
        chunk_bytes: u64,
    },
    Default,
}

pub(crate) fn parse_snap_hash16(hex32: &str) -> Ldv2Result<[u8; 16]> {
    hex_to_uuid(hex32)
}
