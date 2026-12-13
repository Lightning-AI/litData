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

/// Runs `f` on `ldv2_rayon_pool()` (or sequentially / bounded pool when `max_workers` is explicit).
pub(crate) fn run_in_pool<R: Send>(
    max_workers: Option<usize>,
    f: impl FnOnce() -> R + Send,
) -> Ldv2Result<R> {
    match max_workers {
        Some(1) => Ok(f()),
        Some(n) if n > 1 => {
            let default_pool = ldv2_rayon_pool();
            if n == default_pool.current_num_threads() {
                Ok(default_pool.install(f))
            } else {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(n.clamp(1, 64))
                    .thread_name(|i| format!("ldv2-crud-{i}"))
                    .build()
                    .map_err(|e| Ldv2Error::Io(format!("crud rayon pool init failed: {e}")))?;
                Ok(pool.install(f))
            }
        }
        _ => Ok(ldv2_rayon_pool().install(f)),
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
    Binary(Vec<u8>),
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
    },
    Default,
}

pub(crate) fn parse_snap_hash16(hex32: &str) -> Ldv2Result<[u8; 16]> {
    hex_to_uuid(hex32)
}
