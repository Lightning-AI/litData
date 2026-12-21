//! Contract 2 Normative Binary Schemas: `LDSM` (Snapshot Root), `LDPG` (Directory Pages),
//! and `LDSV` (Per-Chunk Roaring Selection Views).
//!
//! All `#[repr(C)]` structs match Contract 2 Rev 10 byte-for-byte with zero implicit padding,
//! BLAKE3-256 content addressing, verify-before-parse `LDSMAuthTag`, `0x00` padding validation,
//! incompat/compat flag splitting, and strict anti-DoS caps (`MAX_LDSM_PAYLOAD_BYTES = 64 MiB`,
//! `MAX_DIR_PAGE_BYTES = 16 MiB`, `MAX_LDSV_PAGE_BYTES = 64 MiB`).

use std::collections::{HashMap, HashSet};
use std::mem::{offset_of, size_of};

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::ldv2::codecs::{
    checked_bitpack_encoded_len_param, decompress_frame, f16_to_f32, zstd_compress_tls,
    BitpackParam,
};
use crate::ldv2::crypto::{compute_ldsm_auth_tag, verify_ldsm_auth_tag, KeyRing};
use crate::ldv2::format::{
    align_up_usize, decode_hex_into, encode_hex, is_known_column_codec, is_valid_stripe_shift,
    primitive_byte_width, tensor_row_byte_width, uuid_to_hex, Ldv2Error, Ldv2Result,
    TlvRecordHeader, BLOB_REF_ROW_SIZE, CODEC_BITPACK, CODEC_NONE, CODEC_ZSTD,
    COL_FLAG_ZONE_ALL_NULL, COL_FLAG_ZONE_HAS_NAN, COL_FLAG_ZONE_HAS_NULLS, ENC_BLOB_REF,
    ENC_FIXED_WIDTH, ENC_PACKED_GROUP_MEMBER, ENC_VIDEO_SEGMENT, FILE_HEADER_INCOMPAT_MASK,
    FILE_HEADER_KNOWN_FLAGS, FLAG_ENCRYPTED_AES_256_GCM, FLAG_SPARSE_PATCH, FORMAT_MAJOR,
    FORMAT_MINOR, FORMAT_VERSION_U16, STRIPE_SHIFT_INLINE, TLV_FLAG_REQUIRED, TYPE_BOOL,
    TYPE_FIXED_TENSOR, VIDEO_SEGMENT_ROW_SIZE,
};
use crate::ldv2::writer::WrittenChunk;

pub const LDSM_MAGIC: [u8; 4] = *b"LDSM";
pub const LDPG_MAGIC: [u8; 4] = *b"LDPG";
pub const LDSV_MAGIC: [u8; 4] = *b"LDSV";

pub const LDSM_HEADER_SIZE: usize = 64;
pub const LDSM_AUTH_TAG_SIZE: usize = 32;
pub const MAX_LDSM_PAYLOAD_BYTES: u32 = 64 * 1024 * 1024; // 64 MiB
pub const LDSM_FLAG_HAS_AUTH_TAG: u16 = 1 << 0;
pub const LDSM_INCOMPAT_FLAGS_MASK: u16 = 0x00FF;
pub const LDSM_KNOWN_INCOMPAT_FLAGS: u16 = LDSM_FLAG_HAS_AUTH_TAG;

pub const DIR_PAGE_HEADER_SIZE: usize = 64;
pub const CHUNK_DIR_HEADER_SIZE: usize = 104;
pub const SIDECAR_CHUNK_DIR_HEADER_SIZE: usize = 120;
pub const DIR_SPAN_ENTRY_SIZE: usize = 112;
pub const ZONE_MAP_ENTRY_SIZE: usize = 24;
pub const TARGET_DIR_PAGE_BYTES: usize = 262_144; // 256 KiB
pub const MAX_DIR_PAGE_BYTES: usize = 16 * 1024 * 1024; // 16 MiB
pub const DIR_PAGE_FLAG_IS_SIDECAR: u16 = 1 << 0;
pub const DIR_PAGE_FLAG_OMIT_SPANS: u16 = 1 << 1;
pub const DIR_PAGE_INCOMPAT_FLAGS_MASK: u16 = 0x00FF;
pub const DIR_PAGE_KNOWN_INCOMPAT_FLAGS: u16 = DIR_PAGE_FLAG_IS_SIDECAR | DIR_PAGE_FLAG_OMIT_SPANS;

// DirSpanEntry.kind
pub const SPAN_KIND_COLUMN: u8 = 0;
pub const SPAN_KIND_GROUP: u8 = 1;

// DirSpanEntry.flags
pub const DIR_SPAN_NULLABLE: u16 = 1 << 0;
pub const DIR_SPAN_ENCRYPTED: u16 = 1 << 1;
pub const DIR_SPAN_HAS_FRAME_TABLE: u16 = 1 << 2;
pub const DIR_SPAN_HAS_GLOBAL_OFFSETS: u16 = 1 << 3;
pub const DIR_SPAN_HAS_STRIPE_CRCS: u16 = 1 << 4;
pub const DIR_SPAN_ALIGN_4K: u16 = 1 << 5;
pub const DIR_SPAN_INCOMPAT_FLAGS_MASK: u16 = 0x00FF;
pub const DIR_SPAN_KNOWN_INCOMPAT_FLAGS: u16 = DIR_SPAN_NULLABLE
    | DIR_SPAN_ENCRYPTED
    | DIR_SPAN_HAS_FRAME_TABLE
    | DIR_SPAN_HAS_GLOBAL_OFFSETS
    | DIR_SPAN_HAS_STRIPE_CRCS
    | DIR_SPAN_ALIGN_4K;

// ZoneMapEntry.flags
pub const ZM_FLAG_HAS_NULLS: u16 = 1 << 0;
pub const ZM_FLAG_ALL_NULL: u16 = 1 << 1;
pub const ZM_FLAG_HAS_NAN: u16 = 1 << 2;

// LDSM TLV tags
pub const LDSM_TLV_SNAPSHOT_META: u16 = 0x0001;
pub const LDSM_TLV_LOGICAL_SCHEMA: u16 = 0x0002;
pub const LDSM_TLV_COLUMN_RESOLUTION: u16 = 0x0003;
pub const LDSM_TLV_BASE_PAGE_TABLE: u16 = 0x0004;
pub const LDSM_TLV_SIDECAR_LAYERS: u16 = 0x0005;
pub const LDSM_TLV_SELECTION_VIEWS: u16 = 0x0006;
pub const LDSM_TLV_STORAGE_NAMESPACES: u16 = 0x0007;
pub const LDSM_TLV_COMMIT_META: u16 = 0x0008;
pub const LDSM_TLV_DELETION_VECTOR: u16 = 0x0009;
pub const LDSM_TLV_VIEW_DEFINITIONS: u16 = 0x000A;

// LDSV constants
pub const LDSV_HEADER_SIZE: usize = 64;
pub const CHUNK_SEL_ENTRY_SIZE: usize = 56;
pub const MAX_LDSV_PAGE_BYTES: usize = 64 * 1024 * 1024; // 64 MiB
pub const LDSV_FLAG_HAS_WEIGHTS: u16 = 1 << 0;
pub const LDSV_INCOMPAT_FLAGS_MASK: u16 = 0x00FF;
pub const LDSV_KNOWN_INCOMPAT_FLAGS: u16 = LDSV_FLAG_HAS_WEIGHTS;

// LDSV weights_codec (Rev 10 M8)
pub const LDSV_WEIGHTS_F32: u8 = 0;
pub const LDSV_WEIGHTS_F16: u8 = 1;
pub const LDSV_WEIGHTS_UNIFORM_F32: u8 = 2;
pub const LDSV_WEIGHTS_ZSTD_F32: u8 = 3;

/// Computes full 256-bit `BLAKE3(full_page_file_bytes)` content address (Rev 10 M6).
pub fn blake3_256(bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(bytes).as_bytes()
}

/// Formats a 32-byte BLAKE3-256 digest as 64 lowercase hex characters.
pub fn hex_hash32(h: &[u8; 32]) -> String {
    encode_hex(h)
}

/// Parses a 64-character hex string into a 32-byte BLAKE3-256 digest.
pub fn parse_hex_hash32(s: &str) -> Ldv2Result<[u8; 32]> {
    let mut out = [0u8; 32];
    decode_hex_into(s, &mut out)?;
    Ok(out)
}

/// Dynamic `LDPG` page sizing (Contract 2 §4.2):
/// `chunks_per_page = clamp((262_144 - 76) / (chunk_entry_bytes + 4), 1, 1000)`.
pub fn compute_chunks_per_page(chunk_entry_bytes: usize) -> usize {
    let denom = chunk_entry_bytes.saturating_add(4).max(1);
    ((TARGET_DIR_PAGE_BYTES - 76) / denom).clamp(1, 1000)
}

// =============================================================================
// 1. LDSM Structures & Serialization
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LdsmHeader {
    pub magic: [u8; 4],
    pub format_major: u16,
    pub format_minor: u16,
    pub min_reader_ver: u16,
    pub flags: u16,
    pub key_id: u32,
    pub tlv_count: u32,
    pub payload_len: u32,
    pub payload_crc32c: u32,
    pub tx_id: [u8; 16],
    pub reserved: [u8; 16],
    pub header_crc32c: u32,
}

const _: () = {
    assert!(size_of::<LdsmHeader>() == LDSM_HEADER_SIZE);
    assert!(offset_of!(LdsmHeader, tx_id) == 28);
    assert!(offset_of!(LdsmHeader, reserved) == 44);
    assert!(offset_of!(LdsmHeader, header_crc32c) == 60);
};

impl LdsmHeader {
    pub fn to_le_bytes(&self) -> [u8; LDSM_HEADER_SIZE] {
        let mut buf = [0u8; LDSM_HEADER_SIZE];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..6].copy_from_slice(&self.format_major.to_le_bytes());
        buf[6..8].copy_from_slice(&self.format_minor.to_le_bytes());
        buf[8..10].copy_from_slice(&self.min_reader_ver.to_le_bytes());
        buf[10..12].copy_from_slice(&self.flags.to_le_bytes());
        buf[12..16].copy_from_slice(&self.key_id.to_le_bytes());
        buf[16..20].copy_from_slice(&self.tlv_count.to_le_bytes());
        buf[20..24].copy_from_slice(&self.payload_len.to_le_bytes());
        buf[24..28].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        buf[28..44].copy_from_slice(&self.tx_id);
        buf[44..60].copy_from_slice(&self.reserved);
        let crc = crc32c::crc32c(&buf[0..60]);
        buf[60..64].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(buf: &[u8]) -> Ldv2Result<Self> {
        if buf.len() < LDSM_HEADER_SIZE {
            return Err(Ldv2Error::InvalidFormat("truncated LdsmHeader".into()));
        }
        let magic: [u8; 4] = buf[0..4].try_into().unwrap();
        if magic != LDSM_MAGIC {
            return Err(Ldv2Error::InvalidFormat(format!(
                "bad LdsmHeader magic: {magic:?}"
            )));
        }
        let stored_crc = u32::from_le_bytes(buf[60..64].try_into().unwrap());
        let computed_crc = crc32c::crc32c(&buf[0..60]);
        if stored_crc != computed_crc {
            return Err(Ldv2Error::Corruption("LdsmHeader CRC32C mismatch".into()));
        }
        let format_major = u16::from_le_bytes(buf[4..6].try_into().unwrap());
        let format_minor = u16::from_le_bytes(buf[6..8].try_into().unwrap());
        let min_reader_ver = u16::from_le_bytes(buf[8..10].try_into().unwrap());
        if format_major != FORMAT_MAJOR {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unsupported LDSM format_major {format_major} (expected {FORMAT_MAJOR})"
            )));
        }
        if min_reader_ver > FORMAT_VERSION_U16 {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "LDSM min_reader_ver {min_reader_ver:#06x} > supported {FORMAT_VERSION_U16:#06x}"
            )));
        }
        let flags = u16::from_le_bytes(buf[10..12].try_into().unwrap());
        if (flags & LDSM_INCOMPAT_FLAGS_MASK) & !LDSM_KNOWN_INCOMPAT_FLAGS != 0 {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown incompatible LdsmHeader flags: {flags:#06x}"
            )));
        }
        let key_id = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        let has_auth = (flags & LDSM_FLAG_HAS_AUTH_TAG) != 0;
        if has_auth != (key_id != 0) {
            return Err(Ldv2Error::InvalidFormat(
                "LdsmHeader key_id inconsistent with HAS_LDSM_AUTH_TAG".into(),
            ));
        }
        let payload_len = u32::from_le_bytes(buf[20..24].try_into().unwrap());
        if payload_len > MAX_LDSM_PAYLOAD_BYTES {
            return Err(Ldv2Error::InvalidFormat(format!(
                "LDSM payload_len {payload_len} exceeds 64 MiB"
            )));
        }
        let reserved: [u8; 16] = buf[44..60].try_into().unwrap();
        let strict_v1_0 = format_major == FORMAT_MAJOR && format_minor == FORMAT_MINOR;
        if strict_v1_0 && reserved != [0u8; 16] {
            return Err(Ldv2Error::InvalidFormat(
                "non-zero reserved bytes in LdsmHeader".into(),
            ));
        }
        Ok(Self {
            magic,
            format_major,
            format_minor,
            min_reader_ver,
            flags,
            key_id,
            tlv_count: u32::from_le_bytes(buf[16..20].try_into().unwrap()),
            payload_len,
            payload_crc32c: u32::from_le_bytes(buf[24..28].try_into().unwrap()),
            tx_id: buf[28..44].try_into().unwrap(),
            reserved,
            header_crc32c: stored_crc,
        })
    }

    #[inline]
    pub const fn has_auth_tag(&self) -> bool {
        (self.flags & LDSM_FLAG_HAS_AUTH_TAG) != 0
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotMeta {
    pub snapshot_id: String,
    pub seq: u64,
    pub parent_snapshot_ids: Vec<String>, // 0..=2 (parent[0] = dst head for first-parent ~N)
    pub rollback_of_snapshot_id: Option<String>,
    pub created_at_unix_ms: u64,
    pub total_rows: u64,
    pub total_chunks: u64,
    pub total_base_bytes: u64,
    pub next_column_id: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogicalColumn {
    pub column_uuid: [u8; 16],
    pub logical_column_id: u32,
    pub name: String,
    pub logical_type_id: u16,
    pub elem_dtype_id: u16,
    pub flags: u16, // bit 0: nullable, bit 1: tombstoned, bit 2: has_default
    pub list_depth: u8,
    pub shape: Vec<u32>,
    pub default_value_bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogicalSchema {
    pub columns: Vec<LogicalColumn>,
    /// JSON keyed by `schema_fingerprint` hex/decimal -> `group_id -> [(file_local_column_id, group_field_off, physical_elem_dtype_id, byte_width)]`.
    pub group_layouts_json: String,
    pub pytree_spec_json: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnResolution {
    pub logical_column_id: u32,
    pub layer_id: u32, // 0 = base chunks
    pub file_local_column_id: u32,
    pub flags: u16, // bit 0: FALLBACK_TO_BASE
    pub fallback_layer_id: u32,
    pub fallback_file_local_column_id: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasePageTable {
    pub page_row_prefix: Vec<u64>,   // len = num_pages + 1
    pub page_chunk_prefix: Vec<u64>, // len = num_pages + 1
    pub page_hashes: Vec<[u8; 32]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarLayerEntry {
    pub layer_id: u32,
    pub layer_name: String,
    pub base_snapshot_id: String,
    pub total_bytes: u64,
    pub sidecar_page_hashes: Vec<[u8; 32]>, // len = num_pages ([0;32] sentinel if absent)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelectionViewEntry {
    pub view_name: String,
    pub parent_view: String,
    pub total_selected_rows: u64,
    pub predicate_desc: String,
    pub view_page_row_prefix: Vec<u64>,    // len = num_pages + 1
    pub view_page_weight_prefix: Vec<f64>, // len = num_pages + 1 (all 0.0 if unweighted)
    pub view_page_hashes: Vec<[u8; 32]>,   // len = num_pages ([0;32] sentinel if 0 surviving rows)
    #[serde(default)]
    pub predicate_expr_json: String,
    #[serde(default)]
    pub weights_expr_json: String,
    #[serde(default)]
    pub stale: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageNamespaceEntry {
    pub ns_id: u32,
    pub uri_prefix: String,
    pub credential_scope: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitMeta {
    pub message: String,
    pub author: String,
    pub metadata: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletionVectorEntry {
    pub total_deleted_rows: u64,
    /// Cumulative tombstoned rows per base directory page (`len == num_pages + 1`, starts at 0).
    pub del_page_row_prefix: Vec<u64>,
    /// BLAKE3-256 hashes of `deletions/<hex>.ldsv` pages (`[0; 32]` sentinel when 0 deletions on page).
    pub del_page_hashes: Vec<[u8; 32]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnapshotRoot {
    pub tx_id: [u8; 16],
    pub meta: SnapshotMeta,
    pub schema: LogicalSchema,
    pub resolution: Vec<ColumnResolution>,
    pub base_pages: BasePageTable,
    pub sidecar_layers: Vec<SidecarLayerEntry>,
    pub selection_views: Vec<SelectionViewEntry>,
    pub storage_namespaces: Vec<StorageNamespaceEntry>,
    pub commit_meta: Option<CommitMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deletion_vector: Option<DeletionVectorEntry>,
}

/// Encodes a `SnapshotRoot` into canonical binary `LDSM` bytes (optionally authenticated via `LDSMAuthTag`).
pub fn encode_ldsm(snap: &SnapshotRoot, auth: Option<(u32, &[u8; 32])>) -> Ldv2Result<Vec<u8>> {
    if snap.meta.parent_snapshot_ids.len() > 2 {
        return Err(Ldv2Error::InvalidArgument(
            "LDSM supports 0..=2 parent_snapshot_ids".into(),
        ));
    }
    let num_pages = snap.base_pages.page_hashes.len();
    if snap.base_pages.page_row_prefix.len() != num_pages + 1 {
        return Err(Ldv2Error::InvalidArgument(
            "BASE_PAGE_TABLE page_row_prefix len must equal num_pages + 1".into(),
        ));
    }
    if snap.base_pages.page_chunk_prefix.len() != num_pages + 1 {
        return Err(Ldv2Error::InvalidArgument(
            "BASE_PAGE_TABLE page_chunk_prefix len must equal num_pages + 1".into(),
        ));
    }

    let mut tlvs: Vec<(u16, u16, Vec<u8>)> = Vec::new();

    // TLV 0x0001 SNAPSHOT_META
    {
        let mut b = Vec::new();
        write_len_str(&mut b, &snap.meta.snapshot_id)?;
        b.extend_from_slice(&snap.meta.seq.to_le_bytes());
        b.push(snap.meta.parent_snapshot_ids.len() as u8);
        for p in &snap.meta.parent_snapshot_ids {
            write_len_str(&mut b, p)?;
        }
        match &snap.meta.rollback_of_snapshot_id {
            Some(r) => {
                b.push(1u8);
                write_len_str(&mut b, r)?;
            }
            None => b.push(0u8),
        }
        b.extend_from_slice(&snap.meta.created_at_unix_ms.to_le_bytes());
        b.extend_from_slice(&snap.meta.total_rows.to_le_bytes());
        b.extend_from_slice(&snap.meta.total_chunks.to_le_bytes());
        b.extend_from_slice(&snap.meta.total_base_bytes.to_le_bytes());
        b.extend_from_slice(&snap.meta.next_column_id.to_le_bytes());
        tlvs.push((LDSM_TLV_SNAPSHOT_META, TLV_FLAG_REQUIRED, b));
    }

    // TLV 0x0002 LOGICAL_SCHEMA
    {
        let mut b = Vec::new();
        let col_count = u32::try_from(snap.schema.columns.len())
            .map_err(|_| Ldv2Error::InvalidArgument("schema column count exceeds u32".into()))?;
        b.extend_from_slice(&col_count.to_le_bytes());
        for c in &snap.schema.columns {
            b.extend_from_slice(&c.column_uuid);
            b.extend_from_slice(&c.logical_column_id.to_le_bytes());
            write_len_str(&mut b, &c.name)?;
            b.extend_from_slice(&c.logical_type_id.to_le_bytes());
            b.extend_from_slice(&c.elem_dtype_id.to_le_bytes());
            b.extend_from_slice(&c.flags.to_le_bytes());
            b.push(c.list_depth);
            let shape_len = u8::try_from(c.shape.len())
                .map_err(|_| Ldv2Error::InvalidArgument("column shape ndim exceeds u8".into()))?;
            b.push(shape_len);
            for &d in &c.shape {
                b.extend_from_slice(&d.to_le_bytes());
            }
            let def_len = u32::try_from(c.default_value_bytes.len()).map_err(|_| {
                Ldv2Error::InvalidArgument("column default_value_bytes exceeds u32".into())
            })?;
            b.extend_from_slice(&def_len.to_le_bytes());
            b.extend_from_slice(&c.default_value_bytes);
        }
        write_len_str(&mut b, &snap.schema.group_layouts_json)?;
        write_len_str(&mut b, &snap.schema.pytree_spec_json)?;
        tlvs.push((LDSM_TLV_LOGICAL_SCHEMA, TLV_FLAG_REQUIRED, b));
    }

    // TLV 0x0003 COLUMN_RESOLUTION_TABLE
    {
        let mut b = Vec::new();
        b.extend_from_slice(&(snap.resolution.len() as u32).to_le_bytes());
        for r in &snap.resolution {
            b.extend_from_slice(&r.logical_column_id.to_le_bytes());
            b.extend_from_slice(&r.layer_id.to_le_bytes());
            b.extend_from_slice(&r.file_local_column_id.to_le_bytes());
            b.extend_from_slice(&r.flags.to_le_bytes());
            b.extend_from_slice(&r.fallback_layer_id.to_le_bytes());
            b.extend_from_slice(&r.fallback_file_local_column_id.to_le_bytes());
        }
        tlvs.push((LDSM_TLV_COLUMN_RESOLUTION, TLV_FLAG_REQUIRED, b));
    }

    // TLV 0x0004 BASE_PAGE_TABLE
    {
        let mut b = Vec::with_capacity(4 + (num_pages + 1) * 16 + num_pages * 32);
        b.extend_from_slice(&(num_pages as u32).to_le_bytes());
        for &p in &snap.base_pages.page_row_prefix {
            b.extend_from_slice(&p.to_le_bytes());
        }
        for &c in &snap.base_pages.page_chunk_prefix {
            b.extend_from_slice(&c.to_le_bytes());
        }
        for h in &snap.base_pages.page_hashes {
            b.extend_from_slice(h);
        }
        tlvs.push((LDSM_TLV_BASE_PAGE_TABLE, TLV_FLAG_REQUIRED, b));
    }

    // TLV 0x0005 SIDECAR_LAYERS
    if !snap.sidecar_layers.is_empty() {
        let mut b = Vec::new();
        b.extend_from_slice(&(snap.sidecar_layers.len() as u32).to_le_bytes());
        for l in &snap.sidecar_layers {
            if l.sidecar_page_hashes.len() != num_pages {
                return Err(Ldv2Error::InvalidArgument(
                    "sidecar_page_hashes len must equal num_pages".into(),
                ));
            }
            b.extend_from_slice(&l.layer_id.to_le_bytes());
            write_len_str(&mut b, &l.layer_name)?;
            write_len_str(&mut b, &l.base_snapshot_id)?;
            b.extend_from_slice(&l.total_bytes.to_le_bytes());
            for h in &l.sidecar_page_hashes {
                b.extend_from_slice(h);
            }
        }
        tlvs.push((LDSM_TLV_SIDECAR_LAYERS, TLV_FLAG_REQUIRED, b));
    }

    // TLV 0x0006 SELECTION_VIEWS
    if !snap.selection_views.is_empty() {
        let mut b = Vec::new();
        b.extend_from_slice(&(snap.selection_views.len() as u32).to_le_bytes());
        for v in &snap.selection_views {
            if v.view_page_hashes.len() != num_pages {
                return Err(Ldv2Error::InvalidArgument(
                    "view_page_hashes len must equal num_pages".into(),
                ));
            }
            if v.view_page_row_prefix.len() != num_pages + 1 {
                return Err(Ldv2Error::InvalidArgument(
                    "view_page_row_prefix len must equal num_pages + 1".into(),
                ));
            }
            if v.view_page_weight_prefix.len() != num_pages + 1 {
                return Err(Ldv2Error::InvalidArgument(
                    "view_page_weight_prefix len must equal num_pages + 1".into(),
                ));
            }
            write_len_str(&mut b, &v.view_name)?;
            write_len_str(&mut b, &v.parent_view)?;
            b.extend_from_slice(&v.total_selected_rows.to_le_bytes());
            write_len_str(&mut b, &v.predicate_desc)?;
            for &r in &v.view_page_row_prefix {
                b.extend_from_slice(&r.to_le_bytes());
            }
            for &w in &v.view_page_weight_prefix {
                if !w.is_finite() || w < 0.0 {
                    return Err(Ldv2Error::InvalidArgument(
                        "view_page_weight_prefix entries must be finite >= 0.0".into(),
                    ));
                }
                b.extend_from_slice(&w.to_le_bytes());
            }
            for h in &v.view_page_hashes {
                b.extend_from_slice(h);
            }
        }
        tlvs.push((LDSM_TLV_SELECTION_VIEWS, TLV_FLAG_REQUIRED, b));
    }

    // TLV 0x0007 STORAGE_NAMESPACES
    if !snap.storage_namespaces.is_empty() {
        let mut b = Vec::new();
        b.extend_from_slice(&(snap.storage_namespaces.len() as u32).to_le_bytes());
        for ns in &snap.storage_namespaces {
            b.extend_from_slice(&ns.ns_id.to_le_bytes());
            write_len_str(&mut b, &ns.uri_prefix)?;
            write_len_str(&mut b, &ns.credential_scope)?;
        }
        tlvs.push((LDSM_TLV_STORAGE_NAMESPACES, TLV_FLAG_REQUIRED, b));
    }

    // TLV 0x0008 COMMIT_META (optional, TLV_REQUIRED = 0)
    if let Some(cm) = &snap.commit_meta {
        if cm.message.len() > 4096 || cm.author.len() > 256 || cm.metadata.len() > 64 {
            return Err(Ldv2Error::InvalidArgument(
                "COMMIT_META exceeds bounds (msg<=4KiB, author<=256B, meta<=64)".into(),
            ));
        }
        let mut b = Vec::new();
        write_len_str(&mut b, &cm.message)?;
        write_len_str(&mut b, &cm.author)?;
        b.extend_from_slice(&(cm.metadata.len() as u32).to_le_bytes());
        for (k, v) in &cm.metadata {
            write_len_str(&mut b, k)?;
            write_len_str(&mut b, v)?;
        }
        tlvs.push((LDSM_TLV_COMMIT_META, 0, b));
    }

    // TLV 0x0009 DELETION_VECTOR (optional, TLV_REQUIRED = 1 when present)
    if let Some(dv) = &snap.deletion_vector {
        if dv.del_page_hashes.len() != num_pages {
            return Err(Ldv2Error::InvalidArgument(
                "del_page_hashes len must equal num_pages".into(),
            ));
        }
        if dv.del_page_row_prefix.len() != num_pages + 1 {
            return Err(Ldv2Error::InvalidArgument(
                "del_page_row_prefix len must equal num_pages + 1".into(),
            ));
        }
        if dv.del_page_row_prefix.first().copied().unwrap_or(1) != 0
            || dv.del_page_row_prefix.last().copied().unwrap_or(0) != dv.total_deleted_rows
        {
            return Err(Ldv2Error::InvalidArgument(
                "del_page_row_prefix must start at 0 and end at total_deleted_rows".into(),
            ));
        }
        let physical_rows = snap.base_pages.page_row_prefix.last().copied().unwrap_or(0);
        if dv.total_deleted_rows > physical_rows
            || physical_rows - dv.total_deleted_rows != snap.meta.total_rows
        {
            return Err(Ldv2Error::InvalidArgument(format!(
                "BASE_PAGE_TABLE physical rows {physical_rows} - deleted_rows {} != SNAPSHOT_META.total_rows {}",
                dv.total_deleted_rows, snap.meta.total_rows
            )));
        }
        for i in 0..num_pages {
            let d0 = dv.del_page_row_prefix[i];
            let d1 = dv.del_page_row_prefix[i + 1];
            if d1 < d0 {
                return Err(Ldv2Error::InvalidArgument(
                    "del_page_row_prefix must be non-decreasing".into(),
                ));
            }
            let page_del = d1 - d0;
            let page_phys = snap.base_pages.page_row_prefix[i + 1]
                .saturating_sub(snap.base_pages.page_row_prefix[i]);
            if page_del > page_phys {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "DELETION_VECTOR page {i} deleted rows {page_del} > physical rows {page_phys}"
                )));
            }
            let is_zero_hash = dv.del_page_hashes[i] == [0u8; 32];
            if (page_del == 0) != is_zero_hash {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "DELETION_VECTOR page {i} hash sentinel mismatch (page_del={page_del}, zero_hash={is_zero_hash})"
                )));
            }
        }
        let mut b = Vec::with_capacity(8 + (num_pages + 1) * 8 + num_pages * 32);
        b.extend_from_slice(&dv.total_deleted_rows.to_le_bytes());
        for &p in &dv.del_page_row_prefix {
            b.extend_from_slice(&p.to_le_bytes());
        }
        for h in &dv.del_page_hashes {
            b.extend_from_slice(h);
        }
        tlvs.push((LDSM_TLV_DELETION_VECTOR, TLV_FLAG_REQUIRED, b));
    }

    // TLV 0x000A VIEW_DEFINITIONS (optional, TLV_FLAG_REQUIRED = 0 for backwards compatibility)
    if snap
        .selection_views
        .iter()
        .any(|v| !v.predicate_expr_json.is_empty() || !v.weights_expr_json.is_empty() || v.stale)
    {
        let mut b = Vec::new();
        b.extend_from_slice(&(snap.selection_views.len() as u32).to_le_bytes());
        for v in &snap.selection_views {
            write_len_str(&mut b, &v.view_name)?;
            write_len_str(&mut b, &v.predicate_expr_json)?;
            write_len_str(&mut b, &v.weights_expr_json)?;
            let v_flags: u8 = u8::from(v.stale);
            b.push(v_flags);
        }
        tlvs.push((LDSM_TLV_VIEW_DEFINITIONS, 0, b));
    }

    let mut payload = Vec::new();
    for (tag, flags, data) in &tlvs {
        let hdr = TlvRecordHeader {
            tag: *tag,
            flags: *flags,
            len: data.len() as u32,
        };
        payload.extend_from_slice(&hdr.to_le_bytes());
        payload.extend_from_slice(data);
        let pad = align_up_usize(data.len(), 8).unwrap() - data.len();
        if pad > 0 {
            payload.resize(payload.len() + pad, 0u8);
        }
    }

    if payload.len() > MAX_LDSM_PAYLOAD_BYTES as usize {
        return Err(Ldv2Error::InvalidArgument(
            "LDSM payload exceeds 64 MiB".into(),
        ));
    }

    let (flags, key_id) = match auth {
        Some((kid, _)) => {
            if kid == 0 {
                return Err(Ldv2Error::InvalidArgument(
                    "LDSM key_id must be != 0".into(),
                ));
            }
            (LDSM_FLAG_HAS_AUTH_TAG, kid)
        }
        None => (0, 0),
    };

    let header = LdsmHeader {
        magic: LDSM_MAGIC,
        format_major: FORMAT_MAJOR,
        format_minor: FORMAT_MINOR,
        min_reader_ver: FORMAT_VERSION_U16,
        flags,
        key_id,
        tlv_count: tlvs.len() as u32,
        payload_len: payload.len() as u32,
        payload_crc32c: crc32c::crc32c(&payload),
        tx_id: snap.tx_id,
        reserved: [0u8; 16],
        header_crc32c: 0,
    };
    let header_bytes = header.to_le_bytes();

    let mut out = Vec::with_capacity(
        LDSM_HEADER_SIZE
            + payload.len()
            + if auth.is_some() {
                LDSM_AUTH_TAG_SIZE
            } else {
                0
            },
    );
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);

    if let Some((_, dek)) = auth {
        let tag = compute_ldsm_auth_tag(dek, &snap.tx_id, &header_bytes[0..60], &payload)?;
        out.extend_from_slice(&tag);
    }

    Ok(out)
}

/// Decodes and verifies a binary `LDSM` snapshot root.
/// Verifies `LDSMAuthTag` in constant time **before parsing a single TLV byte**.
/// When `require_encryption == true`, rejects `HAS_LDSM_AUTH_TAG == 0`.
pub fn decode_ldsm(
    bytes: &[u8],
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<(LdsmHeader, SnapshotRoot)> {
    if bytes.len() < LDSM_HEADER_SIZE {
        return Err(Ldv2Error::InvalidFormat("truncated LDSM file".into()));
    }
    let header = LdsmHeader::from_le_bytes(&bytes[..LDSM_HEADER_SIZE])?;
    let expected_total = LDSM_HEADER_SIZE
        .checked_add(header.payload_len as usize)
        .and_then(|v| {
            if header.has_auth_tag() {
                v.checked_add(LDSM_AUTH_TAG_SIZE)
            } else {
                Some(v)
            }
        })
        .ok_or_else(|| Ldv2Error::InvalidFormat("LDSM length overflow".into()))?;
    if bytes.len() != expected_total {
        return Err(Ldv2Error::InvalidFormat(format!(
            "LDSM file len {} != expected {expected_total}",
            bytes.len()
        )));
    }
    let payload = &bytes[LDSM_HEADER_SIZE..LDSM_HEADER_SIZE + header.payload_len as usize];
    if crc32c::crc32c(payload) != header.payload_crc32c {
        return Err(Ldv2Error::Corruption("LDSM payload CRC32C mismatch".into()));
    }

    if require_encryption && !header.has_auth_tag() {
        return Err(Ldv2Error::Crypto(
            "require_encryption=true rejected unauthenticated LDSM (HAS_LDSM_AUTH_TAG == 0)".into(),
        ));
    }
    if header.has_auth_tag() {
        let kr = key_ring
            .ok_or_else(|| Ldv2Error::Crypto("authenticated LDSM opened without KeyRing".into()))?;
        let dek = kr.get(header.key_id)?;
        let stored_tag = &bytes[LDSM_HEADER_SIZE + header.payload_len as usize..];
        verify_ldsm_auth_tag(dek, &header.tx_id, &bytes[0..60], payload, stored_tag)?;
    }

    // Parse strictly ascending TLVs
    let mut pos = 0usize;
    let mut last_tag: Option<u16> = None;

    let mut meta: Option<SnapshotMeta> = None;
    let mut schema: Option<LogicalSchema> = None;
    let mut resolution: Option<Vec<ColumnResolution>> = None;
    let mut base_pages: Option<BasePageTable> = None;
    let mut sidecar_layers = Vec::new();
    let mut selection_views = Vec::new();
    let mut storage_namespaces = Vec::new();
    let mut commit_meta = None;
    let mut deletion_vector = None;
    let mut view_defs: HashMap<String, (String, String, bool)> = HashMap::new();

    for _ in 0..header.tlv_count {
        if pos + 8 > payload.len() {
            return Err(Ldv2Error::InvalidFormat("truncated LDSM TLV header".into()));
        }
        let rec = TlvRecordHeader::from_le_bytes(&payload[pos..pos + 8])?;
        if let Some(prev) = last_tag {
            if rec.tag <= prev {
                return Err(Ldv2Error::InvalidFormat(
                    "LDSM TLV tags not strictly ascending".into(),
                ));
            }
        }
        last_tag = Some(rec.tag);
        let pstart = pos + 8;
        let pend = pstart
            .checked_add(rec.len as usize)
            .ok_or_else(|| Ldv2Error::InvalidFormat("LDSM TLV len overflow".into()))?;
        let aligned = align_up_usize(pend, 8)
            .ok_or_else(|| Ldv2Error::InvalidFormat("LDSM TLV align overflow".into()))?;
        if aligned > payload.len() {
            return Err(Ldv2Error::InvalidFormat("LDSM TLV extends past EOF".into()));
        }
        if payload[pend..aligned].iter().any(|&b| b != 0) {
            return Err(Ldv2Error::InvalidFormat(
                "non-zero padding after LDSM TLV".into(),
            ));
        }
        let data = &payload[pstart..pend];
        pos = aligned;

        match rec.tag {
            LDSM_TLV_SNAPSHOT_META => meta = Some(decode_snapshot_meta(data)?),
            LDSM_TLV_LOGICAL_SCHEMA => schema = Some(decode_logical_schema(data)?),
            LDSM_TLV_COLUMN_RESOLUTION => resolution = Some(decode_column_resolution(data)?),
            LDSM_TLV_BASE_PAGE_TABLE => base_pages = Some(decode_base_page_table(data)?),
            LDSM_TLV_SIDECAR_LAYERS => {
                let np = base_pages
                    .as_ref()
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat(
                            "missing BASE_PAGE_TABLE before SIDECAR_LAYERS".into(),
                        )
                    })?
                    .page_hashes
                    .len();
                sidecar_layers = decode_sidecar_layers(data, np)?;
            }
            LDSM_TLV_SELECTION_VIEWS => {
                let np = base_pages
                    .as_ref()
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat(
                            "missing BASE_PAGE_TABLE before SELECTION_VIEWS".into(),
                        )
                    })?
                    .page_hashes
                    .len();
                selection_views = decode_selection_views(data, np)?;
            }
            LDSM_TLV_STORAGE_NAMESPACES => storage_namespaces = decode_storage_namespaces(data)?,
            LDSM_TLV_COMMIT_META => commit_meta = Some(decode_commit_meta(data)?),
            LDSM_TLV_DELETION_VECTOR => {
                let np = base_pages
                    .as_ref()
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat(
                            "missing BASE_PAGE_TABLE before DELETION_VECTOR".into(),
                        )
                    })?
                    .page_hashes
                    .len();
                deletion_vector = Some(decode_deletion_vector(data, np)?);
            }
            LDSM_TLV_VIEW_DEFINITIONS => {
                view_defs = decode_view_definitions(data)?;
            }
            unknown => {
                if (rec.flags & TLV_FLAG_REQUIRED) != 0 {
                    return Err(Ldv2Error::UnsupportedFeature(format!(
                        "unknown required LDSM TLV tag {unknown:#06x}"
                    )));
                }
            }
        }
    }

    if pos != payload.len() {
        return Err(Ldv2Error::InvalidFormat(
            "trailing bytes after final LDSM TLV".into(),
        ));
    }

    if !view_defs.is_empty() {
        for v in &mut selection_views {
            if let Some((pred_json, w_json, stale)) = view_defs.remove(&v.view_name) {
                v.predicate_expr_json = pred_json;
                v.weights_expr_json = w_json;
                v.stale = stale;
            }
        }
    }

    let meta = meta.ok_or_else(|| Ldv2Error::InvalidFormat("missing SNAPSHOT_META".into()))?;
    let schema = schema.ok_or_else(|| Ldv2Error::InvalidFormat("missing LOGICAL_SCHEMA".into()))?;
    let resolution = resolution
        .ok_or_else(|| Ldv2Error::InvalidFormat("missing COLUMN_RESOLUTION_TABLE".into()))?;
    let base_pages =
        base_pages.ok_or_else(|| Ldv2Error::InvalidFormat("missing BASE_PAGE_TABLE".into()))?;
    let physical_rows = base_pages.page_row_prefix.last().copied().unwrap_or(0);
    let deleted_rows = deletion_vector
        .as_ref()
        .map(|dv| dv.total_deleted_rows)
        .unwrap_or(0);
    if deleted_rows > physical_rows || physical_rows - deleted_rows != meta.total_rows {
        return Err(Ldv2Error::InvalidFormat(format!(
            "BASE_PAGE_TABLE physical rows {physical_rows} - deleted_rows {deleted_rows} != SNAPSHOT_META.total_rows {}",
            meta.total_rows
        )));
    }
    if let Some(dv) = &deletion_vector {
        let num_pages = base_pages.page_hashes.len();
        for i in 0..num_pages {
            let page_del = dv.del_page_row_prefix[i + 1] - dv.del_page_row_prefix[i];
            let page_phys = base_pages.page_row_prefix[i + 1] - base_pages.page_row_prefix[i];
            if page_del > page_phys {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "DELETION_VECTOR page {i} deleted rows {page_del} > physical rows {page_phys}"
                )));
            }
            let is_zero_hash = dv.del_page_hashes[i] == [0u8; 32];
            if (page_del == 0) != is_zero_hash {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "DELETION_VECTOR page {i} hash sentinel mismatch (page_del={page_del}, zero_hash={is_zero_hash})"
                )));
            }
        }
    }
    if base_pages.page_chunk_prefix.last().copied().unwrap_or(0) != meta.total_chunks {
        return Err(Ldv2Error::InvalidFormat(format!(
            "BASE_PAGE_TABLE final chunk prefix {} != SNAPSHOT_META.total_chunks {}",
            base_pages.page_chunk_prefix.last().copied().unwrap_or(0),
            meta.total_chunks
        )));
    }

    // Structural integrity invariants:
    // 1. Unique logical_column_id, column_uuid, and active (non-tombstoned) column name.
    let mut seen_lcids = HashSet::with_capacity(schema.columns.len());
    let mut seen_col_uuids = HashSet::with_capacity(schema.columns.len());
    let mut seen_active_names = HashSet::with_capacity(schema.columns.len());
    for col in &schema.columns {
        if !seen_lcids.insert(col.logical_column_id) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "duplicate logical_column_id {} in LOGICAL_SCHEMA",
                col.logical_column_id
            )));
        }
        if !seen_col_uuids.insert(col.column_uuid) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "duplicate column_uuid {} in LOGICAL_SCHEMA",
                uuid_to_hex(&col.column_uuid)
            )));
        }
        if (col.flags & 2) == 0 && !seen_active_names.insert(col.name.as_str()) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "duplicate active column name {:?} in LOGICAL_SCHEMA",
                col.name
            )));
        }
    }

    // 2. Sidecar layers: layer_id != 0, unique layer_id & layer_name, safe single-segment names.
    let is_safe_segment = |s: &str| -> bool {
        !s.is_empty()
            && s != "."
            && s != ".."
            && !s.contains('/')
            && !s.contains('\\')
            && !s.contains('\0')
    };
    let mut valid_layer_ids = HashSet::with_capacity(sidecar_layers.len() + 1);
    valid_layer_ids.insert(0u32);
    let mut seen_layer_names = HashSet::with_capacity(sidecar_layers.len());
    for layer in &sidecar_layers {
        if layer.layer_id == 0 {
            return Err(Ldv2Error::InvalidFormat(
                "SIDECAR_LAYERS layer_id must be != 0".into(),
            ));
        }
        if !valid_layer_ids.insert(layer.layer_id) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "duplicate sidecar layer_id {}",
                layer.layer_id
            )));
        }
        if !is_safe_segment(&layer.layer_name) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "unsafe sidecar layer_name {:?}",
                layer.layer_name
            )));
        }
        if !seen_layer_names.insert(layer.layer_name.as_str()) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "duplicate sidecar layer_name {:?}",
                layer.layer_name
            )));
        }
    }

    // 3. Column resolution: unique logical_column_id referencing valid schema column & layer_ids.
    let mut seen_res_lcids = HashSet::with_capacity(resolution.len());
    for res in &resolution {
        if !seen_res_lcids.insert(res.logical_column_id) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "duplicate resolution entry for logical_column_id {}",
                res.logical_column_id
            )));
        }
        if !seen_lcids.contains(&res.logical_column_id) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "resolution references unknown logical_column_id {}",
                res.logical_column_id
            )));
        }
        if !valid_layer_ids.contains(&res.layer_id) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "resolution for logical_column_id {} references unknown layer_id {}",
                res.logical_column_id, res.layer_id
            )));
        }
        if (res.flags & 1) != 0 && !valid_layer_ids.contains(&res.fallback_layer_id) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "resolution for logical_column_id {} references unknown fallback_layer_id {}",
                res.logical_column_id, res.fallback_layer_id
            )));
        }
    }

    // 4. Selection views: unique safe view_name, total_selected_rows <= meta.total_rows,
    //    per-page selected <= live rows, zero-hash sentinel matches page_sel == 0.
    let mut seen_view_names = HashSet::with_capacity(selection_views.len());
    let num_pages = base_pages.page_hashes.len();
    for view in &selection_views {
        if !is_safe_segment(&view.view_name) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "unsafe selection view_name {:?}",
                view.view_name
            )));
        }
        if !seen_view_names.insert(view.view_name.as_str()) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "duplicate selection view_name {:?}",
                view.view_name
            )));
        }
        if view.total_selected_rows > meta.total_rows {
            return Err(Ldv2Error::InvalidFormat(format!(
                "selection view {:?} total_selected_rows {} > snapshot total_rows {}",
                view.view_name, view.total_selected_rows, meta.total_rows
            )));
        }
        for i in 0..num_pages {
            let page_sel = view.view_page_row_prefix[i + 1] - view.view_page_row_prefix[i];
            let page_phys = base_pages.page_row_prefix[i + 1] - base_pages.page_row_prefix[i];
            let page_del = deletion_vector
                .as_ref()
                .map(|dv| dv.del_page_row_prefix[i + 1] - dv.del_page_row_prefix[i])
                .unwrap_or(0);
            let page_live = page_phys.saturating_sub(page_del);
            if page_sel > page_live {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "selection view {:?} page {i} selected rows {page_sel} > live rows {page_live}",
                    view.view_name
                )));
            }
            let is_zero_hash = view.view_page_hashes[i] == [0u8; 32];
            if (page_sel == 0) != is_zero_hash {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "selection view {:?} page {i} hash sentinel mismatch (page_sel={page_sel}, zero_hash={is_zero_hash})",
                    view.view_name
                )));
            }
        }
    }

    Ok((
        header,
        SnapshotRoot {
            tx_id: header.tx_id,
            meta,
            schema,
            resolution,
            base_pages,
            sidecar_layers,
            selection_views,
            storage_namespaces,
            commit_meta,
            deletion_vector,
        },
    ))
}

// =============================================================================
// 2. LDPG Structures & Serialization (Directory Pages)
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirPageHeader {
    pub magic: [u8; 4],
    pub format_major: u16,
    pub format_minor: u16,
    pub min_reader_ver: u16,
    pub flags: u16,
    pub chunk_count: u32,
    pub total_rows: u64,
    pub entry_offsets_off: u64,
    pub entries_off: u64,
    pub trailing_tlv_off: u64,
    pub reserved1: [u8; 12],
    pub header_crc32c: u32,
}

const _: () = {
    assert!(size_of::<DirPageHeader>() == DIR_PAGE_HEADER_SIZE);
    assert!(offset_of!(DirPageHeader, chunk_count) == 12);
    assert!(offset_of!(DirPageHeader, total_rows) == 16);
    assert!(offset_of!(DirPageHeader, trailing_tlv_off) == 40);
    assert!(offset_of!(DirPageHeader, header_crc32c) == 60);
};

impl DirPageHeader {
    #[inline]
    pub const fn is_strict_v1_0(&self) -> bool {
        self.format_major == FORMAT_MAJOR && self.format_minor == FORMAT_MINOR
    }

    #[inline]
    pub const fn omits_spans(&self) -> bool {
        (self.flags & DIR_PAGE_FLAG_OMIT_SPANS) != 0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ChunkDirHeader {
    pub chunk_uuid: [u8; 16],
    pub footer_auth_or_blake3: [u8; 32],
    pub schema_fingerprint: u64,
    pub chunk_bytes: u64,
    pub footer_off: u64,
    pub num_rows: u32,
    pub key_id: u32,
    pub footer_len: u32,
    pub footer_crc32c: u32,
    pub span_count: u32,
    pub zone_map_count: u32,
    pub format_major: u16,
    pub file_flags: u16,
    pub reserved: u32,
}

const _: () = {
    assert!(size_of::<ChunkDirHeader>() == CHUNK_DIR_HEADER_SIZE);
    assert!(offset_of!(ChunkDirHeader, footer_auth_or_blake3) == 16);
    assert!(offset_of!(ChunkDirHeader, schema_fingerprint) == 48);
    assert!(offset_of!(ChunkDirHeader, span_count) == 88);
    assert!(offset_of!(ChunkDirHeader, reserved) == 100);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SidecarChunkDirHeader {
    pub sidecar_uuid: [u8; 16],
    pub base_chunk_uuid: [u8; 16],
    pub footer_auth_or_blake3: [u8; 32],
    pub schema_fingerprint: u64,
    pub chunk_bytes: u64,
    pub footer_off: u64,
    pub num_rows: u32,
    pub key_id: u32,
    pub footer_len: u32,
    pub footer_crc32c: u32,
    pub span_count: u32,
    pub zone_map_count: u32,
    pub format_major: u16,
    pub file_flags: u16,
    pub reserved: u32,
}

const _: () = {
    assert!(size_of::<SidecarChunkDirHeader>() == SIDECAR_CHUNK_DIR_HEADER_SIZE);
    assert!(offset_of!(SidecarChunkDirHeader, base_chunk_uuid) == 16);
    assert!(offset_of!(SidecarChunkDirHeader, footer_auth_or_blake3) == 32);
    assert!(offset_of!(SidecarChunkDirHeader, schema_fingerprint) == 64);
    assert!(offset_of!(SidecarChunkDirHeader, reserved) == 116);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DirSpanEntry {
    pub id: u32,
    pub kind: u8,
    pub codec_id: u8,
    pub codec_param: u8,
    pub stripe_shift: u8,
    pub flags: u16,
    pub physical_elem_dtype_id: u16,
    pub encoding_id: u8,
    pub list_depth: u8,
    pub shape_ndim: u8,
    pub reserved0: u8,
    pub row_stride: u32,
    pub null_count: u32,
    pub region_off: u64,
    pub region_len: u64,
    pub offsets_rel_off: u64,
    pub offsets_len: u64,
    pub data_rel_off: u64,
    pub data_len: u64,
    pub frame_table_rel_off: u64,
    pub total_elements: u64,
    pub uncompressed_bytes: u64,
    pub validity_crc32c: u32,
    pub offsets_crc32c: u32,
    pub frame_table_crc32c: u32,
    pub frame_count: u32,
}

const _: () = {
    assert!(size_of::<DirSpanEntry>() == DIR_SPAN_ENTRY_SIZE);
    assert!(offset_of!(DirSpanEntry, encoding_id) == 12);
    assert!(offset_of!(DirSpanEntry, row_stride) == 16);
    assert!(offset_of!(DirSpanEntry, region_off) == 24);
    assert!(offset_of!(DirSpanEntry, data_rel_off) == 56);
    assert!(offset_of!(DirSpanEntry, total_elements) == 80);
    assert!(offset_of!(DirSpanEntry, validity_crc32c) == 96);
    assert!(offset_of!(DirSpanEntry, frame_count) == 108);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ZoneMapEntry {
    pub column_id: u32,
    pub physical_type_id: u16,
    pub flags: u16,
    pub min: [u8; 8],
    pub max: [u8; 8],
}

const _: () = {
    assert!(size_of::<ZoneMapEntry>() == ZONE_MAP_ENTRY_SIZE);
    assert!(offset_of!(ZoneMapEntry, min) == 8);
    assert!(offset_of!(ZoneMapEntry, max) == 16);
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseChunkDirEntry {
    pub header: ChunkDirHeader,
    pub spans: Vec<DirSpanEntry>,
    pub zone_maps: Vec<ZoneMapEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SidecarChunkDirEntry {
    pub header: SidecarChunkDirHeader,
    pub spans: Vec<DirSpanEntry>,
    pub zone_maps: Vec<ZoneMapEntry>,
}

fn build_spans_and_zone_maps(
    written: &WrittenChunk,
) -> Ldv2Result<(Vec<DirSpanEntry>, Vec<ZoneMapEntry>)> {
    let mut spans = Vec::new();
    let mut zone_maps = Vec::new();

    for g in &written.groups {
        let mut flags = 0u16;
        if g.is_encrypted() {
            flags |= DIR_SPAN_ENCRYPTED;
        }
        if g.has_stripe_crcs() {
            flags |= DIR_SPAN_HAS_STRIPE_CRCS;
        } else if g.frame_table_off != 0 {
            flags |= DIR_SPAN_HAS_FRAME_TABLE;
        }
        if g.align_4k() {
            flags |= DIR_SPAN_ALIGN_4K;
        }
        let data_rel_off = g.data_off.saturating_sub(g.region_off);
        let ft_rel_off = if g.frame_table_off != 0 {
            g.frame_table_off - g.region_off
        } else {
            0
        };
        spans.push(DirSpanEntry {
            id: g.group_id,
            kind: SPAN_KIND_GROUP,
            codec_id: g.codec_id,
            codec_param: g.codec_param,
            stripe_shift: g.stripe_shift,
            flags,
            physical_elem_dtype_id: 0,
            encoding_id: 0,
            list_depth: 0,
            shape_ndim: 0,
            reserved0: 0,
            row_stride: g.row_stride,
            null_count: 0,
            region_off: g.region_off,
            region_len: g.region_len,
            offsets_rel_off: 0,
            offsets_len: 0,
            data_rel_off,
            data_len: g.data_len,
            frame_table_rel_off: ft_rel_off,
            total_elements: written.header.num_rows as u64,
            uncompressed_bytes: g.uncompressed_bytes,
            validity_crc32c: 0,
            offsets_crc32c: 0,
            frame_table_crc32c: g.frame_table_crc32c,
            frame_count: g.frame_count,
        });
    }

    let is_sparse_patch = (written.header.flags & FLAG_SPARSE_PATCH) != 0;
    for c in &written.columns {
        if c.has_zone_map() && !is_sparse_patch {
            let mut zf = 0u16;
            if (c.flags & COL_FLAG_ZONE_HAS_NULLS) != 0 {
                zf |= ZM_FLAG_HAS_NULLS;
            }
            if (c.flags & COL_FLAG_ZONE_ALL_NULL) != 0 {
                zf |= ZM_FLAG_ALL_NULL;
            }
            if (c.flags & COL_FLAG_ZONE_HAS_NAN) != 0 {
                zf |= ZM_FLAG_HAS_NAN;
            }
            zone_maps.push(ZoneMapEntry {
                column_id: c.column_id,
                physical_type_id: c.logical_type_id,
                flags: zf,
                min: c.zone_min,
                max: c.zone_max,
            });
        }
        if c.encoding_id == ENC_PACKED_GROUP_MEMBER {
            continue;
        }
        let mut flags = 0u16;
        if c.is_nullable() {
            flags |= DIR_SPAN_NULLABLE;
        }
        if c.is_encrypted() {
            flags |= DIR_SPAN_ENCRYPTED;
        }
        if c.has_stripe_crcs() {
            flags |= DIR_SPAN_HAS_STRIPE_CRCS;
        } else if c.frame_table_off != 0 {
            flags |= DIR_SPAN_HAS_FRAME_TABLE;
        }
        if c.offsets_off != 0 {
            flags |= DIR_SPAN_HAS_GLOBAL_OFFSETS;
        }
        if c.align_4k() {
            flags |= DIR_SPAN_ALIGN_4K;
        }

        let phys_dtype = if c.logical_type_id == TYPE_FIXED_TENSOR
            || c.logical_type_id == crate::ldv2::format::TYPE_VAR_TENSOR
            || c.logical_type_id == crate::ldv2::format::TYPE_LIST
        {
            c.elem_dtype_id
        } else {
            c.logical_type_id
        };
        let row_stride = compute_dir_span_row_stride(c, &written.shape_table)?;
        let offsets_rel_off = if c.offsets_off != 0 {
            c.offsets_off.saturating_sub(c.region_off)
        } else {
            0
        };
        let data_rel_off = c.data_off.saturating_sub(c.region_off);
        let ft_rel_off = if c.frame_table_off != 0 {
            c.frame_table_off - c.region_off
        } else {
            0
        };
        spans.push(DirSpanEntry {
            id: c.column_id,
            kind: SPAN_KIND_COLUMN,
            codec_id: c.codec_id,
            codec_param: c.codec_param,
            stripe_shift: c.stripe_shift,
            flags,
            physical_elem_dtype_id: phys_dtype,
            encoding_id: c.encoding_id as u8,
            list_depth: c.list_depth,
            shape_ndim: c.shape_ndim,
            reserved0: 0,
            row_stride,
            null_count: c.null_count,
            region_off: c.region_off,
            region_len: c.region_len,
            offsets_rel_off,
            offsets_len: c.offsets_len,
            data_rel_off,
            data_len: c.data_len,
            frame_table_rel_off: ft_rel_off,
            total_elements: c.total_elements,
            uncompressed_bytes: c.uncompressed_bytes,
            validity_crc32c: c.validity_crc32c,
            offsets_crc32c: c.offsets_crc32c,
            frame_table_crc32c: c.frame_table_crc32c,
            frame_count: c.frame_count,
        });
    }

    Ok((spans, zone_maps))
}

/// Builds a `BaseChunkDirEntry` directly from a `WrittenChunk` (zero re-parsing).
pub fn build_base_chunk_dir_entry(written: &WrittenChunk) -> Ldv2Result<BaseChunkDirEntry> {
    let (spans, zone_maps) = build_spans_and_zone_maps(written)?;
    let span_count = u32::try_from(spans.len())
        .map_err(|_| Ldv2Error::InvalidArgument("span_count exceeds u32".into()))?;
    let zone_map_count = u32::try_from(zone_maps.len())
        .map_err(|_| Ldv2Error::InvalidArgument("zone_map_count exceeds u32".into()))?;
    let header = ChunkDirHeader {
        chunk_uuid: written.header.chunk_uuid,
        footer_auth_or_blake3: written.footer_auth_or_blake3,
        schema_fingerprint: written.schema_fingerprint,
        chunk_bytes: written.bytes.len() as u64,
        footer_off: written.footer_off,
        num_rows: written.header.num_rows,
        key_id: written.header.key_id,
        footer_len: written.footer_len,
        footer_crc32c: written.footer_crc32c,
        span_count,
        zone_map_count,
        format_major: written.header.format_major,
        file_flags: written.header.flags,
        reserved: 0,
    };

    Ok(BaseChunkDirEntry {
        header,
        spans,
        zone_maps,
    })
}

/// Builds a `SidecarChunkDirEntry` directly from a sidecar `WrittenChunk` (zero re-parsing).
pub fn build_sidecar_chunk_dir_entry(
    written: &WrittenChunk,
    base_chunk_uuid: [u8; 16],
) -> Ldv2Result<SidecarChunkDirEntry> {
    let (spans, zone_maps) = build_spans_and_zone_maps(written)?;
    let span_count = u32::try_from(spans.len())
        .map_err(|_| Ldv2Error::InvalidArgument("span_count exceeds u32".into()))?;
    let zone_map_count = u32::try_from(zone_maps.len())
        .map_err(|_| Ldv2Error::InvalidArgument("zone_map_count exceeds u32".into()))?;
    let dir_num_rows = if (written.header.flags & FLAG_SPARSE_PATCH) != 0 {
        written
            .sidecar_base_num_rows
            .unwrap_or(written.header.num_rows)
    } else {
        written.header.num_rows
    };
    let header = SidecarChunkDirHeader {
        sidecar_uuid: written.header.chunk_uuid,
        base_chunk_uuid,
        footer_auth_or_blake3: written.footer_auth_or_blake3,
        schema_fingerprint: written.schema_fingerprint,
        chunk_bytes: written.bytes.len() as u64,
        footer_off: written.footer_off,
        num_rows: dir_num_rows,
        key_id: written.header.key_id,
        footer_len: written.footer_len,
        footer_crc32c: written.footer_crc32c,
        span_count,
        zone_map_count,
        format_major: written.header.format_major,
        file_flags: written.header.flags,
        reserved: 0,
    };

    Ok(SidecarChunkDirEntry {
        header,
        spans,
        zone_maps,
    })
}

fn compute_dir_span_row_stride(
    c: &crate::ldv2::format::ColumnDescriptor,
    shape_table: &[u32],
) -> Ldv2Result<u32> {
    match c.encoding_id {
        ENC_FIXED_WIDTH => {
            if c.logical_type_id == TYPE_BOOL {
                return Ok(0); // standalone 1-bit BOOL uses row_idx >> 3
            }
            if c.logical_type_id == TYPE_FIXED_TENSOR {
                let s = (c.shape_off as usize) / 4;
                let shape = &shape_table[s..s + c.shape_ndim as usize];
                let mut elems = 1usize;
                for &d in shape {
                    elems = elems.checked_mul(d as usize).ok_or_else(|| {
                        Ldv2Error::InvalidArgument("tensor shape product overflow".into())
                    })?;
                }
                if c.codec_id == CODEC_BITPACK && !c.is_framed() {
                    let bp = BitpackParam::from_wire(c.codec_param)?;
                    let bp_len = checked_bitpack_encoded_len_param(elems, bp).ok_or_else(|| {
                        Ldv2Error::InvalidArgument("BITPACK row stride overflow".into())
                    })?;
                    u32::try_from(bp_len).map_err(|_| {
                        Ldv2Error::InvalidArgument("BITPACK row stride exceeds u32".into())
                    })
                } else {
                    let w = tensor_row_byte_width(c.elem_dtype_id, elems).ok_or_else(|| {
                        Ldv2Error::InvalidArgument("bad tensor elem_dtype_id or overflow".into())
                    })?;
                    u32::try_from(w).map_err(|_| {
                        Ldv2Error::InvalidArgument("tensor row stride exceeds u32".into())
                    })
                }
            } else if c.codec_id == CODEC_NONE {
                Ok(primitive_byte_width(c.logical_type_id).unwrap_or(0) as u32)
            } else {
                Ok(0)
            }
        }
        ENC_BLOB_REF => Ok(BLOB_REF_ROW_SIZE as u32),
        ENC_VIDEO_SEGMENT => Ok(VIDEO_SEGMENT_ROW_SIZE as u32),
        _ => Ok(0),
    }
}

/// Encodes a base `LDPG` directory page (`IS_SIDECAR_PAGE = 0`) and returns `(bytes, blake3_256)`.
pub fn encode_base_dir_page(entries: &[BaseChunkDirEntry]) -> Ldv2Result<(Vec<u8>, [u8; 32])> {
    encode_base_dir_page_opts(entries, false)
}

/// Encodes a base `LDPG` directory page with optional `DIR_PAGE_FLAG_OMIT_SPANS`.
pub fn encode_base_dir_page_opts(
    entries: &[BaseChunkDirEntry],
    omit_spans: bool,
) -> Ldv2Result<(Vec<u8>, [u8; 32])> {
    let chunk_count = u32::try_from(entries.len())
        .map_err(|_| Ldv2Error::InvalidArgument("chunk_count exceeds u32".into()))?;
    let total_rows: u64 = entries.iter().map(|e| e.header.num_rows as u64).sum();

    let mut offsets = Vec::with_capacity(entries.len() + 1);
    offsets.push(0u32);
    let mut stream = Vec::new();

    for entry in entries {
        let mut hdr = entry.header;
        hdr.span_count = if omit_spans {
            0
        } else {
            u32::try_from(entry.spans.len())
                .map_err(|_| Ldv2Error::InvalidArgument("span_count exceeds u32".into()))?
        };
        hdr.zone_map_count = u32::try_from(entry.zone_maps.len())
            .map_err(|_| Ldv2Error::InvalidArgument("zone_map_count exceeds u32".into()))?;
        write_chunk_dir_header(&mut stream, &hdr);
        if !omit_spans {
            for s in &entry.spans {
                write_dir_span_entry(&mut stream, s);
            }
        }
        for z in &entry.zone_maps {
            write_zone_map_entry(&mut stream, z);
        }
        let off = u32::try_from(stream.len())
            .map_err(|_| Ldv2Error::InvalidArgument("LDPG entry offset exceeds u32".into()))?;
        offsets.push(off);
    }

    let flags = if omit_spans {
        DIR_PAGE_FLAG_OMIT_SPANS
    } else {
        0
    };
    finalize_dir_page(flags, chunk_count, total_rows, &offsets, &stream)
}

/// Encodes a sidecar `LDPG` directory page (`IS_SIDECAR_PAGE = 1`), where `None` slots have
/// `entry_offsets[j] == entry_offsets[j+1]`.
pub fn encode_sidecar_dir_page(
    slots: &[Option<SidecarChunkDirEntry>],
) -> Ldv2Result<(Vec<u8>, [u8; 32])> {
    encode_sidecar_dir_page_opts(slots, false)
}

/// Encodes a sidecar `LDPG` directory page with optional `DIR_PAGE_FLAG_OMIT_SPANS`.
pub fn encode_sidecar_dir_page_opts(
    slots: &[Option<SidecarChunkDirEntry>],
    omit_spans: bool,
) -> Ldv2Result<(Vec<u8>, [u8; 32])> {
    let chunk_count = u32::try_from(slots.len())
        .map_err(|_| Ldv2Error::InvalidArgument("chunk_count exceeds u32".into()))?;
    let total_rows: u64 = slots
        .iter()
        .flatten()
        .map(|e| e.header.num_rows as u64)
        .sum();

    let mut offsets = Vec::with_capacity(slots.len() + 1);
    offsets.push(0u32);
    let mut stream = Vec::new();

    for slot in slots {
        if let Some(entry) = slot {
            let mut hdr = entry.header;
            if hdr.num_rows == u32::MAX {
                return Err(Ldv2Error::InvalidArgument(
                    "SidecarChunkDirHeader num_rows == u32::MAX violates contract invariant".into(),
                ));
            }
            hdr.span_count = if omit_spans {
                0
            } else {
                u32::try_from(entry.spans.len())
                    .map_err(|_| Ldv2Error::InvalidArgument("span_count exceeds u32".into()))?
            };
            hdr.zone_map_count = u32::try_from(entry.zone_maps.len())
                .map_err(|_| Ldv2Error::InvalidArgument("zone_map_count exceeds u32".into()))?;
            write_sidecar_chunk_dir_header(&mut stream, &hdr);
            if !omit_spans {
                for s in &entry.spans {
                    write_dir_span_entry(&mut stream, s);
                }
            }
            for z in &entry.zone_maps {
                write_zone_map_entry(&mut stream, z);
            }
        }
        let off = u32::try_from(stream.len())
            .map_err(|_| Ldv2Error::InvalidArgument("LDPG entry offset exceeds u32".into()))?;
        offsets.push(off);
    }

    let flags = DIR_PAGE_FLAG_IS_SIDECAR
        | if omit_spans {
            DIR_PAGE_FLAG_OMIT_SPANS
        } else {
            0
        };
    finalize_dir_page(flags, chunk_count, total_rows, &offsets, &stream)
}

fn finalize_dir_page(
    flags: u16,
    chunk_count: u32,
    total_rows: u64,
    offsets: &[u32],
    stream: &[u8],
) -> Ldv2Result<(Vec<u8>, [u8; 32])> {
    let entry_offsets_off = DIR_PAGE_HEADER_SIZE as u64;
    let offsets_end = DIR_PAGE_HEADER_SIZE + offsets.len() * 4;
    let entries_off = align_up_usize(offsets_end, 8).unwrap();
    let total_size = entries_off + stream.len() + 4;
    if total_size > MAX_DIR_PAGE_BYTES {
        return Err(Ldv2Error::InvalidArgument(format!(
            "LDPG page size {total_size} exceeds MAX_DIR_PAGE_BYTES ({MAX_DIR_PAGE_BYTES})"
        )));
    }

    let mut buf = Vec::with_capacity(total_size);
    let hdr = DirPageHeader {
        magic: LDPG_MAGIC,
        format_major: FORMAT_MAJOR,
        format_minor: FORMAT_MINOR,
        min_reader_ver: FORMAT_VERSION_U16,
        flags,
        chunk_count,
        total_rows,
        entry_offsets_off,
        entries_off: entries_off as u64,
        trailing_tlv_off: 0,
        reserved1: [0u8; 12],
        header_crc32c: 0,
    };
    write_dir_page_header(&mut buf, &hdr);
    for &o in offsets {
        buf.extend_from_slice(&o.to_le_bytes());
    }
    if entries_off > buf.len() {
        buf.resize(entries_off, 0u8); // deterministic 0x00 inter-gap padding
    }
    buf.extend_from_slice(stream);
    let page_crc = crc32c::crc32c(&buf);
    buf.extend_from_slice(&page_crc.to_le_bytes());

    let hash = blake3_256(&buf);
    Ok((buf, hash))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodedDirPage {
    Base {
        header: DirPageHeader,
        entries: Vec<BaseChunkDirEntry>,
    },
    Sidecar {
        header: DirPageHeader,
        slots: Vec<Option<SidecarChunkDirEntry>>,
    },
}

/// Decodes and fully validates an `LDPG` page (including `header_crc32c`, trailing `page_crc32c`,
/// `MAX_DIR_PAGE_BYTES`, and `0x00` inter-gap padding for deterministic `BLAKE3` hashes).
pub fn decode_dir_page(bytes: &[u8]) -> Ldv2Result<DecodedDirPage> {
    if bytes.len() < DIR_PAGE_HEADER_SIZE + 8 || bytes.len() > MAX_DIR_PAGE_BYTES {
        return Err(Ldv2Error::InvalidFormat(format!(
            "invalid LDPG page length {}",
            bytes.len()
        )));
    }
    let stored_page_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
    let computed_page_crc = crc32c::crc32c(&bytes[..bytes.len() - 4]);
    if stored_page_crc != computed_page_crc {
        return Err(Ldv2Error::Corruption(
            "LDPG trailing page_crc32c mismatch".into(),
        ));
    }
    let header = read_dir_page_header(&bytes[..DIR_PAGE_HEADER_SIZE])?;
    let strict = header.is_strict_v1_0();
    let is_sidecar = (header.flags & DIR_PAGE_FLAG_IS_SIDECAR) != 0;
    let omits_spans = header.omits_spans();

    let cc = header.chunk_count as usize;
    let offs_start = usize::try_from(header.entry_offsets_off)
        .map_err(|_| Ldv2Error::InvalidFormat("LDPG entry_offsets_off overflow".into()))?;
    if offs_start != DIR_PAGE_HEADER_SIZE {
        return Err(Ldv2Error::InvalidFormat(format!(
            "LDPG entry_offsets_off {offs_start} != {DIR_PAGE_HEADER_SIZE}"
        )));
    }
    let offs_len = cc
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Ldv2Error::InvalidFormat("LDPG offsets overflow".into()))?;
    let offs_end = offs_start
        .checked_add(offs_len)
        .ok_or_else(|| Ldv2Error::InvalidFormat("LDPG offsets end overflow".into()))?;
    let expected_entries_off = align_up_usize(offs_end, 8)
        .ok_or_else(|| Ldv2Error::InvalidFormat("LDPG entries_off align overflow".into()))?;
    let page_body_end = bytes.len() - 4;
    let stream_end = if header.trailing_tlv_off != 0 {
        let t_off = usize::try_from(header.trailing_tlv_off)
            .map_err(|_| Ldv2Error::InvalidFormat("LDPG trailing_tlv_off overflow".into()))?;
        if t_off < expected_entries_off || t_off > page_body_end {
            return Err(Ldv2Error::InvalidFormat(
                "LDPG trailing_tlv_off out of bounds".into(),
            ));
        }
        validate_trailing_tlvs(&bytes[t_off..page_body_end])?;
        t_off
    } else {
        page_body_end
    };
    let entries_off = usize::try_from(header.entries_off)
        .map_err(|_| Ldv2Error::InvalidFormat("LDPG entries_off overflow".into()))?;
    if entries_off != expected_entries_off || expected_entries_off > stream_end {
        return Err(Ldv2Error::InvalidFormat("LDPG entries_off invalid".into()));
    }
    // Reject non-zero padding between entry_offsets and entries_off
    if bytes[offs_end..expected_entries_off]
        .iter()
        .any(|&b| b != 0)
    {
        return Err(Ldv2Error::InvalidFormat(
            "non-zero inter-gap padding in LDPG page".into(),
        ));
    }

    let mut offsets = Vec::with_capacity(cc + 1);
    for c in bytes[offs_start..offs_end].as_chunks::<4>().0 {
        offsets.push(u32::from_le_bytes(*c) as usize);
    }
    let stream = &bytes[expected_entries_off..stream_end];
    if offsets[0] != 0 || *offsets.last().unwrap() != stream.len() {
        return Err(Ldv2Error::InvalidFormat(
            "LDPG entry_offsets boundary mismatch".into(),
        ));
    }
    for w in offsets.windows(2) {
        if w[1] < w[0] {
            return Err(Ldv2Error::InvalidFormat(
                "non-monotonic LDPG entry_offsets".into(),
            ));
        }
    }

    if !is_sidecar {
        let mut entries = Vec::with_capacity(cc);
        let mut row_sum = 0u64;
        for w in offsets.windows(2) {
            let slice = &stream[w[0]..w[1]];
            let hdr = read_chunk_dir_header(slice, strict)?;
            if omits_spans && hdr.span_count != 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "LDPG with OMIT_SPANS flag must have span_count == 0".into(),
                ));
            }
            let expected_len = CHUNK_DIR_HEADER_SIZE
                .checked_add((hdr.span_count as usize).saturating_mul(DIR_SPAN_ENTRY_SIZE))
                .and_then(|v| {
                    v.checked_add((hdr.zone_map_count as usize).saturating_mul(ZONE_MAP_ENTRY_SIZE))
                })
                .ok_or_else(|| Ldv2Error::InvalidFormat("LDPG entry size overflow".into()))?;
            if slice.len() != expected_len {
                return Err(Ldv2Error::InvalidFormat(
                    "LDPG base chunk entry length mismatch".into(),
                ));
            }
            let mut pos = CHUNK_DIR_HEADER_SIZE;
            let mut spans = Vec::with_capacity(hdr.span_count as usize);
            for _ in 0..hdr.span_count {
                spans.push(read_dir_span_entry(
                    &slice[pos..pos + DIR_SPAN_ENTRY_SIZE],
                    strict,
                )?);
                pos += DIR_SPAN_ENTRY_SIZE;
            }
            let mut zone_maps = Vec::with_capacity(hdr.zone_map_count as usize);
            for _ in 0..hdr.zone_map_count {
                zone_maps.push(read_zone_map_entry(&slice[pos..pos + ZONE_MAP_ENTRY_SIZE])?);
                pos += ZONE_MAP_ENTRY_SIZE;
            }
            row_sum = row_sum.saturating_add(hdr.num_rows as u64);
            entries.push(BaseChunkDirEntry {
                header: hdr,
                spans,
                zone_maps,
            });
        }
        if row_sum != header.total_rows {
            return Err(Ldv2Error::InvalidFormat(
                "LDPG total_rows disagrees with chunk num_rows sum".into(),
            ));
        }
        Ok(DecodedDirPage::Base { header, entries })
    } else {
        let mut slots = Vec::with_capacity(cc);
        let mut row_sum = 0u64;
        for w in offsets.windows(2) {
            if w[0] == w[1] {
                slots.push(None);
                continue;
            }
            let slice = &stream[w[0]..w[1]];
            let hdr = read_sidecar_chunk_dir_header(slice, strict)?;
            if omits_spans && hdr.span_count != 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "LDPG sidecar with OMIT_SPANS flag must have span_count == 0".into(),
                ));
            }
            let expected_len = SIDECAR_CHUNK_DIR_HEADER_SIZE
                .checked_add((hdr.span_count as usize).saturating_mul(DIR_SPAN_ENTRY_SIZE))
                .and_then(|v| {
                    v.checked_add((hdr.zone_map_count as usize).saturating_mul(ZONE_MAP_ENTRY_SIZE))
                })
                .ok_or_else(|| {
                    Ldv2Error::InvalidFormat("LDPG sidecar entry size overflow".into())
                })?;
            if slice.len() != expected_len {
                return Err(Ldv2Error::InvalidFormat(
                    "LDPG sidecar chunk entry length mismatch".into(),
                ));
            }
            let mut pos = SIDECAR_CHUNK_DIR_HEADER_SIZE;
            let mut spans = Vec::with_capacity(hdr.span_count as usize);
            for _ in 0..hdr.span_count {
                spans.push(read_dir_span_entry(
                    &slice[pos..pos + DIR_SPAN_ENTRY_SIZE],
                    strict,
                )?);
                pos += DIR_SPAN_ENTRY_SIZE;
            }
            let mut zone_maps = Vec::with_capacity(hdr.zone_map_count as usize);
            for _ in 0..hdr.zone_map_count {
                zone_maps.push(read_zone_map_entry(&slice[pos..pos + ZONE_MAP_ENTRY_SIZE])?);
                pos += ZONE_MAP_ENTRY_SIZE;
            }
            row_sum = row_sum.saturating_add(hdr.num_rows as u64);
            slots.push(Some(SidecarChunkDirEntry {
                header: hdr,
                spans,
                zone_maps,
            }));
        }
        if row_sum != header.total_rows {
            return Err(Ldv2Error::InvalidFormat(
                "LDPG sidecar total_rows disagrees with present chunks".into(),
            ));
        }
        Ok(DecodedDirPage::Sidecar { header, slots })
    }
}

// =============================================================================
// 3. LDSV Structures & Serialization (Per-Chunk Roaring Selection Views)
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LdsvHeader {
    pub magic: [u8; 4],
    pub format_major: u16,
    pub format_minor: u16,
    pub min_reader_ver: u16,
    pub flags: u16,
    pub chunk_count: u32,
    pub total_selected_rows: u64,
    pub entries_off: u64,
    pub total_weight_sum: f64,
    pub trailing_tlv_off: u64,
    pub weights_codec: u8,
    pub reserved1: [u8; 11],
    pub header_crc32c: u32,
}

const _: () = {
    assert!(size_of::<LdsvHeader>() == LDSV_HEADER_SIZE);
    assert!(offset_of!(LdsvHeader, chunk_count) == 12);
    assert!(offset_of!(LdsvHeader, total_selected_rows) == 16);
    assert!(offset_of!(LdsvHeader, total_weight_sum) == 32);
    assert!(offset_of!(LdsvHeader, trailing_tlv_off) == 40);
    assert!(offset_of!(LdsvHeader, weights_codec) == 48);
    assert!(offset_of!(LdsvHeader, header_crc32c) == 60);
};

impl LdsvHeader {
    #[inline]
    pub const fn is_strict_v1_0(&self) -> bool {
        self.format_major == FORMAT_MAJOR && self.format_minor == FORMAT_MINOR
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChunkSelEntry {
    pub chunk_uuid: [u8; 16],
    pub chunk_surviving_rows: u32,
    pub bitmap_len: u32,
    pub chunk_weight_sum: f64,
    pub bitmap_off: u64,
    pub weights_off: u64,
    pub weights_len: u32,
    pub reserved: u32,
}

const _: () = {
    assert!(size_of::<ChunkSelEntry>() == CHUNK_SEL_ENTRY_SIZE);
    assert!(offset_of!(ChunkSelEntry, bitmap_off) == 32);
    assert!(offset_of!(ChunkSelEntry, weights_off) == 40);
    assert!(offset_of!(ChunkSelEntry, weights_len) == 48);
};

#[derive(Clone, Debug)]
pub struct ChunkSelectionInput {
    pub chunk_uuid: [u8; 16],
    pub bitmap: RoaringBitmap,
    pub weights: Option<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct DecodedSelectionPage {
    pub header: LdsvHeader,
    pub chunks: Vec<ChunkSelectionInput>,
    pub chunk_weight_sums: Vec<f64>,
}

/// Encodes an `LDSV` selection page using raw `f32` weights (`weights_codec = 0`, omitting 0-row chunks).
pub fn encode_ldsv_page(
    chunks: &[ChunkSelectionInput],
    has_weights: bool,
) -> Ldv2Result<(Vec<u8>, [u8; 32])> {
    encode_ldsv_page_with_codec(chunks, has_weights, LDSV_WEIGHTS_F32)
}

/// Encodes an `LDSV` selection page with an explicit `weights_codec` (`0=f32`, `1=f16`,
/// `2=chunk-uniform f32`, `3=ZSTD f32`).
pub fn encode_ldsv_page_with_codec(
    chunks: &[ChunkSelectionInput],
    has_weights: bool,
    weights_codec: u8,
) -> Ldv2Result<(Vec<u8>, [u8; 32])> {
    if !has_weights && weights_codec != LDSV_WEIGHTS_F32 {
        return Err(Ldv2Error::InvalidArgument(
            "weights_codec must be 0 when has_weights is false".into(),
        ));
    }
    if weights_codec > LDSV_WEIGHTS_ZSTD_F32 {
        return Err(Ldv2Error::InvalidArgument(format!(
            "unsupported LDSV weights_codec {weights_codec}"
        )));
    }
    let mut seen_uuids = HashSet::new();
    let mut active = Vec::new();
    for ch in chunks {
        if !seen_uuids.insert(ch.chunk_uuid) {
            return Err(Ldv2Error::InvalidArgument(
                "duplicate chunk_uuid in LDSV page".into(),
            ));
        }
        if ch.bitmap.is_empty() {
            continue; // 0-row chunks are omitted
        }
        if has_weights {
            let w = ch.weights.as_ref().ok_or_else(|| {
                Ldv2Error::InvalidArgument(
                    "HAS_WEIGHTS requires weights for every surviving chunk".into(),
                )
            })?;
            if w.len() as u64 != ch.bitmap.len() {
                return Err(Ldv2Error::InvalidArgument(
                    "weights len != Roaring bitmap cardinality".into(),
                ));
            }
            if w.iter().any(|&x| !x.is_finite() || x < 0.0) {
                return Err(Ldv2Error::InvalidArgument(
                    "LDSV weights must be finite >= 0.0".into(),
                ));
            }
            if weights_codec == LDSV_WEIGHTS_UNIFORM_F32 {
                let first = w[0];
                if w.iter().any(|&x| x.to_bits() != first.to_bits()) {
                    return Err(Ldv2Error::InvalidArgument(
                        "LDSV_WEIGHTS_UNIFORM_F32 requires identical weights per chunk".into(),
                    ));
                }
            }
        }
        active.push(ch);
    }

    let entries_start = LDSV_HEADER_SIZE;
    let data_start = entries_start
        .checked_add(
            active
                .len()
                .checked_mul(CHUNK_SEL_ENTRY_SIZE)
                .ok_or_else(|| Ldv2Error::InvalidArgument("LDSV entries size overflow".into()))?,
        )
        .ok_or_else(|| Ldv2Error::InvalidArgument("LDSV data_start overflow".into()))?;
    let mut entries = Vec::with_capacity(active.len());
    let mut data_buf = Vec::new();
    let mut total_rows = 0u64;
    let mut total_weight = 0.0f64;
    let mut decoded_weight_bytes = 0usize;

    for ch in active {
        let surv = u32::try_from(ch.bitmap.len()).map_err(|_| {
            Ldv2Error::InvalidArgument("LDSV chunk surviving rows exceed u32".into())
        })?;
        total_rows += surv as u64;
        if has_weights {
            // Mirror `decode_ldsv_page`'s anti-DoS expanded-weight cap so an unreadable page can never be committed.
            let entry_bytes = (surv as usize).checked_mul(4).ok_or_else(|| {
                Ldv2Error::InvalidArgument("LDSV decoded weights size overflow".into())
            })?;
            decoded_weight_bytes =
                decoded_weight_bytes
                    .checked_add(entry_bytes)
                    .ok_or_else(|| {
                        Ldv2Error::InvalidArgument(
                            "LDSV cumulative decoded weights size overflow".into(),
                        )
                    })?;
            if decoded_weight_bytes > MAX_LDSV_PAGE_BYTES {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "LDSV cumulative decoded weights ({decoded_weight_bytes} B) exceed MAX_LDSV_PAGE_BYTES ({MAX_LDSV_PAGE_BYTES} B)"
                )));
            }
        }

        let bitmap_off = data_start
            .checked_add(data_buf.len())
            .ok_or_else(|| Ldv2Error::InvalidArgument("LDSV bitmap_off overflow".into()))?
            as u64;
        let mut bm_bytes = Vec::new();
        ch.bitmap
            .serialize_into(&mut bm_bytes)
            .map_err(|e| Ldv2Error::Io(format!("Roaring serialize failed: {e}")))?;
        let bitmap_len = u32::try_from(bm_bytes.len())
            .map_err(|_| Ldv2Error::InvalidArgument("LDSV bitmap_len exceeds u32".into()))?;
        data_buf.extend_from_slice(&bm_bytes);

        let (weights_off, weights_len, chunk_weight_sum) = if has_weights {
            let cur_pos = data_start
                .checked_add(data_buf.len())
                .ok_or_else(|| Ldv2Error::InvalidArgument("LDSV weights offset overflow".into()))?;
            let aligned_pos = align_up_usize(cur_pos, 4)
                .ok_or_else(|| Ldv2Error::InvalidArgument("LDSV weights align overflow".into()))?;
            let pad = aligned_pos - cur_pos;
            if pad > 0 {
                data_buf.resize(data_buf.len() + pad, 0u8);
            }
            let woff = aligned_pos as u64;
            let ws = ch.weights.as_ref().unwrap();
            let (encoded_bytes, sum): (Vec<u8>, f64) = match weights_codec {
                LDSV_WEIGHTS_F32 => {
                    let mut b = Vec::with_capacity(ws.len() * 4);
                    let mut s = 0.0f64;
                    for &w in ws {
                        s += w as f64;
                        b.extend_from_slice(&w.to_le_bytes());
                    }
                    (b, s)
                }
                LDSV_WEIGHTS_F16 => {
                    let mut b = Vec::with_capacity(ws.len() * 2);
                    let mut s = 0.0f64;
                    for &w in ws {
                        let bits = f32_to_f16_bits(w);
                        let q = f16_to_f32(bits);
                        if !q.is_finite() || q < 0.0 {
                            return Err(Ldv2Error::InvalidArgument(
                                "LDSV weight overflows IEEE f16".into(),
                            ));
                        }
                        s += q as f64;
                        b.extend_from_slice(&bits.to_le_bytes());
                    }
                    (b, s)
                }
                LDSV_WEIGHTS_UNIFORM_F32 => {
                    let w0 = ws[0];
                    let s = (w0 as f64) * (ws.len() as f64);
                    (w0.to_le_bytes().to_vec(), s)
                }
                LDSV_WEIGHTS_ZSTD_F32 => {
                    let mut raw = Vec::with_capacity(ws.len() * 4);
                    let mut s = 0.0f64;
                    for &w in ws {
                        s += w as f64;
                        raw.extend_from_slice(&w.to_le_bytes());
                    }
                    let zstd_bytes = zstd_compress_tls(&raw, 3)
                        .map_err(|e| Ldv2Error::Io(format!("ZSTD weights compress failed: {e}")))?;
                    (zstd_bytes, s)
                }
                _ => unreachable!(),
            };
            let wlen = u32::try_from(encoded_bytes.len())
                .map_err(|_| Ldv2Error::InvalidArgument("LDSV weights_len exceeds u32".into()))?;
            data_buf.extend_from_slice(&encoded_bytes);
            total_weight += sum;
            (woff, wlen, sum)
        } else {
            (0u64, 0u32, 0.0f64)
        };

        entries.push(ChunkSelEntry {
            chunk_uuid: ch.chunk_uuid,
            chunk_surviving_rows: surv,
            bitmap_len,
            chunk_weight_sum,
            bitmap_off,
            weights_off,
            weights_len,
            reserved: 0,
        });
    }

    let total_size = data_start
        .checked_add(data_buf.len())
        .and_then(|n| n.checked_add(4))
        .ok_or_else(|| Ldv2Error::InvalidArgument("LDSV total size overflow".into()))?;
    if total_size > MAX_LDSV_PAGE_BYTES {
        return Err(Ldv2Error::InvalidArgument(format!(
            "LDSV page size {total_size} exceeds MAX_LDSV_PAGE_BYTES ({MAX_LDSV_PAGE_BYTES})"
        )));
    }

    let hdr = LdsvHeader {
        magic: LDSV_MAGIC,
        format_major: FORMAT_MAJOR,
        format_minor: FORMAT_MINOR,
        min_reader_ver: FORMAT_VERSION_U16,
        flags: if has_weights {
            LDSV_FLAG_HAS_WEIGHTS
        } else {
            0
        },
        chunk_count: entries.len() as u32,
        total_selected_rows: total_rows,
        entries_off: LDSV_HEADER_SIZE as u64,
        total_weight_sum: total_weight,
        trailing_tlv_off: 0,
        weights_codec: if has_weights { weights_codec } else { 0 },
        reserved1: [0u8; 11],
        header_crc32c: 0,
    };

    let mut out = Vec::with_capacity(total_size);
    write_ldsv_header(&mut out, &hdr);
    for e in &entries {
        write_chunk_sel_entry(&mut out, e);
    }
    out.extend_from_slice(&data_buf);
    let page_crc = crc32c::crc32c(&out);
    out.extend_from_slice(&page_crc.to_le_bytes());

    let hash = blake3_256(&out);
    Ok((out, hash))
}

/// Decodes and validates an `LDSV` page with full anti-DoS checks (`MAX_LDSV_PAGE_BYTES`,
/// unique `chunk_uuid`s, non-overlapping bitmap/weight spans, `bitmap.len() == chunk_surviving_rows`,
/// weight codec decoding, `chunk_weight_sum` & `total_weight_sum` integrity checks, and when
/// `base_chunk_rows` is supplied, `bitmap.max() < base_chunk.num_rows`).
pub fn decode_ldsv_page(
    bytes: &[u8],
    base_chunk_rows: Option<&HashMap<[u8; 16], u32>>,
) -> Ldv2Result<DecodedSelectionPage> {
    if bytes.len() < LDSV_HEADER_SIZE + 4 || bytes.len() > MAX_LDSV_PAGE_BYTES {
        return Err(Ldv2Error::InvalidFormat(format!(
            "invalid LDSV page length {}",
            bytes.len()
        )));
    }
    let stored_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
    if crc32c::crc32c(&bytes[..bytes.len() - 4]) != stored_crc {
        return Err(Ldv2Error::Corruption(
            "LDSV trailing page_crc32c mismatch".into(),
        ));
    }
    let header = read_ldsv_header(&bytes[..LDSV_HEADER_SIZE])?;
    let strict = header.is_strict_v1_0();
    let has_weights = (header.flags & LDSV_FLAG_HAS_WEIGHTS) != 0;
    if !has_weights && (header.weights_codec != 0 || header.total_weight_sum != 0.0) {
        return Err(Ldv2Error::InvalidFormat(
            "LDSV without HAS_WEIGHTS must have weights_codec == 0 and total_weight_sum == 0.0"
                .into(),
        ));
    }
    let entries_off = usize::try_from(header.entries_off)
        .map_err(|_| Ldv2Error::InvalidFormat("LDSV entries_off overflow".into()))?;
    if entries_off != LDSV_HEADER_SIZE {
        return Err(Ldv2Error::InvalidFormat(format!(
            "LDSV entries_off {} != {LDSV_HEADER_SIZE}",
            header.entries_off
        )));
    }

    let cc = header.chunk_count as usize;
    let entries_end = LDSV_HEADER_SIZE
        .checked_add(
            cc.checked_mul(CHUNK_SEL_ENTRY_SIZE)
                .ok_or_else(|| Ldv2Error::InvalidFormat("LDSV entries overflow".into()))?,
        )
        .ok_or_else(|| Ldv2Error::InvalidFormat("LDSV entries_end overflow".into()))?;
    let page_body_end = bytes.len() - 4;
    let payload_end = if header.trailing_tlv_off != 0 {
        let t_off = usize::try_from(header.trailing_tlv_off)
            .map_err(|_| Ldv2Error::InvalidFormat("LDSV trailing_tlv_off overflow".into()))?;
        if t_off < entries_end || t_off > page_body_end {
            return Err(Ldv2Error::InvalidFormat(
                "LDSV trailing_tlv_off out of bounds".into(),
            ));
        }
        validate_trailing_tlvs(&bytes[t_off..page_body_end])?;
        t_off
    } else {
        page_body_end
    };
    if entries_end > payload_end {
        return Err(Ldv2Error::InvalidFormat(
            "truncated LDSV ChunkSelEntry[]".into(),
        ));
    }

    let mut seen_uuids = HashSet::with_capacity(cc);
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let mut chunks = Vec::with_capacity(cc);
    let mut chunk_weight_sums = Vec::with_capacity(cc);
    let mut row_sum = 0u64;
    let mut total_weight_acc = 0.0f64;
    let mut decoded_weight_bytes: usize = 0;

    for i in 0..cc {
        let base = LDSV_HEADER_SIZE + i * CHUNK_SEL_ENTRY_SIZE;
        let e = read_chunk_sel_entry(&bytes[base..base + CHUNK_SEL_ENTRY_SIZE], strict)?;
        if !seen_uuids.insert(e.chunk_uuid) {
            return Err(Ldv2Error::InvalidFormat(
                "duplicate chunk_uuid in LDSV page".into(),
            ));
        }
        if e.chunk_surviving_rows == 0 {
            return Err(Ldv2Error::InvalidFormat(
                "0-row chunk MUST be omitted from LDSV".into(),
            ));
        }
        let bm_end = e
            .bitmap_off
            .checked_add(e.bitmap_len as u64)
            .ok_or_else(|| Ldv2Error::InvalidFormat("LDSV bitmap_off overflow".into()))?;
        if e.bitmap_off < entries_end as u64 || bm_end > payload_end as u64 {
            return Err(Ldv2Error::InvalidFormat(
                "LDSV bitmap span out of bounds".into(),
            ));
        }
        spans.push((e.bitmap_off, bm_end));

        let mut bm_cur = std::io::Cursor::new(&bytes[e.bitmap_off as usize..bm_end as usize]);
        let bm = RoaringBitmap::deserialize_from(&mut bm_cur)
            .map_err(|err| Ldv2Error::InvalidFormat(format!("bad Roaring bitmap: {err}")))?;
        if bm_cur.position() as usize != e.bitmap_len as usize {
            return Err(Ldv2Error::InvalidFormat(format!(
                "LDSV Roaring bitmap trailing bytes: consumed {} != bitmap_len {}",
                bm_cur.position(),
                e.bitmap_len
            )));
        }
        if bm.len() != e.chunk_surviving_rows as u64 {
            return Err(Ldv2Error::InvalidFormat(format!(
                "LDSV Roaring cardinality {} != chunk_surviving_rows {}",
                bm.len(),
                e.chunk_surviving_rows
            )));
        }
        if let Some(map) = base_chunk_rows {
            let Some(&nrows) = map.get(&e.chunk_uuid) else {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "LDSV references unknown base chunk_uuid {}",
                    uuid_to_hex(&e.chunk_uuid)
                )));
            };
            if let Some(mx) = bm.max() {
                if mx >= nrows {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "LDSV Roaring max row {mx} >= base_chunk.num_rows {nrows}"
                    )));
                }
            }
        }

        let weights = if has_weights {
            if e.weights_off % 4 != 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "LDSV weights_off not 4-byte aligned".into(),
                ));
            }
            let w_end = e
                .weights_off
                .checked_add(e.weights_len as u64)
                .ok_or_else(|| Ldv2Error::InvalidFormat("LDSV weights_off overflow".into()))?;
            if e.weights_off < entries_end as u64 || w_end > payload_end as u64 {
                return Err(Ldv2Error::InvalidFormat(
                    "LDSV weights span out of bounds".into(),
                ));
            }
            spans.push((e.weights_off, w_end));
            let wslice = &bytes[e.weights_off as usize..w_end as usize];
            let nrows = e.chunk_surviving_rows as usize;
            let codec_name = match header.weights_codec {
                LDSV_WEIGHTS_F32 => "F32",
                LDSV_WEIGHTS_F16 => "F16",
                LDSV_WEIGHTS_UNIFORM_F32 => "UNIFORM_F32",
                LDSV_WEIGHTS_ZSTD_F32 => "ZSTD_F32",
                other => {
                    return Err(Ldv2Error::UnsupportedFeature(format!(
                        "unsupported LDSV weights_codec {other}"
                    )))
                }
            };
            let entry_bytes = nrows.checked_mul(4).ok_or_else(|| {
                Ldv2Error::InvalidFormat(format!("LDSV {codec_name} decoded weights size overflow"))
            })?;
            decoded_weight_bytes =
                decoded_weight_bytes
                    .checked_add(entry_bytes)
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat(format!(
                            "LDSV {codec_name} cumulative decoded weights size overflow"
                        ))
                    })?;
            if decoded_weight_bytes > MAX_LDSV_PAGE_BYTES {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "LDSV {codec_name} cumulative decoded weights ({decoded_weight_bytes} B) exceed MAX_LDSV_PAGE_BYTES ({MAX_LDSV_PAGE_BYTES} B)"
                )));
            }
            let ws: Vec<f32> = match header.weights_codec {
                LDSV_WEIGHTS_F32 => {
                    if nrows.checked_mul(4) != Some(wslice.len()) {
                        return Err(Ldv2Error::InvalidFormat(
                            "LDSV F32 weights_len mismatch".into(),
                        ));
                    }
                    let mut out = Vec::with_capacity(nrows);
                    for c in wslice.as_chunks::<4>().0 {
                        let v = f32::from_le_bytes(*c);
                        if !v.is_finite() || v < 0.0 {
                            return Err(Ldv2Error::InvalidFormat(
                                "LDSV weight is non-finite or negative".into(),
                            ));
                        }
                        out.push(v);
                    }
                    out
                }
                LDSV_WEIGHTS_F16 => {
                    if nrows.checked_mul(2) != Some(wslice.len()) {
                        return Err(Ldv2Error::InvalidFormat(
                            "LDSV F16 weights_len mismatch".into(),
                        ));
                    }
                    let mut out = Vec::with_capacity(nrows);
                    for c in wslice.as_chunks::<2>().0 {
                        let v = f16_to_f32(u16::from_le_bytes(*c));
                        if !v.is_finite() || v < 0.0 {
                            return Err(Ldv2Error::InvalidFormat(
                                "LDSV f16 weight is non-finite or negative".into(),
                            ));
                        }
                        out.push(v);
                    }
                    out
                }
                LDSV_WEIGHTS_UNIFORM_F32 => {
                    if wslice.len() != 4 {
                        return Err(Ldv2Error::InvalidFormat(
                            "LDSV UNIFORM_F32 weights_len must be 4".into(),
                        ));
                    }
                    let v = f32::from_le_bytes(wslice.try_into().unwrap());
                    if !v.is_finite() || v < 0.0 {
                        return Err(Ldv2Error::InvalidFormat(
                            "LDSV uniform weight is non-finite or negative".into(),
                        ));
                    }
                    vec![v; nrows]
                }
                LDSV_WEIGHTS_ZSTD_F32 => {
                    let raw = decompress_frame(
                        CODEC_ZSTD,
                        0,
                        None,
                        wslice,
                        entry_bytes,
                        MAX_LDSV_PAGE_BYTES,
                    )?;
                    let mut out = Vec::with_capacity(nrows);
                    for c in raw.as_chunks::<4>().0 {
                        let v = f32::from_le_bytes(*c);
                        if !v.is_finite() || v < 0.0 {
                            return Err(Ldv2Error::InvalidFormat(
                                "LDSV ZSTD weight is non-finite or negative".into(),
                            ));
                        }
                        out.push(v);
                    }
                    out
                }
                _ => unreachable!(),
            };
            let actual_chunk_sum: f64 = ws.iter().map(|&x| x as f64).sum();
            let tol = 1e-5 * actual_chunk_sum.max(1.0);
            if (actual_chunk_sum - e.chunk_weight_sum).abs() > tol {
                return Err(Ldv2Error::Corruption(format!(
                    "LDSV chunk_weight_sum mismatch: header {} != actual {}",
                    e.chunk_weight_sum, actual_chunk_sum
                )));
            }
            total_weight_acc += e.chunk_weight_sum;
            chunk_weight_sums.push(e.chunk_weight_sum);
            Some(ws)
        } else {
            if e.weights_off != 0 || e.weights_len != 0 || e.chunk_weight_sum != 0.0 {
                return Err(Ldv2Error::InvalidFormat(
                    "LDSV weights_off/weights_len/chunk_weight_sum must be 0 when !HAS_WEIGHTS"
                        .into(),
                ));
            }
            chunk_weight_sums.push(0.0);
            None
        };

        row_sum = row_sum.saturating_add(e.chunk_surviving_rows as u64);
        chunks.push(ChunkSelectionInput {
            chunk_uuid: e.chunk_uuid,
            bitmap: bm,
            weights,
        });
    }

    if row_sum != header.total_selected_rows {
        return Err(Ldv2Error::InvalidFormat(
            "LDSV total_selected_rows mismatch".into(),
        ));
    }
    if has_weights {
        let tol = 1e-5 * total_weight_acc.max(1.0);
        if (total_weight_acc - header.total_weight_sum).abs() > tol {
            return Err(Ldv2Error::Corruption(format!(
                "LDSV total_weight_sum mismatch: header {} != sum {}",
                header.total_weight_sum, total_weight_acc
            )));
        }
    }

    spans.sort_unstable();
    for w in spans.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(Ldv2Error::InvalidFormat(
                "overlapping bitmap/weights spans in LDSV page".into(),
            ));
        }
    }

    Ok(DecodedSelectionPage {
        header,
        chunks,
        chunk_weight_sums,
    })
}

// =============================================================================
// Wire Codec Helpers
// =============================================================================

fn write_len_str(out: &mut Vec<u8>, s: &str) -> Ldv2Result<()> {
    let len = u32::try_from(s.len())
        .map_err(|_| Ldv2Error::InvalidArgument("string exceeds u32".into()))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Ldv2Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| Ldv2Error::InvalidFormat("cursor overflow".into()))?;
        if end > self.data.len() {
            return Err(Ldv2Error::InvalidFormat(
                "unexpected EOF in LDSM TLV".into(),
            ));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn read_u8(&mut self) -> Ldv2Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn read_u16(&mut self) -> Ldv2Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Ldv2Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Ldv2Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Ldv2Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_bytes16(&mut self) -> Ldv2Result<[u8; 16]> {
        Ok(self.take(16)?.try_into().unwrap())
    }
    fn read_bytes32(&mut self) -> Ldv2Result<[u8; 32]> {
        Ok(self.take(32)?.try_into().unwrap())
    }
    fn read_str(&mut self) -> Ldv2Result<String> {
        let len = self.read_u32()? as usize;
        let b = self.take(len)?;
        std::str::from_utf8(b)
            .map(|s| s.to_string())
            .map_err(|_| Ldv2Error::InvalidFormat("invalid UTF-8 in LDSM string".into()))
    }
    fn ensure_eof(&self) -> Ldv2Result<()> {
        if self.pos != self.data.len() {
            return Err(Ldv2Error::InvalidFormat(
                "trailing bytes in LDSM TLV".into(),
            ));
        }
        Ok(())
    }
}

fn decode_snapshot_meta(data: &[u8]) -> Ldv2Result<SnapshotMeta> {
    let mut c = Cursor::new(data);
    let snapshot_id = c.read_str()?;
    let seq = c.read_u64()?;
    let parent_count = c.read_u8()?;
    if parent_count > 2 {
        return Err(Ldv2Error::InvalidFormat("parent_count > 2".into()));
    }
    let mut parent_snapshot_ids = Vec::with_capacity(parent_count as usize);
    for _ in 0..parent_count {
        parent_snapshot_ids.push(c.read_str()?);
    }
    let has_rb = c.read_u8()?;
    let rollback_of_snapshot_id = match has_rb {
        0 => None,
        1 => Some(c.read_str()?),
        _ => {
            return Err(Ldv2Error::InvalidFormat(
                "invalid has_rollback_of byte".into(),
            ))
        }
    };
    let created_at_unix_ms = c.read_u64()?;
    let total_rows = c.read_u64()?;
    let total_chunks = c.read_u64()?;
    let total_base_bytes = c.read_u64()?;
    let next_column_id = c.read_u32()?;
    c.ensure_eof()?;
    Ok(SnapshotMeta {
        snapshot_id,
        seq,
        parent_snapshot_ids,
        rollback_of_snapshot_id,
        created_at_unix_ms,
        total_rows,
        total_chunks,
        total_base_bytes,
        next_column_id,
    })
}

fn decode_logical_schema(data: &[u8]) -> Ldv2Result<LogicalSchema> {
    let mut c = Cursor::new(data);
    let col_count = c.read_u32()? as usize;
    if col_count > data.len() / 24 {
        return Err(Ldv2Error::InvalidFormat(
            "implausible LDSM col_count".into(),
        ));
    }
    let mut columns = Vec::with_capacity(col_count);
    for _ in 0..col_count {
        let column_uuid = c.read_bytes16()?;
        let logical_column_id = c.read_u32()?;
        let name = c.read_str()?;
        let logical_type_id = c.read_u16()?;
        let elem_dtype_id = c.read_u16()?;
        let flags = c.read_u16()?;
        let list_depth = c.read_u8()?;
        let ndim = c.read_u8()? as usize;
        if ndim > 8 {
            return Err(Ldv2Error::InvalidFormat("LDSM column ndim > 8".into()));
        }
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(c.read_u32()?);
        }
        let def_len = c.read_u32()? as usize;
        let default_value_bytes = c.take(def_len)?.to_vec();
        columns.push(LogicalColumn {
            column_uuid,
            logical_column_id,
            name,
            logical_type_id,
            elem_dtype_id,
            flags,
            list_depth,
            shape,
            default_value_bytes,
        });
    }
    let group_layouts_json = c.read_str()?;
    let pytree_spec_json = c.read_str()?;
    c.ensure_eof()?;
    Ok(LogicalSchema {
        columns,
        group_layouts_json,
        pytree_spec_json,
    })
}

fn decode_column_resolution(data: &[u8]) -> Ldv2Result<Vec<ColumnResolution>> {
    let mut c = Cursor::new(data);
    let count = c.read_u32()? as usize;
    if count > data.len() / 22 {
        return Err(Ldv2Error::InvalidFormat(
            "implausible resolution count".into(),
        ));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(ColumnResolution {
            logical_column_id: c.read_u32()?,
            layer_id: c.read_u32()?,
            file_local_column_id: c.read_u32()?,
            flags: c.read_u16()?,
            fallback_layer_id: c.read_u32()?,
            fallback_file_local_column_id: c.read_u32()?,
        });
    }
    c.ensure_eof()?;
    Ok(out)
}

fn decode_base_page_table(data: &[u8]) -> Ldv2Result<BasePageTable> {
    let mut c = Cursor::new(data);
    let num_pages = c.read_u32()? as usize;
    let expected = num_pages
        .checked_add(1)
        .and_then(|n| n.checked_mul(16))
        .and_then(|a| num_pages.checked_mul(32).and_then(|b| a.checked_add(b)))
        .and_then(|s| s.checked_add(4))
        .ok_or_else(|| Ldv2Error::InvalidFormat("BASE_PAGE_TABLE size overflow".into()))?;
    if data.len() != expected {
        return Err(Ldv2Error::InvalidFormat(
            "BASE_PAGE_TABLE byte len mismatch".into(),
        ));
    }
    let mut page_row_prefix = Vec::with_capacity(num_pages + 1);
    for _ in 0..=num_pages {
        page_row_prefix.push(c.read_u64()?);
    }
    if page_row_prefix[0] != 0 {
        return Err(Ldv2Error::InvalidFormat(
            "BASE_PAGE_TABLE page_row_prefix[0] must be 0".into(),
        ));
    }
    for w in page_row_prefix.windows(2) {
        if w[1] < w[0] {
            return Err(Ldv2Error::InvalidFormat(
                "non-monotonic page_row_prefix".into(),
            ));
        }
    }
    let mut page_chunk_prefix = Vec::with_capacity(num_pages + 1);
    for _ in 0..=num_pages {
        page_chunk_prefix.push(c.read_u64()?);
    }
    if page_chunk_prefix[0] != 0 {
        return Err(Ldv2Error::InvalidFormat(
            "BASE_PAGE_TABLE page_chunk_prefix[0] must be 0".into(),
        ));
    }
    for w in page_chunk_prefix.windows(2) {
        if w[1] < w[0] {
            return Err(Ldv2Error::InvalidFormat(
                "non-monotonic page_chunk_prefix".into(),
            ));
        }
    }
    let mut page_hashes = Vec::with_capacity(num_pages);
    for _ in 0..num_pages {
        page_hashes.push(c.read_bytes32()?);
    }
    c.ensure_eof()?;
    Ok(BasePageTable {
        page_row_prefix,
        page_chunk_prefix,
        page_hashes,
    })
}

fn decode_sidecar_layers(data: &[u8], num_pages: usize) -> Ldv2Result<Vec<SidecarLayerEntry>> {
    let mut c = Cursor::new(data);
    let count = c.read_u32()? as usize;
    if count > data.len() / 20 {
        return Err(Ldv2Error::InvalidFormat(
            "implausible sidecar layer count".into(),
        ));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let layer_id = c.read_u32()?;
        let layer_name = c.read_str()?;
        let base_snapshot_id = c.read_str()?;
        let total_bytes = c.read_u64()?;
        let req_bytes = num_pages
            .checked_mul(32)
            .ok_or_else(|| Ldv2Error::InvalidFormat("sidecar page count overflow".into()))?;
        if req_bytes > c.data.len().saturating_sub(c.pos) {
            return Err(Ldv2Error::InvalidFormat(
                "truncated sidecar layer page hashes".into(),
            ));
        }
        let mut hashes = Vec::with_capacity(num_pages);
        for _ in 0..num_pages {
            hashes.push(c.read_bytes32()?);
        }
        out.push(SidecarLayerEntry {
            layer_id,
            layer_name,
            base_snapshot_id,
            total_bytes,
            sidecar_page_hashes: hashes,
        });
    }
    c.ensure_eof()?;
    Ok(out)
}

fn decode_selection_views(data: &[u8], num_pages: usize) -> Ldv2Result<Vec<SelectionViewEntry>> {
    let mut c = Cursor::new(data);
    let count = c.read_u32()? as usize;
    if count > data.len() / 20 {
        return Err(Ldv2Error::InvalidFormat(
            "implausible selection view count".into(),
        ));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let view_name = c.read_str()?;
        let parent_view = c.read_str()?;
        let total_selected_rows = c.read_u64()?;
        let predicate_desc = c.read_str()?;
        let req_bytes = (num_pages + 1)
            .checked_mul(16)
            .and_then(|a| num_pages.checked_mul(32).and_then(|b| a.checked_add(b)))
            .ok_or_else(|| Ldv2Error::InvalidFormat("selection view page count overflow".into()))?;
        if req_bytes > c.data.len().saturating_sub(c.pos) {
            return Err(Ldv2Error::InvalidFormat(
                "truncated selection view prefix/hashes".into(),
            ));
        }
        let mut view_page_row_prefix = Vec::with_capacity(num_pages + 1);
        for _ in 0..=num_pages {
            view_page_row_prefix.push(c.read_u64()?);
        }
        if view_page_row_prefix[0] != 0
            || view_page_row_prefix.windows(2).any(|w| w[1] < w[0])
            || *view_page_row_prefix.last().unwrap() != total_selected_rows
        {
            return Err(Ldv2Error::InvalidFormat(
                "invalid or non-monotonic view_page_row_prefix".into(),
            ));
        }
        let mut view_page_weight_prefix = Vec::with_capacity(num_pages + 1);
        for _ in 0..=num_pages {
            let w = c.read_f64()?;
            if !w.is_finite() || w < 0.0 {
                return Err(Ldv2Error::InvalidFormat(
                    "invalid view_page_weight_prefix entry".into(),
                ));
            }
            view_page_weight_prefix.push(w);
        }
        if view_page_weight_prefix[0] != 0.0
            || view_page_weight_prefix.windows(2).any(|w| w[1] < w[0])
        {
            return Err(Ldv2Error::InvalidFormat(
                "non-monotonic view_page_weight_prefix".into(),
            ));
        }
        let mut hashes = Vec::with_capacity(num_pages);
        for _ in 0..num_pages {
            hashes.push(c.read_bytes32()?);
        }
        out.push(SelectionViewEntry {
            view_name,
            parent_view,
            total_selected_rows,
            predicate_desc,
            view_page_row_prefix,
            view_page_weight_prefix,
            view_page_hashes: hashes,
            predicate_expr_json: String::new(),
            weights_expr_json: String::new(),
            stale: false,
        });
    }
    c.ensure_eof()?;
    Ok(out)
}

fn decode_view_definitions(data: &[u8]) -> Ldv2Result<HashMap<String, (String, String, bool)>> {
    let mut c = Cursor::new(data);
    let count = c.read_u32()? as usize;
    if count > data.len() / 7 {
        return Err(Ldv2Error::InvalidFormat(
            "implausible view definitions count".into(),
        ));
    }
    let mut out = HashMap::with_capacity(count);
    for _ in 0..count {
        let view_name = c.read_str()?;
        let predicate_expr_json = c.read_str()?;
        let weights_expr_json = c.read_str()?;
        let v_flags = c.read_u8()?;
        let stale = (v_flags & 1) != 0;
        out.insert(view_name, (predicate_expr_json, weights_expr_json, stale));
    }
    c.ensure_eof()?;
    Ok(out)
}

fn decode_storage_namespaces(data: &[u8]) -> Ldv2Result<Vec<StorageNamespaceEntry>> {
    let mut c = Cursor::new(data);
    let count = c.read_u32()? as usize;
    if count > data.len() / 12 {
        return Err(Ldv2Error::InvalidFormat("implausible ns count".into()));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(StorageNamespaceEntry {
            ns_id: c.read_u32()?,
            uri_prefix: c.read_str()?,
            credential_scope: c.read_str()?,
        });
    }
    c.ensure_eof()?;
    Ok(out)
}

fn decode_commit_meta(data: &[u8]) -> Ldv2Result<CommitMeta> {
    let mut c = Cursor::new(data);
    let message = c.read_str()?;
    let author = c.read_str()?;
    let count = c.read_u32()? as usize;
    if count > 64 {
        return Err(Ldv2Error::InvalidFormat(
            "COMMIT_META metadata_count > 64".into(),
        ));
    }
    let mut metadata = Vec::with_capacity(count);
    for _ in 0..count {
        metadata.push((c.read_str()?, c.read_str()?));
    }
    c.ensure_eof()?;
    Ok(CommitMeta {
        message,
        author,
        metadata,
    })
}

fn decode_deletion_vector(data: &[u8], num_pages: usize) -> Ldv2Result<DeletionVectorEntry> {
    let expected_len = num_pages
        .checked_add(1)
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| n.checked_add(8))
        .and_then(|n| num_pages.checked_mul(32).and_then(|m| n.checked_add(m)))
        .ok_or_else(|| Ldv2Error::InvalidFormat("DELETION_VECTOR size overflow".into()))?;
    if data.len() != expected_len {
        return Err(Ldv2Error::InvalidFormat(format!(
            "DELETION_VECTOR length {} != expected {}",
            data.len(),
            expected_len
        )));
    }
    let mut c = Cursor::new(data);
    let total_deleted_rows = c.read_u64()?;
    let mut del_page_row_prefix = Vec::with_capacity(num_pages + 1);
    for _ in 0..=num_pages {
        del_page_row_prefix.push(c.read_u64()?);
    }
    if del_page_row_prefix.first().copied().unwrap_or(1) != 0 {
        return Err(Ldv2Error::InvalidFormat(
            "DELETION_VECTOR del_page_row_prefix[0] != 0".into(),
        ));
    }
    for w in del_page_row_prefix.windows(2) {
        if w[1] < w[0] {
            return Err(Ldv2Error::InvalidFormat(
                "DELETION_VECTOR del_page_row_prefix not non-decreasing".into(),
            ));
        }
    }
    if del_page_row_prefix.last().copied().unwrap_or(0) != total_deleted_rows {
        return Err(Ldv2Error::InvalidFormat(
            "DELETION_VECTOR final prefix != total_deleted_rows".into(),
        ));
    }
    let mut del_page_hashes = Vec::with_capacity(num_pages);
    for _ in 0..num_pages {
        del_page_hashes.push(c.read_bytes32()?);
    }
    c.ensure_eof()?;
    Ok(DeletionVectorEntry {
        total_deleted_rows,
        del_page_row_prefix,
        del_page_hashes,
    })
}

fn validate_trailing_tlvs(data: &[u8]) -> Ldv2Result<()> {
    let mut pos = 0usize;
    let mut last_tag: Option<u16> = None;
    while pos < data.len() {
        if pos + 8 > data.len() {
            return Err(Ldv2Error::InvalidFormat(
                "truncated trailing TLV header".into(),
            ));
        }
        let rec = TlvRecordHeader::from_le_bytes(&data[pos..pos + 8])?;
        if let Some(prev) = last_tag {
            if rec.tag <= prev {
                return Err(Ldv2Error::InvalidFormat(
                    "trailing TLV tags not strictly ascending".into(),
                ));
            }
        }
        last_tag = Some(rec.tag);
        let pstart = pos + 8;
        let pend = pstart
            .checked_add(rec.len as usize)
            .ok_or_else(|| Ldv2Error::InvalidFormat("trailing TLV len overflow".into()))?;
        let aligned = align_up_usize(pend, 8)
            .ok_or_else(|| Ldv2Error::InvalidFormat("trailing TLV align overflow".into()))?;
        if aligned > data.len() {
            return Err(Ldv2Error::InvalidFormat(
                "trailing TLV extends past page end".into(),
            ));
        }
        if data[pend..aligned].iter().any(|&b| b != 0) {
            return Err(Ldv2Error::InvalidFormat(
                "non-zero padding after trailing TLV".into(),
            ));
        }
        if (rec.flags & TLV_FLAG_REQUIRED) != 0 {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown required trailing TLV tag {:#06x}",
                rec.tag
            )));
        }
        pos = aligned;
    }
    Ok(())
}

/// Converts a finite non-negative `f32` to IEEE 754 binary16 bits (round-to-nearest-even).
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        // Inf or NaN
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00; // overflow to Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign; // underflow to 0
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half_m = (m >> shift) as u16;
        let round_bit = (m >> (shift - 1)) & 1;
        let sticky = m & ((1u32 << (shift - 1)) - 1);
        let inc = u16::from(round_bit != 0 && (sticky != 0 || (half_m & 1) != 0));
        return sign | half_m.wrapping_add(inc);
    }
    let round = (mant >> 12) & 1;
    let sticky = mant & 0x0FFF;
    let half_m = (mant >> 13) as u16;
    let inc = u16::from(round != 0 && (sticky != 0 || (half_m & 1) != 0));
    let combined = (((new_exp as u16) << 10) | half_m).wrapping_add(inc);
    sign | combined
}

fn write_dir_page_header(out: &mut Vec<u8>, h: &DirPageHeader) {
    let start = out.len();
    out.extend_from_slice(&h.magic);
    out.extend_from_slice(&h.format_major.to_le_bytes());
    out.extend_from_slice(&h.format_minor.to_le_bytes());
    out.extend_from_slice(&h.min_reader_ver.to_le_bytes());
    out.extend_from_slice(&h.flags.to_le_bytes());
    out.extend_from_slice(&h.chunk_count.to_le_bytes());
    out.extend_from_slice(&h.total_rows.to_le_bytes());
    out.extend_from_slice(&h.entry_offsets_off.to_le_bytes());
    out.extend_from_slice(&h.entries_off.to_le_bytes());
    out.extend_from_slice(&h.trailing_tlv_off.to_le_bytes());
    out.extend_from_slice(&h.reserved1);
    let crc = crc32c::crc32c(&out[start..start + 60]);
    out.extend_from_slice(&crc.to_le_bytes());
}

fn read_dir_page_header(buf: &[u8]) -> Ldv2Result<DirPageHeader> {
    let magic: [u8; 4] = buf[0..4].try_into().unwrap();
    if magic != LDPG_MAGIC {
        return Err(Ldv2Error::InvalidFormat(format!(
            "bad LDPG magic: {magic:?}"
        )));
    }
    let stored_crc = u32::from_le_bytes(buf[60..64].try_into().unwrap());
    if crc32c::crc32c(&buf[0..60]) != stored_crc {
        return Err(Ldv2Error::Corruption(
            "DirPageHeader CRC32C mismatch".into(),
        ));
    }
    let format_major = u16::from_le_bytes(buf[4..6].try_into().unwrap());
    let format_minor = u16::from_le_bytes(buf[6..8].try_into().unwrap());
    let min_reader_ver = u16::from_le_bytes(buf[8..10].try_into().unwrap());
    if format_major != FORMAT_MAJOR {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported LDPG format_major {format_major} (expected {FORMAT_MAJOR})"
        )));
    }
    if min_reader_ver > FORMAT_VERSION_U16 {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported LDPG min_reader_ver {min_reader_ver:#06x} > {FORMAT_VERSION_U16:#06x}"
        )));
    }
    let flags = u16::from_le_bytes(buf[10..12].try_into().unwrap());
    if (flags & DIR_PAGE_INCOMPAT_FLAGS_MASK) & !DIR_PAGE_KNOWN_INCOMPAT_FLAGS != 0 {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unknown incompatible LDPG flags {flags:#06x}"
        )));
    }
    let reserved1: [u8; 12] = buf[48..60].try_into().unwrap();
    let strict_v1_0 = format_major == FORMAT_MAJOR && format_minor == FORMAT_MINOR;
    if strict_v1_0 && reserved1 != [0u8; 12] {
        return Err(Ldv2Error::InvalidFormat(
            "non-zero reserved bytes in DirPageHeader".into(),
        ));
    }
    Ok(DirPageHeader {
        magic,
        format_major,
        format_minor,
        min_reader_ver,
        flags,
        chunk_count: u32::from_le_bytes(buf[12..16].try_into().unwrap()),
        total_rows: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
        entry_offsets_off: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
        entries_off: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
        trailing_tlv_off: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
        reserved1,
        header_crc32c: stored_crc,
    })
}

fn write_chunk_dir_header(out: &mut Vec<u8>, h: &ChunkDirHeader) {
    out.extend_from_slice(&h.chunk_uuid);
    out.extend_from_slice(&h.footer_auth_or_blake3);
    out.extend_from_slice(&h.schema_fingerprint.to_le_bytes());
    out.extend_from_slice(&h.chunk_bytes.to_le_bytes());
    out.extend_from_slice(&h.footer_off.to_le_bytes());
    out.extend_from_slice(&h.num_rows.to_le_bytes());
    out.extend_from_slice(&h.key_id.to_le_bytes());
    out.extend_from_slice(&h.footer_len.to_le_bytes());
    out.extend_from_slice(&h.footer_crc32c.to_le_bytes());
    out.extend_from_slice(&h.span_count.to_le_bytes());
    out.extend_from_slice(&h.zone_map_count.to_le_bytes());
    out.extend_from_slice(&h.format_major.to_le_bytes());
    out.extend_from_slice(&h.file_flags.to_le_bytes());
    out.extend_from_slice(&h.reserved.to_le_bytes());
}

fn read_chunk_dir_header(buf: &[u8], strict_v1_0: bool) -> Ldv2Result<ChunkDirHeader> {
    if buf.len() < CHUNK_DIR_HEADER_SIZE {
        return Err(Ldv2Error::InvalidFormat("truncated ChunkDirHeader".into()));
    }
    let reserved = u32::from_le_bytes(buf[100..104].try_into().unwrap());
    if strict_v1_0 && reserved != 0 {
        return Err(Ldv2Error::InvalidFormat(
            "non-zero reserved in ChunkDirHeader".into(),
        ));
    }
    let num_rows = u32::from_le_bytes(buf[72..76].try_into().unwrap());
    if num_rows == u32::MAX {
        return Err(Ldv2Error::InvalidFormat(
            "ChunkDirHeader num_rows == u32::MAX violates contract invariant".into(),
        ));
    }
    let key_id = u32::from_le_bytes(buf[76..80].try_into().unwrap());
    let format_major = u16::from_le_bytes(buf[96..98].try_into().unwrap());
    if format_major != FORMAT_MAJOR {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported ChunkDirHeader format_major {format_major} (expected {FORMAT_MAJOR})"
        )));
    }
    let file_flags = u16::from_le_bytes(buf[98..100].try_into().unwrap());
    if (file_flags & FILE_HEADER_INCOMPAT_MASK) & !FILE_HEADER_KNOWN_FLAGS != 0 {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unknown ChunkDirHeader incompat file_flags: {file_flags:#06x}"
        )));
    }
    if (file_flags & FLAG_SPARSE_PATCH) != 0 {
        return Err(Ldv2Error::InvalidFormat(
            "FLAG_SPARSE_PATCH is forbidden on base ChunkDirHeader".into(),
        ));
    }
    let encrypted = (file_flags & FLAG_ENCRYPTED_AES_256_GCM) != 0;
    if encrypted != (key_id != 0) {
        return Err(Ldv2Error::InvalidFormat(
            "ChunkDirHeader key_id inconsistent with FLAG_ENCRYPTED_AES_256_GCM".into(),
        ));
    }
    Ok(ChunkDirHeader {
        chunk_uuid: buf[0..16].try_into().unwrap(),
        footer_auth_or_blake3: buf[16..48].try_into().unwrap(),
        schema_fingerprint: u64::from_le_bytes(buf[48..56].try_into().unwrap()),
        chunk_bytes: u64::from_le_bytes(buf[56..64].try_into().unwrap()),
        footer_off: u64::from_le_bytes(buf[64..72].try_into().unwrap()),
        num_rows,
        key_id,
        footer_len: u32::from_le_bytes(buf[80..84].try_into().unwrap()),
        footer_crc32c: u32::from_le_bytes(buf[84..88].try_into().unwrap()),
        span_count: u32::from_le_bytes(buf[88..92].try_into().unwrap()),
        zone_map_count: u32::from_le_bytes(buf[92..96].try_into().unwrap()),
        format_major,
        file_flags,
        reserved,
    })
}

fn write_sidecar_chunk_dir_header(out: &mut Vec<u8>, h: &SidecarChunkDirHeader) {
    out.extend_from_slice(&h.sidecar_uuid);
    out.extend_from_slice(&h.base_chunk_uuid);
    out.extend_from_slice(&h.footer_auth_or_blake3);
    out.extend_from_slice(&h.schema_fingerprint.to_le_bytes());
    out.extend_from_slice(&h.chunk_bytes.to_le_bytes());
    out.extend_from_slice(&h.footer_off.to_le_bytes());
    out.extend_from_slice(&h.num_rows.to_le_bytes());
    out.extend_from_slice(&h.key_id.to_le_bytes());
    out.extend_from_slice(&h.footer_len.to_le_bytes());
    out.extend_from_slice(&h.footer_crc32c.to_le_bytes());
    out.extend_from_slice(&h.span_count.to_le_bytes());
    out.extend_from_slice(&h.zone_map_count.to_le_bytes());
    out.extend_from_slice(&h.format_major.to_le_bytes());
    out.extend_from_slice(&h.file_flags.to_le_bytes());
    out.extend_from_slice(&h.reserved.to_le_bytes());
}

fn read_sidecar_chunk_dir_header(
    buf: &[u8],
    strict_v1_0: bool,
) -> Ldv2Result<SidecarChunkDirHeader> {
    if buf.len() < SIDECAR_CHUNK_DIR_HEADER_SIZE {
        return Err(Ldv2Error::InvalidFormat(
            "truncated SidecarChunkDirHeader".into(),
        ));
    }
    let reserved = u32::from_le_bytes(buf[116..120].try_into().unwrap());
    if strict_v1_0 && reserved != 0 {
        return Err(Ldv2Error::InvalidFormat(
            "non-zero reserved in SidecarChunkDirHeader".into(),
        ));
    }
    let num_rows = u32::from_le_bytes(buf[88..92].try_into().unwrap());
    if num_rows == u32::MAX {
        return Err(Ldv2Error::InvalidFormat(
            "SidecarChunkDirHeader num_rows == u32::MAX violates contract invariant".into(),
        ));
    }
    let key_id = u32::from_le_bytes(buf[92..96].try_into().unwrap());
    let format_major = u16::from_le_bytes(buf[112..114].try_into().unwrap());
    if format_major != FORMAT_MAJOR {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported SidecarChunkDirHeader format_major {format_major} (expected {FORMAT_MAJOR})"
        )));
    }
    let file_flags = u16::from_le_bytes(buf[114..116].try_into().unwrap());
    if (file_flags & FILE_HEADER_INCOMPAT_MASK) & !FILE_HEADER_KNOWN_FLAGS != 0 {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unknown SidecarChunkDirHeader incompat file_flags: {file_flags:#06x}"
        )));
    }
    let encrypted = (file_flags & FLAG_ENCRYPTED_AES_256_GCM) != 0;
    if encrypted != (key_id != 0) {
        return Err(Ldv2Error::InvalidFormat(
            "SidecarChunkDirHeader key_id inconsistent with FLAG_ENCRYPTED_AES_256_GCM".into(),
        ));
    }
    Ok(SidecarChunkDirHeader {
        sidecar_uuid: buf[0..16].try_into().unwrap(),
        base_chunk_uuid: buf[16..32].try_into().unwrap(),
        footer_auth_or_blake3: buf[32..64].try_into().unwrap(),
        schema_fingerprint: u64::from_le_bytes(buf[64..72].try_into().unwrap()),
        chunk_bytes: u64::from_le_bytes(buf[72..80].try_into().unwrap()),
        footer_off: u64::from_le_bytes(buf[80..88].try_into().unwrap()),
        num_rows,
        key_id,
        footer_len: u32::from_le_bytes(buf[96..100].try_into().unwrap()),
        footer_crc32c: u32::from_le_bytes(buf[100..104].try_into().unwrap()),
        span_count: u32::from_le_bytes(buf[104..108].try_into().unwrap()),
        zone_map_count: u32::from_le_bytes(buf[108..112].try_into().unwrap()),
        format_major,
        file_flags,
        reserved,
    })
}

fn write_dir_span_entry(out: &mut Vec<u8>, s: &DirSpanEntry) {
    out.extend_from_slice(&s.id.to_le_bytes());
    out.push(s.kind);
    out.push(s.codec_id);
    out.push(s.codec_param);
    out.push(s.stripe_shift);
    out.extend_from_slice(&s.flags.to_le_bytes());
    out.extend_from_slice(&s.physical_elem_dtype_id.to_le_bytes());
    out.push(s.encoding_id);
    out.push(s.list_depth);
    out.push(s.shape_ndim);
    out.push(s.reserved0);
    out.extend_from_slice(&s.row_stride.to_le_bytes());
    out.extend_from_slice(&s.null_count.to_le_bytes());
    out.extend_from_slice(&s.region_off.to_le_bytes());
    out.extend_from_slice(&s.region_len.to_le_bytes());
    out.extend_from_slice(&s.offsets_rel_off.to_le_bytes());
    out.extend_from_slice(&s.offsets_len.to_le_bytes());
    out.extend_from_slice(&s.data_rel_off.to_le_bytes());
    out.extend_from_slice(&s.data_len.to_le_bytes());
    out.extend_from_slice(&s.frame_table_rel_off.to_le_bytes());
    out.extend_from_slice(&s.total_elements.to_le_bytes());
    out.extend_from_slice(&s.uncompressed_bytes.to_le_bytes());
    out.extend_from_slice(&s.validity_crc32c.to_le_bytes());
    out.extend_from_slice(&s.offsets_crc32c.to_le_bytes());
    out.extend_from_slice(&s.frame_table_crc32c.to_le_bytes());
    out.extend_from_slice(&s.frame_count.to_le_bytes());
}

fn read_dir_span_entry(buf: &[u8], strict_v1_0: bool) -> Ldv2Result<DirSpanEntry> {
    let kind = buf[4];
    if kind > 1 {
        return Err(Ldv2Error::InvalidFormat(format!(
            "invalid DirSpanEntry kind {kind}"
        )));
    }
    let codec_id = buf[5];
    if !is_known_column_codec(codec_id) {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported DirSpanEntry codec_id {codec_id}"
        )));
    }
    let stripe_shift = buf[7];
    let flags = u16::from_le_bytes(buf[8..10].try_into().unwrap());
    if (flags & DIR_SPAN_INCOMPAT_FLAGS_MASK) & !DIR_SPAN_KNOWN_INCOMPAT_FLAGS != 0 {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unknown incompatible DirSpanEntry flags {flags:#06x}"
        )));
    }
    if (flags & DIR_SPAN_HAS_STRIPE_CRCS) != 0 {
        if !is_valid_stripe_shift(stripe_shift) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "invalid DirSpanEntry stripe_shift {stripe_shift}"
            )));
        }
    } else if stripe_shift != STRIPE_SHIFT_INLINE {
        return Err(Ldv2Error::InvalidFormat(
            "non-striped DirSpanEntry must have stripe_shift == 0".into(),
        ));
    }
    let reserved0 = buf[15];
    if strict_v1_0 && reserved0 != 0 {
        return Err(Ldv2Error::InvalidFormat(
            "non-zero reserved0 in DirSpanEntry".into(),
        ));
    }
    let region_off = u64::from_le_bytes(buf[24..32].try_into().unwrap());
    let region_len = u64::from_le_bytes(buf[32..40].try_into().unwrap());
    let offsets_rel_off = u64::from_le_bytes(buf[40..48].try_into().unwrap());
    let offsets_len = u64::from_le_bytes(buf[48..56].try_into().unwrap());
    let data_rel_off = u64::from_le_bytes(buf[56..64].try_into().unwrap());
    let data_len = u64::from_le_bytes(buf[64..72].try_into().unwrap());
    let frame_table_rel_off = u64::from_le_bytes(buf[72..80].try_into().unwrap());
    region_off.checked_add(region_len).ok_or_else(|| {
        Ldv2Error::InvalidFormat("DirSpanEntry region_off+region_len overflow".into())
    })?;
    let offs_end = offsets_rel_off
        .checked_add(offsets_len)
        .ok_or_else(|| Ldv2Error::InvalidFormat("DirSpanEntry offsets overflow".into()))?;
    let data_end = data_rel_off
        .checked_add(data_len)
        .ok_or_else(|| Ldv2Error::InvalidFormat("DirSpanEntry data overflow".into()))?;
    if offs_end > region_len || data_end > region_len || frame_table_rel_off > region_len {
        return Err(Ldv2Error::InvalidFormat(
            "DirSpanEntry relative sub-span exceeds region_len".into(),
        ));
    }
    Ok(DirSpanEntry {
        id: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
        kind,
        codec_id,
        codec_param: buf[6],
        stripe_shift,
        flags,
        physical_elem_dtype_id: u16::from_le_bytes(buf[10..12].try_into().unwrap()),
        encoding_id: buf[12],
        list_depth: buf[13],
        shape_ndim: buf[14],
        reserved0,
        row_stride: u32::from_le_bytes(buf[16..20].try_into().unwrap()),
        null_count: u32::from_le_bytes(buf[20..24].try_into().unwrap()),
        region_off,
        region_len,
        offsets_rel_off,
        offsets_len,
        data_rel_off,
        data_len,
        frame_table_rel_off,
        total_elements: u64::from_le_bytes(buf[80..88].try_into().unwrap()),
        uncompressed_bytes: u64::from_le_bytes(buf[88..96].try_into().unwrap()),
        validity_crc32c: u32::from_le_bytes(buf[96..100].try_into().unwrap()),
        offsets_crc32c: u32::from_le_bytes(buf[100..104].try_into().unwrap()),
        frame_table_crc32c: u32::from_le_bytes(buf[104..108].try_into().unwrap()),
        frame_count: u32::from_le_bytes(buf[108..112].try_into().unwrap()),
    })
}

fn write_zone_map_entry(out: &mut Vec<u8>, z: &ZoneMapEntry) {
    out.extend_from_slice(&z.column_id.to_le_bytes());
    out.extend_from_slice(&z.physical_type_id.to_le_bytes());
    out.extend_from_slice(&z.flags.to_le_bytes());
    out.extend_from_slice(&z.min);
    out.extend_from_slice(&z.max);
}

fn read_zone_map_entry(buf: &[u8]) -> Ldv2Result<ZoneMapEntry> {
    Ok(ZoneMapEntry {
        column_id: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
        physical_type_id: u16::from_le_bytes(buf[4..6].try_into().unwrap()),
        flags: u16::from_le_bytes(buf[6..8].try_into().unwrap()),
        min: buf[8..16].try_into().unwrap(),
        max: buf[16..24].try_into().unwrap(),
    })
}

fn write_ldsv_header(out: &mut Vec<u8>, h: &LdsvHeader) {
    let start = out.len();
    out.extend_from_slice(&h.magic);
    out.extend_from_slice(&h.format_major.to_le_bytes());
    out.extend_from_slice(&h.format_minor.to_le_bytes());
    out.extend_from_slice(&h.min_reader_ver.to_le_bytes());
    out.extend_from_slice(&h.flags.to_le_bytes());
    out.extend_from_slice(&h.chunk_count.to_le_bytes());
    out.extend_from_slice(&h.total_selected_rows.to_le_bytes());
    out.extend_from_slice(&h.entries_off.to_le_bytes());
    out.extend_from_slice(&h.total_weight_sum.to_le_bytes());
    out.extend_from_slice(&h.trailing_tlv_off.to_le_bytes());
    out.push(h.weights_codec);
    out.extend_from_slice(&h.reserved1);
    let crc = crc32c::crc32c(&out[start..start + 60]);
    out.extend_from_slice(&crc.to_le_bytes());
}

fn read_ldsv_header(buf: &[u8]) -> Ldv2Result<LdsvHeader> {
    let magic: [u8; 4] = buf[0..4].try_into().unwrap();
    if magic != LDSV_MAGIC {
        return Err(Ldv2Error::InvalidFormat(format!(
            "bad LDSV magic: {magic:?}"
        )));
    }
    let stored_crc = u32::from_le_bytes(buf[60..64].try_into().unwrap());
    if crc32c::crc32c(&buf[0..60]) != stored_crc {
        return Err(Ldv2Error::Corruption("LdsvHeader CRC32C mismatch".into()));
    }
    let format_major = u16::from_le_bytes(buf[4..6].try_into().unwrap());
    let format_minor = u16::from_le_bytes(buf[6..8].try_into().unwrap());
    let min_reader_ver = u16::from_le_bytes(buf[8..10].try_into().unwrap());
    if format_major != FORMAT_MAJOR {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported LDSV format_major {format_major} (expected {FORMAT_MAJOR})"
        )));
    }
    if min_reader_ver > FORMAT_VERSION_U16 {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported LDSV min_reader_ver {min_reader_ver:#06x} > {FORMAT_VERSION_U16:#06x}"
        )));
    }
    let flags = u16::from_le_bytes(buf[10..12].try_into().unwrap());
    if (flags & LDSV_INCOMPAT_FLAGS_MASK) & !LDSV_KNOWN_INCOMPAT_FLAGS != 0 {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unknown incompatible LDSV flags {flags:#06x}"
        )));
    }
    let weights_codec = buf[48];
    if weights_codec > LDSV_WEIGHTS_ZSTD_F32 {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported LDSV weights_codec {weights_codec}"
        )));
    }
    let reserved1: [u8; 11] = buf[49..60].try_into().unwrap();
    let strict_v1_0 = format_major == FORMAT_MAJOR && format_minor == FORMAT_MINOR;
    if strict_v1_0 && reserved1 != [0u8; 11] {
        return Err(Ldv2Error::InvalidFormat(
            "non-zero reserved bytes in LdsvHeader".into(),
        ));
    }
    let total_weight_sum = f64::from_le_bytes(buf[32..40].try_into().unwrap());
    if !total_weight_sum.is_finite() || total_weight_sum < 0.0 {
        return Err(Ldv2Error::InvalidFormat(
            "invalid LDSV total_weight_sum".into(),
        ));
    }
    Ok(LdsvHeader {
        magic,
        format_major,
        format_minor,
        min_reader_ver,
        flags,
        chunk_count: u32::from_le_bytes(buf[12..16].try_into().unwrap()),
        total_selected_rows: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
        entries_off: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
        total_weight_sum,
        trailing_tlv_off: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
        weights_codec,
        reserved1,
        header_crc32c: stored_crc,
    })
}

fn write_chunk_sel_entry(out: &mut Vec<u8>, e: &ChunkSelEntry) {
    out.extend_from_slice(&e.chunk_uuid);
    out.extend_from_slice(&e.chunk_surviving_rows.to_le_bytes());
    out.extend_from_slice(&e.bitmap_len.to_le_bytes());
    out.extend_from_slice(&e.chunk_weight_sum.to_le_bytes());
    out.extend_from_slice(&e.bitmap_off.to_le_bytes());
    out.extend_from_slice(&e.weights_off.to_le_bytes());
    out.extend_from_slice(&e.weights_len.to_le_bytes());
    out.extend_from_slice(&e.reserved.to_le_bytes());
}

fn read_chunk_sel_entry(buf: &[u8], strict_v1_0: bool) -> Ldv2Result<ChunkSelEntry> {
    let wsum = f64::from_le_bytes(buf[24..32].try_into().unwrap());
    if !wsum.is_finite() || wsum < 0.0 {
        return Err(Ldv2Error::InvalidFormat(
            "invalid ChunkSelEntry chunk_weight_sum".into(),
        ));
    }
    let reserved = u32::from_le_bytes(buf[52..56].try_into().unwrap());
    if strict_v1_0 && reserved != 0 {
        return Err(Ldv2Error::InvalidFormat(
            "non-zero reserved in ChunkSelEntry".into(),
        ));
    }
    Ok(ChunkSelEntry {
        chunk_uuid: buf[0..16].try_into().unwrap(),
        chunk_surviving_rows: u32::from_le_bytes(buf[16..20].try_into().unwrap()),
        bitmap_len: u32::from_le_bytes(buf[20..24].try_into().unwrap()),
        chunk_weight_sum: wsum,
        bitmap_off: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
        weights_off: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
        weights_len: u32::from_le_bytes(buf[48..52].try_into().unwrap()),
        reserved,
    })
}
