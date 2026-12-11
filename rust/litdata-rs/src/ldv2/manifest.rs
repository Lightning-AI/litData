//! Contract 2 Normative Binary Schemas: `LDSM` (Snapshot Root), `LDPG` (Directory Pages),
//! and `LDSV` (Per-Chunk Roaring Selection Views).
//!
//! All 8 `#[repr(C)]` structs match Contract 2 Rev 9 byte-for-byte with zero implicit padding,
//! BLAKE3-128 content addressing, verify-before-parse `LDSMAuthTag`, `0x00` padding validation,
//! and strict anti-DoS caps (`MAX_LDSM_PAYLOAD_BYTES = 64 MiB`, `MAX_DIR_PAGE_BYTES = 16 MiB`,
//! `MAX_LDSV_PAGE_BYTES = 64 MiB`).

use std::collections::{HashMap, HashSet};
use std::mem::{offset_of, size_of};

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::ldv2::codecs::{bitpack_encoded_len, BitpackParam};
use crate::ldv2::crypto::{compute_ldsm_auth_tag, verify_ldsm_auth_tag, KeyRing};
use crate::ldv2::format::{
    align_up_usize, primitive_byte_width, uuid_to_hex, Ldv2Error, Ldv2Result, TlvRecordHeader,
    CODEC_BITPACK, CODEC_NONE, CODEC_ZSTD, COL_FLAG_ZONE_ALL_NULL, COL_FLAG_ZONE_HAS_NAN,
    COL_FLAG_ZONE_HAS_NULLS, ENC_BLOB_REF, ENC_FIXED_WIDTH, ENC_PACKED_GROUP_MEMBER,
    ENC_VIDEO_SEGMENT, FORMAT_MAJOR, FORMAT_MINOR, TLV_FLAG_REQUIRED, TYPE_BOOL, TYPE_FIXED_TENSOR,
};
use crate::ldv2::writer::WrittenChunk;

pub const LDSM_MAGIC: [u8; 4] = *b"LDSM";
pub const LDPG_MAGIC: [u8; 4] = *b"LDPG";
pub const LDSV_MAGIC: [u8; 4] = *b"LDSV";

pub const LDSM_HEADER_SIZE: usize = 64;
pub const LDSM_AUTH_TAG_SIZE: usize = 32;
pub const MAX_LDSM_PAYLOAD_BYTES: u32 = 64 * 1024 * 1024; // 64 MiB
pub const LDSM_FLAG_HAS_AUTH_TAG: u16 = 1 << 0;

pub const DIR_PAGE_HEADER_SIZE: usize = 64;
pub const CHUNK_DIR_HEADER_SIZE: usize = 56;
pub const SIDECAR_CHUNK_DIR_HEADER_SIZE: usize = 72;
pub const DIR_SPAN_ENTRY_SIZE: usize = 48;
pub const ZONE_MAP_ENTRY_SIZE: usize = 24;
pub const TARGET_DIR_PAGE_BYTES: usize = 262_144; // 256 KiB
pub const MAX_DIR_PAGE_BYTES: usize = 16 * 1024 * 1024; // 16 MiB
pub const DIR_PAGE_FLAG_IS_SIDECAR: u16 = 1 << 0;

// DirSpanEntry.kind
pub const SPAN_KIND_COLUMN: u8 = 0;
pub const SPAN_KIND_GROUP: u8 = 1;

// DirSpanEntry.flags
pub const DIR_SPAN_NULLABLE: u16 = 1 << 0;
pub const DIR_SPAN_ENCRYPTED: u16 = 1 << 1;
pub const DIR_SPAN_HAS_FRAME_TABLE: u16 = 1 << 2;
pub const DIR_SPAN_HAS_GLOBAL_OFFSETS: u16 = 1 << 3;
pub const DIR_SPAN_HAS_STRIPE_CRCS: u16 = 1 << 4;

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

// LDSV constants
pub const LDSV_HEADER_SIZE: usize = 64;
pub const CHUNK_SEL_ENTRY_SIZE: usize = 48;
pub const MAX_LDSV_PAGE_BYTES: usize = 64 * 1024 * 1024; // 64 MiB (Rev 8/9)
pub const LDSV_FLAG_HAS_WEIGHTS: u16 = 1 << 0;

/// Computes `BLAKE3(full_page_file_bytes)[0..16]` (128-bit content address).
pub fn blake3_128(bytes: &[u8]) -> [u8; 16] {
    let hash = blake3::hash(bytes);
    let mut out = [0u8; 16];
    out.copy_from_slice(&hash.as_bytes()[..16]);
    out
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
        let min_reader_ver = u16::from_le_bytes(buf[8..10].try_into().unwrap());
        if min_reader_ver > FORMAT_MAJOR {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "LDSM min_reader_ver {min_reader_ver} > supported {FORMAT_MAJOR}"
            )));
        }
        let flags = u16::from_le_bytes(buf[10..12].try_into().unwrap());
        if flags & !LDSM_FLAG_HAS_AUTH_TAG != 0 {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown LdsmHeader flags: {flags:#06x}"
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
        if reserved != [0u8; 16] {
            return Err(Ldv2Error::InvalidFormat(
                "non-zero reserved bytes in LdsmHeader".into(),
            ));
        }
        Ok(Self {
            magic,
            format_major: u16::from_le_bytes(buf[4..6].try_into().unwrap()),
            format_minor: u16::from_le_bytes(buf[6..8].try_into().unwrap()),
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
    pub page_row_prefix: Vec<u64>, // len = num_pages + 1
    pub page_hashes: Vec<[u8; 16]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarLayerEntry {
    pub layer_id: u32,
    pub layer_name: String,
    pub base_snapshot_id: String,
    pub sidecar_page_hashes: Vec<[u8; 16]>, // len = num_pages ([0;16] sentinel if absent)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectionViewEntry {
    pub view_name: String,
    pub parent_view: String,
    pub total_selected_rows: u64,
    pub predicate_desc: String,
    pub view_page_hashes: Vec<[u8; 16]>, // len = num_pages ([0;16] sentinel if 0 surviving rows)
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
        b.extend_from_slice(&snap.meta.next_column_id.to_le_bytes());
        tlvs.push((LDSM_TLV_SNAPSHOT_META, TLV_FLAG_REQUIRED, b));
    }

    // TLV 0x0002 LOGICAL_SCHEMA
    {
        let mut b = Vec::new();
        b.extend_from_slice(&(snap.schema.columns.len() as u32).to_le_bytes());
        for c in &snap.schema.columns {
            b.extend_from_slice(&c.column_uuid);
            b.extend_from_slice(&c.logical_column_id.to_le_bytes());
            write_len_str(&mut b, &c.name)?;
            b.extend_from_slice(&c.logical_type_id.to_le_bytes());
            b.extend_from_slice(&c.elem_dtype_id.to_le_bytes());
            b.extend_from_slice(&c.flags.to_le_bytes());
            b.push(c.list_depth);
            b.push(c.shape.len() as u8);
            for &d in &c.shape {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&(c.default_value_bytes.len() as u32).to_le_bytes());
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
        let mut b = Vec::with_capacity(4 + (num_pages + 1) * 8 + num_pages * 16);
        b.extend_from_slice(&(num_pages as u32).to_le_bytes());
        for &p in &snap.base_pages.page_row_prefix {
            b.extend_from_slice(&p.to_le_bytes());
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
            write_len_str(&mut b, &v.view_name)?;
            write_len_str(&mut b, &v.parent_view)?;
            b.extend_from_slice(&v.total_selected_rows.to_le_bytes());
            write_len_str(&mut b, &v.predicate_desc)?;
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
        min_reader_ver: FORMAT_MAJOR,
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

    let meta = meta.ok_or_else(|| Ldv2Error::InvalidFormat("missing SNAPSHOT_META".into()))?;
    let schema = schema.ok_or_else(|| Ldv2Error::InvalidFormat("missing LOGICAL_SCHEMA".into()))?;
    let resolution = resolution
        .ok_or_else(|| Ldv2Error::InvalidFormat("missing COLUMN_RESOLUTION_TABLE".into()))?;
    let base_pages =
        base_pages.ok_or_else(|| Ldv2Error::InvalidFormat("missing BASE_PAGE_TABLE".into()))?;
    if base_pages.page_row_prefix.last().copied().unwrap_or(0) != meta.total_rows {
        return Err(Ldv2Error::InvalidFormat(format!(
            "BASE_PAGE_TABLE final row prefix {} != SNAPSHOT_META.total_rows {}",
            base_pages.page_row_prefix.last().copied().unwrap_or(0),
            meta.total_rows
        )));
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
    pub version: u16,
    pub flags: u16,
    pub reserved0: u32,
    pub chunk_count: u32,
    pub total_rows: u64,
    pub entry_offsets_off: u64,
    pub entries_off: u64,
    pub reserved1: [u8; 20],
    pub header_crc32c: u32,
}

const _: () = {
    assert!(size_of::<DirPageHeader>() == DIR_PAGE_HEADER_SIZE);
    assert!(offset_of!(DirPageHeader, total_rows) == 16);
    assert!(offset_of!(DirPageHeader, header_crc32c) == 60);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ChunkDirHeader {
    pub chunk_uuid: [u8; 16],
    pub schema_fingerprint: u64,
    pub chunk_bytes: u64,
    pub footer_off: u64,
    pub num_rows: u32,
    pub key_id: u32,
    pub footer_len: u32,
    pub span_count: u16,
    pub zone_map_count: u16,
}

const _: () = {
    assert!(size_of::<ChunkDirHeader>() == CHUNK_DIR_HEADER_SIZE);
    assert!(offset_of!(ChunkDirHeader, schema_fingerprint) == 16);
    assert!(offset_of!(ChunkDirHeader, zone_map_count) == 54);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SidecarChunkDirHeader {
    pub sidecar_uuid: [u8; 16],
    pub base_chunk_uuid: [u8; 16],
    pub schema_fingerprint: u64,
    pub chunk_bytes: u64,
    pub footer_off: u64,
    pub num_rows: u32,
    pub key_id: u32,
    pub footer_len: u32,
    pub span_count: u16,
    pub zone_map_count: u16,
}

const _: () = {
    assert!(size_of::<SidecarChunkDirHeader>() == SIDECAR_CHUNK_DIR_HEADER_SIZE);
    assert!(offset_of!(SidecarChunkDirHeader, base_chunk_uuid) == 16);
    assert!(offset_of!(SidecarChunkDirHeader, zone_map_count) == 70);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DirSpanEntry {
    pub id: u32,
    pub kind: u8,
    pub codec_id: u8,
    pub codec_param: u8,
    pub reserved0: u8,
    pub flags: u16,
    pub physical_elem_dtype_id: u16,
    pub row_stride: u32,
    pub region_off: u64,
    pub region_len: u64,
    pub data_rel_off: u64,
    pub frame_table_rel_off: u64,
}

const _: () = {
    assert!(size_of::<DirSpanEntry>() == DIR_SPAN_ENTRY_SIZE);
    assert!(offset_of!(DirSpanEntry, region_off) == 16);
    assert!(offset_of!(DirSpanEntry, frame_table_rel_off) == 40);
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

/// Builds a `BaseChunkDirEntry` directly from a `WrittenChunk` (zero re-parsing).
pub fn build_base_chunk_dir_entry(written: &WrittenChunk) -> Ldv2Result<BaseChunkDirEntry> {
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
            reserved0: 0,
            flags,
            physical_elem_dtype_id: 0,
            row_stride: g.row_stride,
            region_off: g.region_off,
            region_len: g.region_len,
            data_rel_off,
            frame_table_rel_off: ft_rel_off,
        });
    }

    for c in &written.columns {
        if c.has_zone_map() {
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
            // Nullable packed group members store their validity bitmap outside the group region;
            // emit a validity-only DirSpanEntry (row_stride=0) so 1-RTT planners fetch it too.
            if c.is_nullable() && c.validity_len > 0 {
                let mut vflags = DIR_SPAN_NULLABLE;
                if c.is_encrypted() {
                    vflags |= DIR_SPAN_ENCRYPTED;
                }
                spans.push(DirSpanEntry {
                    id: c.column_id,
                    kind: SPAN_KIND_COLUMN,
                    codec_id: c.codec_id,
                    codec_param: c.codec_param,
                    flags: vflags,
                    physical_elem_dtype_id: c.logical_type_id,
                    row_stride: 0,
                    region_off: c.validity_off,
                    region_len: c.validity_len,
                    data_rel_off: 0,
                    frame_table_rel_off: 0,
                    reserved0: 0,
                });
            }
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

        let phys_dtype = if c.logical_type_id == TYPE_FIXED_TENSOR {
            c.elem_dtype_id
        } else {
            c.logical_type_id
        };
        let row_stride = compute_dir_span_row_stride(c, &written.shape_table)?;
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
            reserved0: 0,
            flags,
            physical_elem_dtype_id: phys_dtype,
            row_stride,
            region_off: c.region_off,
            region_len: c.region_len,
            data_rel_off,
            frame_table_rel_off: ft_rel_off,
        });
    }

    let header = ChunkDirHeader {
        chunk_uuid: written.header.chunk_uuid,
        schema_fingerprint: written.schema_fingerprint,
        chunk_bytes: written.bytes.len() as u64,
        footer_off: written.footer_off,
        num_rows: written.header.num_rows,
        key_id: written.header.key_id,
        footer_len: written.footer_len,
        span_count: spans.len() as u16,
        zone_map_count: zone_maps.len() as u16,
    };

    Ok(BaseChunkDirEntry {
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
                let mut elems = 1usize;
                for &d in &shape_table[s..s + c.shape_ndim as usize] {
                    elems *= d as usize;
                }
                if c.codec_id == CODEC_BITPACK && !c.is_framed() {
                    let bp = BitpackParam::from_wire(c.codec_param)?;
                    Ok(bitpack_encoded_len(elems, bp.bit_width) as u32)
                } else {
                    Ok((elems * primitive_byte_width(c.elem_dtype_id).unwrap()) as u32)
                }
            } else if c.codec_id == CODEC_NONE {
                Ok(primitive_byte_width(c.logical_type_id).unwrap_or(0) as u32)
            } else {
                Ok(0)
            }
        }
        ENC_BLOB_REF => Ok(32),
        ENC_VIDEO_SEGMENT => Ok(56),
        _ => Ok(0),
    }
}

/// Encodes a base `LDPG` directory page (`IS_SIDECAR_PAGE = 0`) and returns `(bytes, blake3_128)`.
pub fn encode_base_dir_page(entries: &[BaseChunkDirEntry]) -> Ldv2Result<(Vec<u8>, [u8; 16])> {
    let chunk_count = entries.len() as u32;
    let total_rows: u64 = entries.iter().map(|e| e.header.num_rows as u64).sum();

    let mut offsets = Vec::with_capacity(entries.len() + 1);
    offsets.push(0u32);
    let mut stream = Vec::new();

    for entry in entries {
        let mut hdr = entry.header;
        hdr.span_count = entry.spans.len() as u16;
        hdr.zone_map_count = entry.zone_maps.len() as u16;
        write_chunk_dir_header(&mut stream, &hdr);
        for s in &entry.spans {
            write_dir_span_entry(&mut stream, s);
        }
        for z in &entry.zone_maps {
            write_zone_map_entry(&mut stream, z);
        }
        offsets.push(stream.len() as u32);
    }

    finalize_dir_page(0, chunk_count, total_rows, &offsets, &stream)
}

/// Encodes a sidecar `LDPG` directory page (`IS_SIDECAR_PAGE = 1`), where `None` slots have
/// `entry_offsets[j] == entry_offsets[j+1]`.
pub fn encode_sidecar_dir_page(
    slots: &[Option<SidecarChunkDirEntry>],
) -> Ldv2Result<(Vec<u8>, [u8; 16])> {
    let chunk_count = slots.len() as u32;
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
            hdr.span_count = entry.spans.len() as u16;
            hdr.zone_map_count = entry.zone_maps.len() as u16;
            write_sidecar_chunk_dir_header(&mut stream, &hdr);
            for s in &entry.spans {
                write_dir_span_entry(&mut stream, s);
            }
            for z in &entry.zone_maps {
                write_zone_map_entry(&mut stream, z);
            }
        }
        offsets.push(stream.len() as u32);
    }

    finalize_dir_page(
        DIR_PAGE_FLAG_IS_SIDECAR,
        chunk_count,
        total_rows,
        &offsets,
        &stream,
    )
}

fn finalize_dir_page(
    flags: u16,
    chunk_count: u32,
    total_rows: u64,
    offsets: &[u32],
    stream: &[u8],
) -> Ldv2Result<(Vec<u8>, [u8; 16])> {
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
        version: 1,
        flags,
        reserved0: 0,
        chunk_count,
        total_rows,
        entry_offsets_off,
        entries_off: entries_off as u64,
        reserved1: [0u8; 20],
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

    let hash = blake3_128(&buf);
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
    let is_sidecar = (header.flags & DIR_PAGE_FLAG_IS_SIDECAR) != 0;

    let cc = header.chunk_count as usize;
    let offs_start = header.entry_offsets_off as usize;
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
    if header.entries_off as usize != expected_entries_off || expected_entries_off > bytes.len() - 4
    {
        return Err(Ldv2Error::InvalidFormat("LDPG entries_off invalid".into()));
    }
    // Reject non-zero padding between entry_offsets and entries_off (Rev 9 Nit 3!)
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
    let stream = &bytes[expected_entries_off..bytes.len() - 4];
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
            let hdr = read_chunk_dir_header(slice)?;
            let expected_len = CHUNK_DIR_HEADER_SIZE
                + (hdr.span_count as usize) * DIR_SPAN_ENTRY_SIZE
                + (hdr.zone_map_count as usize) * ZONE_MAP_ENTRY_SIZE;
            if slice.len() != expected_len {
                return Err(Ldv2Error::InvalidFormat(
                    "LDPG base chunk entry length mismatch".into(),
                ));
            }
            let mut pos = CHUNK_DIR_HEADER_SIZE;
            let mut spans = Vec::with_capacity(hdr.span_count as usize);
            for _ in 0..hdr.span_count {
                spans.push(read_dir_span_entry(&slice[pos..pos + DIR_SPAN_ENTRY_SIZE])?);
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
            let hdr = read_sidecar_chunk_dir_header(slice)?;
            let expected_len = SIDECAR_CHUNK_DIR_HEADER_SIZE
                + (hdr.span_count as usize) * DIR_SPAN_ENTRY_SIZE
                + (hdr.zone_map_count as usize) * ZONE_MAP_ENTRY_SIZE;
            if slice.len() != expected_len {
                return Err(Ldv2Error::InvalidFormat(
                    "LDPG sidecar chunk entry length mismatch".into(),
                ));
            }
            let mut pos = SIDECAR_CHUNK_DIR_HEADER_SIZE;
            let mut spans = Vec::with_capacity(hdr.span_count as usize);
            for _ in 0..hdr.span_count {
                spans.push(read_dir_span_entry(&slice[pos..pos + DIR_SPAN_ENTRY_SIZE])?);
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
    pub version: u16,
    pub flags: u16,
    pub chunk_count: u32,
    pub reserved0: u32,
    pub total_selected_rows: u64,
    pub entries_off: u64,
    pub total_weight_sum: f64,
    pub reserved1: [u8; 20],
    pub header_crc32c: u32,
}

const _: () = {
    assert!(size_of::<LdsvHeader>() == LDSV_HEADER_SIZE);
    assert!(offset_of!(LdsvHeader, total_weight_sum) == 32);
    assert!(offset_of!(LdsvHeader, header_crc32c) == 60);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChunkSelEntry {
    pub chunk_uuid: [u8; 16],
    pub chunk_surviving_rows: u32,
    pub bitmap_len: u32,
    pub chunk_weight_sum: f64,
    pub bitmap_off: u64,
    pub weights_off: u64,
}

const _: () = {
    assert!(size_of::<ChunkSelEntry>() == CHUNK_SEL_ENTRY_SIZE);
    assert!(offset_of!(ChunkSelEntry, bitmap_off) == 32);
    assert!(offset_of!(ChunkSelEntry, weights_off) == 40);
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
}

/// Encodes an `LDSV` selection page (omitting 0-row chunks per Contract 2 §6.1).
pub fn encode_ldsv_page(
    chunks: &[ChunkSelectionInput],
    has_weights: bool,
) -> Ldv2Result<(Vec<u8>, [u8; 16])> {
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
        }
        active.push(ch);
    }

    let entries_start = LDSV_HEADER_SIZE;
    let data_start = entries_start + active.len() * CHUNK_SEL_ENTRY_SIZE;
    let mut entries = Vec::with_capacity(active.len());
    let mut data_buf = Vec::new();
    let mut total_rows = 0u64;
    let mut total_weight = 0.0f64;

    for ch in active {
        let surv = ch.bitmap.len() as u32;
        total_rows += surv as u64;

        let bitmap_off = (data_start + data_buf.len()) as u64;
        let mut bm_bytes = Vec::new();
        ch.bitmap
            .serialize_into(&mut bm_bytes)
            .map_err(|e| Ldv2Error::Io(format!("Roaring serialize failed: {e}")))?;
        let bitmap_len = bm_bytes.len() as u32;
        data_buf.extend_from_slice(&bm_bytes);

        let (weights_off, chunk_weight_sum) = if has_weights {
            let pad = align_up_usize(data_start + data_buf.len(), 4).unwrap()
                - (data_start + data_buf.len());
            if pad > 0 {
                data_buf.resize(data_buf.len() + pad, 0u8);
            }
            let woff = (data_start + data_buf.len()) as u64;
            let mut sum = 0.0f64;
            for &w in ch.weights.as_ref().unwrap() {
                sum += w as f64;
                data_buf.extend_from_slice(&w.to_le_bytes());
            }
            total_weight += sum;
            (woff, sum)
        } else {
            (0u64, 0.0f64)
        };

        entries.push(ChunkSelEntry {
            chunk_uuid: ch.chunk_uuid,
            chunk_surviving_rows: surv,
            bitmap_len,
            chunk_weight_sum,
            bitmap_off,
            weights_off,
        });
    }

    let total_size = data_start + data_buf.len() + 4;
    if total_size > MAX_LDSV_PAGE_BYTES {
        return Err(Ldv2Error::InvalidArgument(format!(
            "LDSV page size {total_size} exceeds MAX_LDSV_PAGE_BYTES ({MAX_LDSV_PAGE_BYTES})"
        )));
    }

    let hdr = LdsvHeader {
        magic: LDSV_MAGIC,
        version: 1,
        flags: if has_weights {
            LDSV_FLAG_HAS_WEIGHTS
        } else {
            0
        },
        chunk_count: entries.len() as u32,
        reserved0: 0,
        total_selected_rows: total_rows,
        entries_off: LDSV_HEADER_SIZE as u64,
        total_weight_sum: total_weight,
        reserved1: [0u8; 20],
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

    let hash = blake3_128(&out);
    Ok((out, hash))
}

/// Decodes and validates an `LDSV` page with full anti-DoS checks (Rev 9: `MAX_LDSV_PAGE_BYTES`,
/// unique `chunk_uuid`s, non-overlapping bitmap/weight spans, `bitmap.len() == chunk_surviving_rows`,
/// and when `base_chunk_rows` is supplied, `bitmap.max() < base_chunk.num_rows`).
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
    let has_weights = (header.flags & LDSV_FLAG_HAS_WEIGHTS) != 0;
    if header.entries_off as usize != LDSV_HEADER_SIZE {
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
    let payload_end = bytes.len() - 4;
    if entries_end > payload_end {
        return Err(Ldv2Error::InvalidFormat(
            "truncated LDSV ChunkSelEntry[]".into(),
        ));
    }

    let mut seen_uuids = HashSet::with_capacity(cc);
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let mut chunks = Vec::with_capacity(cc);
    let mut row_sum = 0u64;

    for i in 0..cc {
        let base = LDSV_HEADER_SIZE + i * CHUNK_SEL_ENTRY_SIZE;
        let e = read_chunk_sel_entry(&bytes[base..base + CHUNK_SEL_ENTRY_SIZE])?;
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
            let w_bytes = (e.chunk_surviving_rows as u64) * 4;
            let w_end = e
                .weights_off
                .checked_add(w_bytes)
                .ok_or_else(|| Ldv2Error::InvalidFormat("LDSV weights_off overflow".into()))?;
            if e.weights_off < entries_end as u64 || w_end > payload_end as u64 {
                return Err(Ldv2Error::InvalidFormat(
                    "LDSV weights span out of bounds".into(),
                ));
            }
            spans.push((e.weights_off, w_end));
            let mut ws = Vec::with_capacity(e.chunk_surviving_rows as usize);
            for c in bytes[e.weights_off as usize..w_end as usize]
                .as_chunks::<4>()
                .0
            {
                let v = f32::from_le_bytes(*c);
                if !v.is_finite() || v < 0.0 {
                    return Err(Ldv2Error::InvalidFormat(
                        "LDSV weight is non-finite or negative".into(),
                    ));
                }
                ws.push(v);
            }
            Some(ws)
        } else {
            if e.weights_off != 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "LDSV weights_off must be 0 when !HAS_WEIGHTS".into(),
                ));
            }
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

    spans.sort_unstable();
    for w in spans.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(Ldv2Error::InvalidFormat(
                "overlapping bitmap/weights spans in LDSV page".into(),
            ));
        }
    }

    Ok(DecodedSelectionPage { header, chunks })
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
    fn read_bytes16(&mut self) -> Ldv2Result<[u8; 16]> {
        Ok(self.take(16)?.try_into().unwrap())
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
        .and_then(|n| n.checked_mul(8))
        .and_then(|a| num_pages.checked_mul(16).and_then(|b| a.checked_add(b)))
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
    let mut page_hashes = Vec::with_capacity(num_pages);
    for _ in 0..num_pages {
        page_hashes.push(c.read_bytes16()?);
    }
    c.ensure_eof()?;
    Ok(BasePageTable {
        page_row_prefix,
        page_hashes,
    })
}

fn decode_sidecar_layers(data: &[u8], num_pages: usize) -> Ldv2Result<Vec<SidecarLayerEntry>> {
    let mut c = Cursor::new(data);
    let count = c.read_u32()? as usize;
    if count > data.len() / 12 {
        return Err(Ldv2Error::InvalidFormat(
            "implausible sidecar layer count".into(),
        ));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let layer_id = c.read_u32()?;
        let layer_name = c.read_str()?;
        let base_snapshot_id = c.read_str()?;
        let req_bytes = num_pages
            .checked_mul(16)
            .ok_or_else(|| Ldv2Error::InvalidFormat("sidecar page count overflow".into()))?;
        if req_bytes > c.data.len().saturating_sub(c.pos) {
            return Err(Ldv2Error::InvalidFormat(
                "truncated sidecar layer page hashes".into(),
            ));
        }
        let mut hashes = Vec::with_capacity(num_pages);
        for _ in 0..num_pages {
            hashes.push(c.read_bytes16()?);
        }
        out.push(SidecarLayerEntry {
            layer_id,
            layer_name,
            base_snapshot_id,
            sidecar_page_hashes: hashes,
        });
    }
    c.ensure_eof()?;
    Ok(out)
}

fn decode_selection_views(data: &[u8], num_pages: usize) -> Ldv2Result<Vec<SelectionViewEntry>> {
    let mut c = Cursor::new(data);
    let count = c.read_u32()? as usize;
    if count > data.len() / 16 {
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
        let req_bytes = num_pages
            .checked_mul(16)
            .ok_or_else(|| Ldv2Error::InvalidFormat("selection view page count overflow".into()))?;
        if req_bytes > c.data.len().saturating_sub(c.pos) {
            return Err(Ldv2Error::InvalidFormat(
                "truncated selection view page hashes".into(),
            ));
        }
        let mut hashes = Vec::with_capacity(num_pages);
        for _ in 0..num_pages {
            hashes.push(c.read_bytes16()?);
        }
        out.push(SelectionViewEntry {
            view_name,
            parent_view,
            total_selected_rows,
            predicate_desc,
            view_page_hashes: hashes,
        });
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

fn write_dir_page_header(out: &mut Vec<u8>, h: &DirPageHeader) {
    let start = out.len();
    out.extend_from_slice(&h.magic);
    out.extend_from_slice(&h.version.to_le_bytes());
    out.extend_from_slice(&h.flags.to_le_bytes());
    out.extend_from_slice(&h.reserved0.to_le_bytes());
    out.extend_from_slice(&h.chunk_count.to_le_bytes());
    out.extend_from_slice(&h.total_rows.to_le_bytes());
    out.extend_from_slice(&h.entry_offsets_off.to_le_bytes());
    out.extend_from_slice(&h.entries_off.to_le_bytes());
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
    let version = u16::from_le_bytes(buf[4..6].try_into().unwrap());
    if version != 1 {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported LDPG version {version}"
        )));
    }
    let flags = u16::from_le_bytes(buf[6..8].try_into().unwrap());
    if flags & !DIR_PAGE_FLAG_IS_SIDECAR != 0 {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unknown LDPG flags {flags:#06x}"
        )));
    }
    let reserved0 = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    let reserved1: [u8; 20] = buf[40..60].try_into().unwrap();
    if reserved0 != 0 || reserved1 != [0u8; 20] {
        return Err(Ldv2Error::InvalidFormat(
            "non-zero reserved bytes in DirPageHeader".into(),
        ));
    }
    Ok(DirPageHeader {
        magic,
        version,
        flags,
        reserved0,
        chunk_count: u32::from_le_bytes(buf[12..16].try_into().unwrap()),
        total_rows: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
        entry_offsets_off: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
        entries_off: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
        reserved1,
        header_crc32c: stored_crc,
    })
}

fn write_chunk_dir_header(out: &mut Vec<u8>, h: &ChunkDirHeader) {
    out.extend_from_slice(&h.chunk_uuid);
    out.extend_from_slice(&h.schema_fingerprint.to_le_bytes());
    out.extend_from_slice(&h.chunk_bytes.to_le_bytes());
    out.extend_from_slice(&h.footer_off.to_le_bytes());
    out.extend_from_slice(&h.num_rows.to_le_bytes());
    out.extend_from_slice(&h.key_id.to_le_bytes());
    out.extend_from_slice(&h.footer_len.to_le_bytes());
    out.extend_from_slice(&h.span_count.to_le_bytes());
    out.extend_from_slice(&h.zone_map_count.to_le_bytes());
}

fn read_chunk_dir_header(buf: &[u8]) -> Ldv2Result<ChunkDirHeader> {
    if buf.len() < CHUNK_DIR_HEADER_SIZE {
        return Err(Ldv2Error::InvalidFormat("truncated ChunkDirHeader".into()));
    }
    Ok(ChunkDirHeader {
        chunk_uuid: buf[0..16].try_into().unwrap(),
        schema_fingerprint: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
        chunk_bytes: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
        footer_off: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
        num_rows: u32::from_le_bytes(buf[40..44].try_into().unwrap()),
        key_id: u32::from_le_bytes(buf[44..48].try_into().unwrap()),
        footer_len: u32::from_le_bytes(buf[48..52].try_into().unwrap()),
        span_count: u16::from_le_bytes(buf[52..54].try_into().unwrap()),
        zone_map_count: u16::from_le_bytes(buf[54..56].try_into().unwrap()),
    })
}

fn write_sidecar_chunk_dir_header(out: &mut Vec<u8>, h: &SidecarChunkDirHeader) {
    out.extend_from_slice(&h.sidecar_uuid);
    out.extend_from_slice(&h.base_chunk_uuid);
    out.extend_from_slice(&h.schema_fingerprint.to_le_bytes());
    out.extend_from_slice(&h.chunk_bytes.to_le_bytes());
    out.extend_from_slice(&h.footer_off.to_le_bytes());
    out.extend_from_slice(&h.num_rows.to_le_bytes());
    out.extend_from_slice(&h.key_id.to_le_bytes());
    out.extend_from_slice(&h.footer_len.to_le_bytes());
    out.extend_from_slice(&h.span_count.to_le_bytes());
    out.extend_from_slice(&h.zone_map_count.to_le_bytes());
}

fn read_sidecar_chunk_dir_header(buf: &[u8]) -> Ldv2Result<SidecarChunkDirHeader> {
    if buf.len() < SIDECAR_CHUNK_DIR_HEADER_SIZE {
        return Err(Ldv2Error::InvalidFormat(
            "truncated SidecarChunkDirHeader".into(),
        ));
    }
    Ok(SidecarChunkDirHeader {
        sidecar_uuid: buf[0..16].try_into().unwrap(),
        base_chunk_uuid: buf[16..32].try_into().unwrap(),
        schema_fingerprint: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
        chunk_bytes: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
        footer_off: u64::from_le_bytes(buf[48..56].try_into().unwrap()),
        num_rows: u32::from_le_bytes(buf[56..60].try_into().unwrap()),
        key_id: u32::from_le_bytes(buf[60..64].try_into().unwrap()),
        footer_len: u32::from_le_bytes(buf[64..68].try_into().unwrap()),
        span_count: u16::from_le_bytes(buf[68..70].try_into().unwrap()),
        zone_map_count: u16::from_le_bytes(buf[70..72].try_into().unwrap()),
    })
}

fn write_dir_span_entry(out: &mut Vec<u8>, s: &DirSpanEntry) {
    out.extend_from_slice(&s.id.to_le_bytes());
    out.push(s.kind);
    out.push(s.codec_id);
    out.push(s.codec_param);
    out.push(s.reserved0);
    out.extend_from_slice(&s.flags.to_le_bytes());
    out.extend_from_slice(&s.physical_elem_dtype_id.to_le_bytes());
    out.extend_from_slice(&s.row_stride.to_le_bytes());
    out.extend_from_slice(&s.region_off.to_le_bytes());
    out.extend_from_slice(&s.region_len.to_le_bytes());
    out.extend_from_slice(&s.data_rel_off.to_le_bytes());
    out.extend_from_slice(&s.frame_table_rel_off.to_le_bytes());
}

fn read_dir_span_entry(buf: &[u8]) -> Ldv2Result<DirSpanEntry> {
    if buf[7] != 0 {
        return Err(Ldv2Error::InvalidFormat(
            "non-zero reserved0 in DirSpanEntry".into(),
        ));
    }
    let kind = buf[4];
    if kind > 1 {
        return Err(Ldv2Error::InvalidFormat(format!(
            "invalid DirSpanEntry kind {kind}"
        )));
    }
    let codec_id = buf[5];
    if codec_id > CODEC_ZSTD {
        return Err(Ldv2Error::InvalidFormat(format!(
            "invalid DirSpanEntry codec_id {codec_id}"
        )));
    }
    let region_off = u64::from_le_bytes(buf[16..24].try_into().unwrap());
    let region_len = u64::from_le_bytes(buf[24..32].try_into().unwrap());
    let data_rel_off = u64::from_le_bytes(buf[32..40].try_into().unwrap());
    let frame_table_rel_off = u64::from_le_bytes(buf[40..48].try_into().unwrap());
    region_off.checked_add(region_len).ok_or_else(|| {
        Ldv2Error::InvalidFormat("DirSpanEntry region_off+region_len overflow".into())
    })?;
    if data_rel_off > region_len || frame_table_rel_off > region_len {
        return Err(Ldv2Error::InvalidFormat(
            "DirSpanEntry relative offset exceeds region_len".into(),
        ));
    }
    Ok(DirSpanEntry {
        id: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
        kind,
        codec_id,
        codec_param: buf[6],
        reserved0: buf[7],
        flags: u16::from_le_bytes(buf[8..10].try_into().unwrap()),
        physical_elem_dtype_id: u16::from_le_bytes(buf[10..12].try_into().unwrap()),
        row_stride: u32::from_le_bytes(buf[12..16].try_into().unwrap()),
        region_off,
        region_len,
        data_rel_off,
        frame_table_rel_off,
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
    out.extend_from_slice(&h.version.to_le_bytes());
    out.extend_from_slice(&h.flags.to_le_bytes());
    out.extend_from_slice(&h.chunk_count.to_le_bytes());
    out.extend_from_slice(&h.reserved0.to_le_bytes());
    out.extend_from_slice(&h.total_selected_rows.to_le_bytes());
    out.extend_from_slice(&h.entries_off.to_le_bytes());
    out.extend_from_slice(&h.total_weight_sum.to_le_bytes());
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
    let version = u16::from_le_bytes(buf[4..6].try_into().unwrap());
    if version != 1 {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported LDSV version {version}"
        )));
    }
    let flags = u16::from_le_bytes(buf[6..8].try_into().unwrap());
    if flags & !LDSV_FLAG_HAS_WEIGHTS != 0 {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unknown LDSV flags {flags:#06x}"
        )));
    }
    let reserved0 = u32::from_le_bytes(buf[12..16].try_into().unwrap());
    let reserved1: [u8; 20] = buf[40..60].try_into().unwrap();
    if reserved0 != 0 || reserved1 != [0u8; 20] {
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
        version,
        flags,
        chunk_count: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
        reserved0,
        total_selected_rows: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
        entries_off: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
        total_weight_sum,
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
}

fn read_chunk_sel_entry(buf: &[u8]) -> Ldv2Result<ChunkSelEntry> {
    let wsum = f64::from_le_bytes(buf[24..32].try_into().unwrap());
    if !wsum.is_finite() || wsum < 0.0 {
        return Err(Ldv2Error::InvalidFormat(
            "invalid ChunkSelEntry chunk_weight_sum".into(),
        ));
    }
    Ok(ChunkSelEntry {
        chunk_uuid: buf[0..16].try_into().unwrap(),
        chunk_surviving_rows: u32::from_le_bytes(buf[16..20].try_into().unwrap()),
        bitmap_len: u32::from_le_bytes(buf[20..24].try_into().unwrap()),
        chunk_weight_sum: wsum,
        bitmap_off: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
        weights_off: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
    })
}
