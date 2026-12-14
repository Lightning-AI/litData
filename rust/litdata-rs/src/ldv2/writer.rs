//! Contract 1 Streaming Reference Writer for `.ld2` and `.col.ld2` chunks.
//!
//! Enforces canonical tight region packing, 64B / 4KiB alignment with `0x00` padding,
//! auto-packed `ColumnGroup 0`, dual-bounded framing, configurable stripe CRCs (default 256 KiB),
//! scalar ZoneMaps, domain-separated `AES-256-GCM` + `FooterAuthTag`, and canonical `xxHash3-64`
//! `schema_fingerprint`.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt;
use std::io::Write;
use std::path::Path;

use rayon::prelude::*;

use crate::ldv2::codecs::{
    bitpack_encode_into, checked_bitpack_encoded_len_param, choose_stripe_shift, compress_frame,
    compute_scalar_zone_map, compute_stripe_crcs_with_shift, BitpackParam, ZoneMapStats,
};
use crate::ldv2::crypto::{
    ChunkKeys, STREAM_KIND_COLUMN_DATA, STREAM_KIND_COLUMN_FRAME_TABLE,
    STREAM_KIND_COLUMN_VALIDITY, STREAM_KIND_GROUP_DATA, STREAM_KIND_GROUP_FRAME_TABLE,
};
use crate::ldv2::format::{
    align_up_usize, bitmap_bytes, compute_schema_fingerprint, generate_uuid_v4,
    is_integer_or_timestamp, is_primitive_scalar, is_sub_byte_dtype, is_valid_list_elem_dtype,
    is_valid_tensor_elem_dtype, primitive_byte_width, tensor_row_byte_width, BlobRefRow,
    BlobRefTables, ColumnDescriptor, ColumnGroupDescriptor, FileHeader, FileTrailer, FooterHeader,
    FrameDescriptor, Ldv2Error, Ldv2Result, SchemaFingerprintInput, SidecarProvenance,
    TlvRecordHeader, VideoSegmentRow, BLOB_REF_ROW_SIZE, CODEC_ADAPTIVE, CODEC_BITPACK, CODEC_LZ4,
    CODEC_NONE, CODEC_ZSTD, COLUMN_DESC_SIZE, COLUMN_GROUP_DESC_SIZE, COL_FLAG_ALIGN_4K,
    COL_FLAG_ENCRYPTED, COL_FLAG_HAS_STRIPE_CRCS, COL_FLAG_NULLABLE,
    DEFAULT_MAX_FRAME_UNCOMPRESSED_BYTES, ENC_ARROW_PASSTHROUGH, ENC_BLOB_REF, ENC_FIXED_WIDTH,
    ENC_LIST_VARLEN, ENC_PACKED_GROUP_MEMBER, ENC_TEMPORAL_ARRAY, ENC_VARLEN, ENC_VAR_TENSOR,
    ENC_VIDEO_SEGMENT, FILE_HEADER_MAGIC, FILE_HEADER_SIZE, FILE_KIND_BASE_CHUNK,
    FILE_KIND_SIDECAR_CHUNK, FILE_TRAILER_MAGIC, FILE_TRAILER_SIZE, FLAG_ALIGN_4K,
    FLAG_ENCRYPTED_AES_256_GCM, FLAG_HAS_STRIPE_CRCS, FLAG_SPARSE_PATCH, FOOTER_VERSION,
    FORMAT_MAJOR, FORMAT_MINOR, FORMAT_VERSION_U16, GROUP_FLAG_ALIGN_4K, GROUP_FLAG_ENCRYPTED,
    GROUP_FLAG_HAS_STRIPE_CRCS, MAX_FOOTER_BYTES, MAX_FRAME_COUNT, MAX_USER_METADATA_COUNT,
    STRIPE_SHIFT_INLINE, TLV_BLOB_REF_TABLES, TLV_COLUMN_DESCRIPTORS, TLV_FLAG_REQUIRED,
    TLV_GROUP_DESCRIPTORS, TLV_PYTREE_SPEC, TLV_SHAPE_TABLE, TLV_SIDECAR_PROVENANCE,
    TLV_SPARSE_ROW_MAP, TLV_STRING_TABLE, TLV_USER_METADATA, TRAILER_FLAG_HAS_FOOTER_AUTH_TAG,
    TYPE_ARROW_PASSTHROUGH, TYPE_BINARY, TYPE_BLOB_REF, TYPE_BOOL, TYPE_FIXED_TENSOR, TYPE_LIST,
    TYPE_TEMPORAL_ARRAY, TYPE_UTF8, TYPE_VAR_TENSOR, TYPE_VIDEO_SEGMENT, VIDEO_SEGMENT_ROW_SIZE,
};
use crate::ldv2::install_or_run_in_ldv2_pool;

/// Payload data for a single column in a chunk.
#[derive(Clone, Debug)]
pub enum ColumnPayload {
    /// Primitive scalar column (`TYPE_BOOL..=TYPE_TIMESTAMP_NS`).
    /// For `TYPE_BOOL`, provide `num_rows` bytes of `0x00`/`0x01`; the writer bit-packs
    /// automatically if stored standalone and preserves `u8` (`0`/`1`) when packed into a group.
    Scalar {
        logical_type_id: u16,
        data: Vec<u8>,
    },
    /// Fixed-shape C-contiguous N-D tensor (`elem_dtype_id` in `1..=17`, every dim `> 0`).
    FixedTensor {
        elem_dtype_id: u16,
        shape: Vec<u32>,
        data: Vec<u8>,
    },
    /// Variable-length `UTF8` (`TYPE_UTF8`) or `BINARY` (`TYPE_BINARY`).
    VarLen {
        is_utf8: bool,
        offsets: Vec<u64>, // length num_rows + 1
        data: Vec<u8>,
    },
    /// Ragged list (`list_depth` in `1..=4`, `elem_dtype_id` in `1..=19`).
    ListVarLen {
        elem_dtype_id: u16,
        list_depth: u8,
        offset_levels: Vec<Vec<u64>>,
        data: Vec<u8>,
    },
    /// Variable-shape N-D tensor (`elem_dtype_id` in `1..=17`, `shape_dims` uses 0=dynamic, >0=static).
    VarTensor {
        elem_dtype_id: u16,
        shape_dims: Vec<u32>,
        row_offsets: Vec<u64>, // length num_rows + 1 (in elements)
        row_shapes: Vec<u32>,  // length num_rows * shape_dims.len()
        data: Vec<u8>,
    },
    BlobRef {
        rows: Vec<BlobRefRow>,
    },
    VideoSegment {
        rows: Vec<VideoSegmentRow>,
    },
    TemporalArray {
        clip_offsets: Vec<u64>,  // length num_rows + 1
        frame_offsets: Vec<u64>, // length clip_offsets.last() + 1
        data: Vec<u8>,
    },
    /// Self-contained Arrow IPC stream frames (`(row_count, ipc_bytes)`).
    ArrowPassthrough {
        frames: Vec<(u32, Vec<u8>)>,
    },
}

/// Specification + values for one column to write into an `.ld2` / `.col.ld2` chunk.
#[derive(Clone, Debug)]
pub struct ColumnInput {
    pub column_id: u32,
    pub name: String,
    pub payload: ColumnPayload,
    /// `None` = non-nullable; `Some(bitmap)` = LSB-first validity bitmap of length `ceil(num_rows / 8)`.
    pub validity: Option<Vec<u8>>,
    pub codec_id: u8,
    pub codec_param: u8,
    /// When true, prevents auto-packing into `ColumnGroup 0`.
    pub force_standalone: bool,
    /// Optional explicit group override (when `Some(gid)` on a non-nullable fixed-width column).
    pub explicit_group_id: Option<u32>,
    /// Per-column 4 KiB GDS / O_DIRECT alignment opt-in (M5).
    pub align_4k: bool,
}

impl ColumnInput {
    pub fn scalar(
        column_id: u32,
        name: impl Into<String>,
        logical_type_id: u16,
        data: Vec<u8>,
    ) -> Self {
        Self {
            column_id,
            name: name.into(),
            payload: ColumnPayload::Scalar {
                logical_type_id,
                data,
            },
            validity: None,
            codec_id: CODEC_NONE,
            codec_param: 0,
            force_standalone: false,
            explicit_group_id: None,
            align_4k: false,
        }
    }

    pub fn with_validity(mut self, validity: Vec<u8>) -> Self {
        self.validity = Some(validity);
        self
    }

    pub fn with_codec(mut self, codec_id: u8, codec_param: u8) -> Self {
        self.codec_id = codec_id;
        self.codec_param = codec_param;
        self
    }

    pub fn standalone(mut self) -> Self {
        self.force_standalone = true;
        self
    }

    pub fn with_align_4k(mut self, align_4k: bool) -> Self {
        self.align_4k = align_4k;
        self
    }
}

/// Chunk-level write configuration.
#[derive(Clone)]
pub struct ChunkWriteOptions {
    pub chunk_uuid: Option<[u8; 16]>,
    pub file_kind: u32,
    pub align_4k: bool,
    pub enable_stripe_crcs: bool,
    /// Optional explicit stripe shift (`0` = inline 4 B CRC, `16..=22` = `2^s` byte stripes;
    /// `None` = auto: inline `0` for `<= 256 KiB`, `18` (`256 KiB`) for `> 256 KiB`, M6).
    pub stripe_shift: Option<u8>,
    pub encryption: Option<(u32, [u8; 32])>,
    pub allow_plaintext_zone_maps: bool,
    pub max_frame_rows: u32,
    pub max_frame_uncompressed_bytes: usize,
    pub group_codecs: Vec<(u32, u8, u8)>, // optional (group_id, codec_id, codec_param)
    pub pytree_spec: Option<String>,
    pub sidecar_provenance: Option<SidecarProvenance>,
    pub user_metadata: Vec<(String, String)>,
    pub blob_ref_tables: Option<BlobRefTables>,
    /// Optional extra TLVs (e.g., for testing forward-compatibility with unknown tags).
    pub extra_tlvs: Vec<(u16, u16, Vec<u8>)>,
    /// Optional sorted unique base-chunk row indices for sparse `.col.ld2` row-patch overlays
    /// (`FLAG_SPARSE_PATCH` + `TLV_SPARSE_ROW_MAP`). Must have `len == num_rows` and all entries
    /// `< sidecar_provenance.base_num_rows`.
    pub sparse_row_indices: Option<Vec<u32>>,
    /// Whether `write_chunk_to_file` calls `fsync()` per shard before rename (default `true`;
    /// set `false` during bulk parallel ingest where durability is committed at manifest publish).
    pub sync_file: bool,
}

impl Default for ChunkWriteOptions {
    fn default() -> Self {
        Self {
            chunk_uuid: None,
            file_kind: FILE_KIND_BASE_CHUNK,
            align_4k: false,
            enable_stripe_crcs: true,
            stripe_shift: None,
            encryption: None,
            allow_plaintext_zone_maps: false,
            max_frame_rows: 1024,
            max_frame_uncompressed_bytes: 1024 * 1024, // 1 MiB
            group_codecs: Vec::new(),
            pytree_spec: None,
            sidecar_provenance: None,
            user_metadata: Vec::new(),
            blob_ref_tables: None,
            extra_tlvs: Vec::new(),
            sparse_row_indices: None,
            sync_file: true,
        }
    }
}

impl fmt::Debug for ChunkWriteOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let enc_display = self
            .encryption
            .as_ref()
            .map(|(key_id, _)| (*key_id, "<REDACTED>"));
        f.debug_struct("ChunkWriteOptions")
            .field("chunk_uuid", &self.chunk_uuid)
            .field("file_kind", &self.file_kind)
            .field("align_4k", &self.align_4k)
            .field("enable_stripe_crcs", &self.enable_stripe_crcs)
            .field("stripe_shift", &self.stripe_shift)
            .field("encryption", &enc_display)
            .field("allow_plaintext_zone_maps", &self.allow_plaintext_zone_maps)
            .field("max_frame_rows", &self.max_frame_rows)
            .field(
                "max_frame_uncompressed_bytes",
                &self.max_frame_uncompressed_bytes,
            )
            .field("group_codecs", &self.group_codecs)
            .field("pytree_spec", &self.pytree_spec)
            .field("sidecar_provenance", &self.sidecar_provenance)
            .field("user_metadata", &self.user_metadata)
            .field("blob_ref_tables", &self.blob_ref_tables)
            .field("extra_tlvs", &self.extra_tlvs)
            .field("sparse_row_indices", &self.sparse_row_indices)
            .field("sync_file", &self.sync_file)
            .finish()
    }
}

impl Drop for ChunkWriteOptions {
    fn drop(&mut self) {
        if let Some((_, ref mut key)) = self.encryption {
            zeroize::Zeroize::zeroize(key);
        }
    }
}

/// Computes the 256-bit unencrypted Merkle footer anchor (M6):
/// `BLAKE3-256(FileHeader[0..64] || Footer[0..footer_len] || FileTrailer[0..16])`.
pub fn compute_unencrypted_footer_blake3(
    header_bytes: &[u8; FILE_HEADER_SIZE],
    footer_bytes: &[u8],
    trailer_bytes: &[u8; FILE_TRAILER_SIZE],
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(header_bytes);
    hasher.update(footer_bytes);
    hasher.update(trailer_bytes);
    *hasher.finalize().as_bytes()
}

/// Result of writing a chunk, returning both raw bytes and parsed descriptors for `LDPG` indexing.
#[derive(Clone, Debug)]
pub struct WrittenChunk {
    pub bytes: Vec<u8>,
    pub header: FileHeader,
    pub footer_off: u64,
    pub footer_len: u32,
    pub footer_crc32c: u32,
    /// `FooterAuthTag` (HMAC-SHA256) when encrypted, or `BLAKE3-256(FileHeader || Footer || FileTrailer)` when unencrypted (M6).
    pub footer_auth_or_blake3: [u8; 32],
    pub schema_fingerprint: u64,
    pub groups: Vec<ColumnGroupDescriptor>,
    pub columns: Vec<ColumnDescriptor>,
    pub shape_table: Vec<u32>,
    /// Present for `.col.ld2` sidecar chunks (`SidecarProvenance.base_num_rows`).
    pub sidecar_base_num_rows: Option<u32>,
}

/// Writes an `.ld2` or `.col.ld2` chunk to an in-memory `WrittenChunk`.
pub fn write_chunk_to_vec(
    num_rows: u32,
    mut columns_in: Vec<ColumnInput>,
    opts: &ChunkWriteOptions,
) -> Ldv2Result<WrittenChunk> {
    if columns_in.is_empty() {
        return Err(Ldv2Error::InvalidArgument(
            "chunk must contain at least one column".into(),
        ));
    }
    if num_rows == u32::MAX {
        return Err(Ldv2Error::InvalidArgument(
            "num_rows must be <= u32::MAX - 1".into(),
        ));
    }
    if opts.file_kind != FILE_KIND_BASE_CHUNK && opts.file_kind != FILE_KIND_SIDECAR_CHUNK {
        return Err(Ldv2Error::InvalidArgument("invalid file_kind".into()));
    }
    if opts.file_kind == FILE_KIND_SIDECAR_CHUNK && opts.sidecar_provenance.is_none() {
        return Err(Ldv2Error::InvalidArgument(
            "SIDECAR_CHUNK requires sidecar_provenance".into(),
        ));
    }
    let sparse_row_map_bytes: Option<Vec<u8>> = if let Some(ref srows) = opts.sparse_row_indices {
        if opts.file_kind != FILE_KIND_SIDECAR_CHUNK {
            return Err(Ldv2Error::InvalidArgument(
                "sparse_row_indices requires FILE_KIND_SIDECAR_CHUNK".into(),
            ));
        }
        let prov = opts.sidecar_provenance.as_ref().ok_or_else(|| {
            Ldv2Error::InvalidArgument("sparse_row_indices requires sidecar_provenance".into())
        })?;
        if prov.base_num_rows == u32::MAX {
            return Err(Ldv2Error::InvalidArgument(
                "sidecar_provenance.base_num_rows == u32::MAX violates contract invariant".into(),
            ));
        }
        if srows.len() != num_rows as usize {
            return Err(Ldv2Error::InvalidArgument(format!(
                "sparse_row_indices len {} != num_rows {num_rows}",
                srows.len()
            )));
        }
        let mut bm = roaring::RoaringBitmap::new();
        let mut prev: Option<u32> = None;
        for &r in srows {
            if r >= prov.base_num_rows {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "sparse_row_indices entry {r} >= base_num_rows {}",
                    prov.base_num_rows
                )));
            }
            if let Some(p) = prev {
                if r <= p {
                    return Err(Ldv2Error::InvalidArgument(
                        "sparse_row_indices must be strictly ascending and unique".into(),
                    ));
                }
            }
            prev = Some(r);
            bm.insert(r);
        }
        let mut buf = Vec::with_capacity(bm.serialized_size());
        bm.serialize_into(&mut buf)
            .map_err(|e| Ldv2Error::Io(format!("RoaringBitmap serialize failed: {e}")))?;
        Some(buf)
    } else {
        None
    };
    if opts.user_metadata.len() > MAX_USER_METADATA_COUNT as usize {
        return Err(Ldv2Error::InvalidArgument(
            "user_metadata exceeds 4096 entries".into(),
        ));
    }

    // Sort columns by ascending column_id and validate uniqueness of column_ids and names.
    columns_in.sort_by_key(|c| c.column_id);
    let mut seen_ids = HashSet::new();
    let mut seen_names = HashSet::new();
    let mut needs_blob_tables = false;
    for col in &columns_in {
        if !seen_ids.insert(col.column_id) {
            return Err(Ldv2Error::InvalidArgument(format!(
                "duplicate column_id {}",
                col.column_id
            )));
        }
        if !seen_names.insert(col.name.as_str()) {
            return Err(Ldv2Error::InvalidArgument(format!(
                "duplicate column name '{}'",
                col.name
            )));
        }
        if matches!(
            col.payload,
            ColumnPayload::BlobRef { .. } | ColumnPayload::VideoSegment { .. }
        ) {
            needs_blob_tables = true;
        }
        if let Some(bm) = &col.validity {
            let expected_bm = bitmap_bytes(num_rows);
            if bm.len() != expected_bm {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "column '{}' validity len {} != expected {expected_bm}",
                    col.name,
                    bm.len()
                )));
            }
            validate_trailing_bitmap_zero(bm, num_rows)?;
        }
    }
    if needs_blob_tables && opts.blob_ref_tables.is_none() {
        return Err(Ldv2Error::InvalidArgument(
            "BLOB_REF / VIDEO_SEGMENT columns require blob_ref_tables".into(),
        ));
    }

    let chunk_uuid = match opts.chunk_uuid {
        Some(u) => u,
        None => generate_uuid_v4()?,
    };
    let (encrypted, key_id, chunk_keys) = match opts.encryption {
        Some((kid, ref dek)) => {
            if kid == 0 {
                return Err(Ldv2Error::InvalidArgument(
                    "encryption key_id must be non-zero".into(),
                ));
            }
            (true, kid, Some(ChunkKeys::derive(dek, chunk_uuid)?))
        }
        None => (false, 0, None),
    };

    let align = if opts.align_4k { 4096usize } else { 64usize };

    // Assign eligible non-nullable fixed-width columns to ColumnGroups.
    // Explicit `explicit_group_id` is always honored.
    // Auto-packing into group 0 is limited to narrow schemas (<= 3 auto-eligible columns AND
    // <= 24 total payload bytes/row) so wide tabular/multimodal schemas (e.g. 15+ scalars) stay
    // standalone and avoid 10-18x read amplification on 1-2 column projections locally and on S3/R2.
    let mut auto_candidates: Vec<(usize, usize)> = Vec::new();
    let mut has_explicit_group0 = false;
    for (idx, col) in columns_in.iter().enumerate() {
        if col.explicit_group_id == Some(0) {
            has_explicit_group0 = true;
        }
        let can_pack = col.explicit_group_id.is_none()
            && col.validity.is_none()
            && !col.force_standalone
            && !col.align_4k
            && col.codec_id == CODEC_NONE;
        if can_pack {
            if let Some((width, _)) = packed_member_width_and_align(&col.payload)? {
                let auto_eligible = match &col.payload {
                    ColumnPayload::Scalar { .. } => width <= 8,
                    ColumnPayload::FixedTensor { .. } => width <= 16,
                    _ => false,
                };
                if auto_eligible {
                    auto_candidates.push((idx, width));
                }
            }
        }
    }
    let auto_total_width: usize = auto_candidates.iter().map(|(_, w)| *w).sum();
    let allow_auto_group0 =
        !has_explicit_group0 && auto_candidates.len() <= 3 && auto_total_width <= 24;

    let mut group_members: Vec<Vec<usize>> = Vec::new();
    let mut col_group_assignment: Vec<Option<u32>> = vec![None; columns_in.len()];

    for (idx, col) in columns_in.iter().enumerate() {
        let target_gid = if let Some(explicit) = col.explicit_group_id {
            if col.validity.is_some() {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "nullable column '{}' cannot be in a ColumnGroup",
                    col.name
                )));
            }
            if col.codec_id != CODEC_NONE {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "column '{}' in explicit ColumnGroup {explicit} must use codec_id == CODEC_NONE; configure group compression via opts.group_codecs",
                    col.name
                )));
            }
            if packed_member_width_and_align(&col.payload)?.is_none() {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "column '{}' type is not eligible for ColumnGroup packing",
                    col.name
                )));
            }
            Some(explicit)
        } else if allow_auto_group0 && auto_candidates.iter().any(|(i, _)| *i == idx) {
            Some(0)
        } else {
            None
        };

        if let Some(gid) = target_gid {
            let g = gid as usize;
            if g >= columns_in.len() {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "explicit ColumnGroup id {g} exceeds column count {}",
                    columns_in.len()
                )));
            }
            if g >= group_members.len() {
                group_members.resize_with(g + 1, Vec::new);
            }
            group_members[g].push(idx);
            col_group_assignment[idx] = Some(gid);
        }
    }

    // Ensure group_ids are contiguous 0..num_groups with no empty groups.
    for (gid, members) in group_members.iter().enumerate() {
        if members.is_empty() {
            return Err(Ldv2Error::InvalidArgument(format!(
                "explicit ColumnGroup {gid} has no members (group_ids must be contiguous)"
            )));
        }
    }

    // Build STRING_TABLE and SHAPE_TABLE and prepare descriptors.
    let mut string_table = Vec::<u8>::new();
    let mut shape_table = Vec::<u32>::new();
    let mut col_descs = vec![ColumnDescriptor::default(); columns_in.len()];
    let mut group_descs = Vec::<ColumnGroupDescriptor>::with_capacity(group_members.len());

    // Pre-populate column metadata (names, shapes, logical types, encoding IDs, M1 stats).
    for (idx, col) in columns_in.iter().enumerate() {
        let name_off = string_table.len() as u32;
        string_table.extend_from_slice(col.name.as_bytes());
        let name_len = col.name.len() as u32;

        let d = &mut col_descs[idx];
        d.column_id = col.column_id;
        d.name_str_off = name_off;
        d.name_str_len = name_len;
        d.codec_id = col.codec_id;
        d.codec_param = col.codec_param;
        let null_count: u32 = if let Some(bm) = &col.validity {
            d.flags |= COL_FLAG_NULLABLE;
            count_null_rows(bm, num_rows)
        } else {
            0
        };
        let non_null_rows = (num_rows - null_count) as u64;
        d.null_count = null_count;
        if encrypted {
            d.flags |= COL_FLAG_ENCRYPTED;
        }
        if col.align_4k {
            d.flags |= COL_FLAG_ALIGN_4K;
        }

        match &col.payload {
            ColumnPayload::Scalar {
                logical_type_id,
                data,
            } => {
                if !is_primitive_scalar(*logical_type_id) {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "invalid scalar logical_type_id {logical_type_id}"
                    )));
                }
                let w = primitive_byte_width(*logical_type_id).unwrap();
                if data.len() != (num_rows as usize) * w {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "scalar column '{}' byte len {} != num_rows({num_rows}) * {w}",
                        col.name,
                        data.len()
                    )));
                }
                if *logical_type_id == TYPE_BOOL && data.iter().any(|&b| b > 1) {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "BOOL column '{}' contains byte > 1",
                        col.name
                    )));
                }
                d.logical_type_id = *logical_type_id;
                d.encoding_id = if col_group_assignment[idx].is_some() {
                    ENC_PACKED_GROUP_MEMBER
                } else {
                    ENC_FIXED_WIDTH
                };
                d.total_elements = non_null_rows;
                d.uncompressed_bytes =
                    if *logical_type_id == TYPE_BOOL && d.encoding_id == ENC_FIXED_WIDTH {
                        bitmap_bytes(num_rows) as u64
                    } else {
                        data.len() as u64
                    };
            }
            ColumnPayload::FixedTensor {
                elem_dtype_id,
                shape,
                data,
            } => {
                if !is_valid_tensor_elem_dtype(*elem_dtype_id) {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "invalid FIXED_TENSOR elem_dtype_id {elem_dtype_id}"
                    )));
                }
                if shape.is_empty() || shape.len() > 8 || shape.contains(&0) {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "FIXED_TENSOR '{}' must have 1..=8 dims all > 0",
                        col.name
                    )));
                }
                let elems_per_row = checked_shape_product(shape)?;
                let row_bytes = tensor_row_byte_width(*elem_dtype_id, elems_per_row)
                    .ok_or_else(|| Ldv2Error::InvalidArgument("tensor row size overflow".into()))?;
                let expected = (num_rows as usize)
                    .checked_mul(row_bytes)
                    .ok_or_else(|| Ldv2Error::InvalidArgument("tensor size overflow".into()))?;
                if data.len() != expected {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "FIXED_TENSOR '{}' byte len {} != expected {expected}",
                        col.name,
                        data.len()
                    )));
                }
                if *elem_dtype_id == TYPE_BOOL && data.iter().any(|&b| b > 1) {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "BOOL tensor '{}' contains byte > 1",
                        col.name
                    )));
                }
                d.logical_type_id = TYPE_FIXED_TENSOR;
                d.elem_dtype_id = *elem_dtype_id;
                d.shape_ndim = shape.len() as u8;
                d.shape_off = (shape_table.len() * 4) as u32;
                shape_table.extend_from_slice(shape);
                d.encoding_id = if col_group_assignment[idx].is_some() {
                    ENC_PACKED_GROUP_MEMBER
                } else {
                    ENC_FIXED_WIDTH
                };
                d.total_elements = non_null_rows.saturating_mul(elems_per_row as u64);
                d.uncompressed_bytes = data.len() as u64;
            }
            ColumnPayload::VarLen {
                is_utf8,
                offsets,
                data,
            } => {
                validate_offsets(offsets, num_rows as usize, data.len() as u64, &col.name)?;
                if *is_utf8 {
                    for r in 0..num_rows as usize {
                        let s = offsets[r] as usize;
                        let e = offsets[r + 1] as usize;
                        if std::str::from_utf8(&data[s..e]).is_err() {
                            return Err(Ldv2Error::InvalidArgument(format!(
                                "UTF8 column '{}' row {r} is not valid UTF-8",
                                col.name
                            )));
                        }
                    }
                }
                d.logical_type_id = if *is_utf8 { TYPE_UTF8 } else { TYPE_BINARY };
                d.encoding_id = ENC_VARLEN;
                d.total_elements = data.len() as u64;
                d.uncompressed_bytes = data.len() as u64;
            }
            ColumnPayload::ListVarLen {
                elem_dtype_id,
                list_depth,
                offset_levels,
                data,
            } => {
                if !is_valid_list_elem_dtype(*elem_dtype_id) {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "invalid LIST elem_dtype_id {elem_dtype_id}"
                    )));
                }
                if *list_depth == 0 || *list_depth > 4 {
                    return Err(Ldv2Error::InvalidArgument(
                        "LIST list_depth must be in 1..=4".into(),
                    ));
                }
                let is_var_elem = matches!(*elem_dtype_id, TYPE_UTF8 | TYPE_BINARY);
                let expected_k = if is_var_elem {
                    (*list_depth as usize) + 1
                } else {
                    *list_depth as usize
                };
                if offset_levels.len() != expected_k {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "LIST '{}' requires {expected_k} offset levels, got {}",
                        col.name,
                        offset_levels.len()
                    )));
                }
                let mut prev_count = num_rows as usize;
                for (lvl_idx, lvl) in offset_levels.iter().enumerate() {
                    let is_last = lvl_idx + 1 == expected_k;
                    let expected_total = if is_last {
                        if is_var_elem {
                            Some(data.len() as u64)
                        } else {
                            let ew = primitive_byte_width(*elem_dtype_id).unwrap() as u64;
                            if !(data.len() as u64).is_multiple_of(ew) {
                                return Err(Ldv2Error::InvalidArgument(
                                    "LIST fixed payload not multiple of elem width".into(),
                                ));
                            }
                            Some((data.len() as u64) / ew)
                        }
                    } else {
                        None
                    };
                    if lvl.len() != prev_count + 1 {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "LIST '{}' level {lvl_idx} offset len {} != {}",
                            col.name,
                            lvl.len(),
                            prev_count + 1
                        )));
                    }
                    validate_monotonic_offsets(lvl, expected_total, &col.name)?;
                    prev_count = *lvl.last().unwrap() as usize;
                }
                if *elem_dtype_id == TYPE_BOOL && data.iter().any(|&b| b > 1) {
                    return Err(Ldv2Error::InvalidArgument(
                        "BOOL list contains byte > 1".into(),
                    ));
                }
                if *elem_dtype_id == TYPE_UTF8 {
                    let item_offs = offset_levels.last().unwrap();
                    for w in item_offs.windows(2) {
                        if std::str::from_utf8(&data[w[0] as usize..w[1] as usize]).is_err() {
                            return Err(Ldv2Error::InvalidArgument(
                                "UTF8 list contains invalid UTF-8 item".into(),
                            ));
                        }
                    }
                }
                d.logical_type_id = TYPE_LIST;
                d.elem_dtype_id = *elem_dtype_id;
                d.list_depth = *list_depth;
                d.encoding_id = ENC_LIST_VARLEN;
                d.total_elements = *offset_levels.last().unwrap().last().unwrap();
                d.uncompressed_bytes = data.len() as u64;
            }
            ColumnPayload::VarTensor {
                elem_dtype_id,
                shape_dims,
                row_offsets,
                row_shapes,
                data,
            } => {
                if !is_valid_tensor_elem_dtype(*elem_dtype_id) {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "invalid VAR_TENSOR elem_dtype_id {elem_dtype_id}"
                    )));
                }
                if shape_dims.is_empty() || shape_dims.len() > 8 {
                    return Err(Ldv2Error::InvalidArgument(
                        "VAR_TENSOR ndim must be 1..=8".into(),
                    ));
                }
                let ndim = shape_dims.len();
                let total_elems: u64 = if is_sub_byte_dtype(*elem_dtype_id) {
                    let expected_elems = *row_offsets.last().unwrap_or(&0);
                    if !expected_elems.is_multiple_of(2)
                        || (data.len() as u64) != expected_elems / 2
                    {
                        return Err(Ldv2Error::InvalidArgument(
                            "4-bit VAR_TENSOR requires even element counts per row and data.len() == total_elems / 2".into(),
                        ));
                    }
                    expected_elems
                } else {
                    let elem_w = primitive_byte_width(*elem_dtype_id).unwrap();
                    if !data.len().is_multiple_of(elem_w) {
                        return Err(Ldv2Error::InvalidArgument(
                            "VAR_TENSOR data not multiple of elem width".into(),
                        ));
                    }
                    (data.len() / elem_w) as u64
                };
                validate_offsets(row_offsets, num_rows as usize, total_elems, &col.name)?;
                if row_shapes.len() != (num_rows as usize) * ndim {
                    return Err(Ldv2Error::InvalidArgument(
                        "VAR_TENSOR row_shapes length mismatch".into(),
                    ));
                }
                for r in 0..num_rows as usize {
                    let is_valid = col
                        .validity
                        .as_ref()
                        .map(|bm| ((bm[r >> 3] >> (r & 7)) & 1) == 1)
                        .unwrap_or(true);
                    let rshape = &row_shapes[r * ndim..(r + 1) * ndim];
                    let elem_span = (row_offsets[r + 1] - row_offsets[r]) as usize;
                    if is_sub_byte_dtype(*elem_dtype_id) && !elem_span.is_multiple_of(2) {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "4-bit VAR_TENSOR '{}' row {r} elem count {elem_span} must be even",
                            col.name
                        )));
                    }
                    if !is_valid {
                        if rshape.iter().any(|&x| x != 0) || elem_span != 0 {
                            return Err(Ldv2Error::InvalidArgument(format!(
                                "VAR_TENSOR '{}' NULL row {r} must have shape [0..] and 0 elems",
                                col.name
                            )));
                        }
                    } else {
                        for (di, &constraint) in shape_dims.iter().enumerate() {
                            if constraint > 0 && rshape[di] != constraint {
                                return Err(Ldv2Error::InvalidArgument(format!(
                                    "VAR_TENSOR '{}' row {r} dim {di}={} violates static constraint {constraint}",
                                    col.name, rshape[di]
                                )));
                            }
                        }
                        let prod = checked_shape_product_allow_zero(rshape)?;
                        if prod != elem_span {
                            return Err(Ldv2Error::InvalidArgument(format!(
                                "VAR_TENSOR '{}' row {r} shape product {prod} != elem span {elem_span}",
                                col.name
                            )));
                        }
                    }
                }
                if *elem_dtype_id == TYPE_BOOL && data.iter().any(|&b| b > 1) {
                    return Err(Ldv2Error::InvalidArgument(
                        "BOOL VAR_TENSOR contains byte > 1".into(),
                    ));
                }
                d.logical_type_id = TYPE_VAR_TENSOR;
                d.elem_dtype_id = *elem_dtype_id;
                d.shape_ndim = ndim as u8;
                d.shape_off = (shape_table.len() * 4) as u32;
                shape_table.extend_from_slice(shape_dims);
                d.encoding_id = ENC_VAR_TENSOR;
                d.total_elements = total_elems;
                d.uncompressed_bytes = data.len() as u64;
            }
            ColumnPayload::BlobRef { rows } => {
                if rows.len() != num_rows as usize {
                    return Err(Ldv2Error::InvalidArgument(
                        "BlobRef rows length != num_rows".into(),
                    ));
                }
                d.logical_type_id = TYPE_BLOB_REF;
                d.encoding_id = ENC_BLOB_REF;
                d.total_elements = non_null_rows;
                d.uncompressed_bytes = (rows.len() * BLOB_REF_ROW_SIZE) as u64;
            }
            ColumnPayload::VideoSegment { rows } => {
                if rows.len() != num_rows as usize {
                    return Err(Ldv2Error::InvalidArgument(
                        "VideoSegment rows length != num_rows".into(),
                    ));
                }
                d.logical_type_id = TYPE_VIDEO_SEGMENT;
                d.encoding_id = ENC_VIDEO_SEGMENT;
                d.total_elements = non_null_rows;
                d.uncompressed_bytes = (rows.len() * VIDEO_SEGMENT_ROW_SIZE) as u64;
            }
            ColumnPayload::TemporalArray {
                clip_offsets,
                frame_offsets,
                data,
            } => {
                if clip_offsets.len() != (num_rows as usize) + 1 {
                    return Err(Ldv2Error::InvalidArgument(
                        "TemporalArray clip_offsets length mismatch".into(),
                    ));
                }
                validate_monotonic_offsets(clip_offsets, None, &col.name)?;
                let total_frames = *clip_offsets.last().unwrap() as usize;
                validate_offsets(frame_offsets, total_frames, data.len() as u64, &col.name)?;
                d.logical_type_id = TYPE_TEMPORAL_ARRAY;
                d.elem_dtype_id = TYPE_BINARY;
                d.list_depth = 1;
                d.encoding_id = ENC_TEMPORAL_ARRAY;
                d.total_elements = total_frames as u64;
                d.uncompressed_bytes = data.len() as u64;
            }
            ColumnPayload::ArrowPassthrough { frames } => {
                let sum_rows: u64 = frames.iter().map(|(rc, _)| *rc as u64).sum();
                if sum_rows != num_rows as u64 {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "ArrowPassthrough frame row sum {sum_rows} != num_rows {num_rows}"
                    )));
                }
                if frames.iter().any(|(rc, _)| *rc == 0) {
                    return Err(Ldv2Error::InvalidArgument(
                        "ArrowPassthrough frame must have row_count >= 1".into(),
                    ));
                }
                d.logical_type_id = TYPE_ARROW_PASSTHROUGH;
                d.encoding_id = ENC_ARROW_PASSTHROUGH;
                d.total_elements = non_null_rows;
                d.uncompressed_bytes = frames.iter().map(|(_, b)| b.len() as u64).sum();
            }
        }
    }

    // Start assembling output buffer: pre-size to avoid ~20 realloc+memcpy doublings up to 64 MB.
    let est_payload_bytes: usize = columns_in
        .iter()
        .map(|c| match &c.payload {
            ColumnPayload::Scalar { data, .. } | ColumnPayload::FixedTensor { data, .. } => {
                data.len()
            }
            ColumnPayload::VarLen { offsets, data, .. } => offsets.len() * 8 + data.len(),
            ColumnPayload::ListVarLen {
                offset_levels,
                data,
                ..
            } => offset_levels.iter().map(|v| v.len() * 8).sum::<usize>() + data.len(),
            ColumnPayload::VarTensor {
                row_offsets,
                row_shapes,
                data,
                ..
            } => row_offsets.len() * 8 + row_shapes.len() * 4 + data.len(),
            ColumnPayload::TemporalArray {
                clip_offsets,
                frame_offsets,
                data,
            } => (clip_offsets.len() + frame_offsets.len()) * 8 + data.len(),
            ColumnPayload::BlobRef { rows } => rows.len() * BLOB_REF_ROW_SIZE,
            ColumnPayload::VideoSegment { rows } => rows.len() * VIDEO_SEGMENT_ROW_SIZE,
            ColumnPayload::ArrowPassthrough { frames } => frames.iter().map(|(_, b)| b.len()).sum(),
        })
        .fold(FILE_HEADER_SIZE + 4096, |a, b| a.saturating_add(b));
    let mut out = Vec::with_capacity(est_payload_bytes);
    out.resize(FILE_HEADER_SIZE, 0);
    let mut any_stripe_crcs = false;

    // -------------------------------------------------------------------------
    // 1. Write ColumnGroups
    // -------------------------------------------------------------------------
    for (gid, member_indices) in group_members.iter().enumerate() {
        let gid_u32 = gid as u32;
        let (group_codec_id, group_codec_param) = opts
            .group_codecs
            .iter()
            .find(|(g, _, _)| *g == gid_u32)
            .map(|&(_, c, p)| (c, p))
            .unwrap_or((CODEC_NONE, 0));

        if !matches!(group_codec_id, CODEC_NONE | CODEC_LZ4 | CODEC_ZSTD) {
            return Err(Ldv2Error::InvalidArgument(format!(
                "unsupported ColumnGroup codec_id {group_codec_id}"
            )));
        }

        // Compute member field offsets & row_stride (aligned to max_member_align <= 8).
        let mut row_off = 0usize;
        let mut max_align = 1usize;
        let mut member_layouts: Vec<(usize, usize, usize)> =
            Vec::with_capacity(member_indices.len());
        for &col_idx in member_indices {
            let (width, m_align) =
                packed_member_width_and_align(&columns_in[col_idx].payload)?.unwrap();
            max_align = max_align.max(m_align);
            row_off = align_up_usize(row_off, m_align).ok_or_else(|| {
                Ldv2Error::InvalidArgument("packed group field offset overflow".into())
            })?;
            let field_off_u32 = u32::try_from(row_off).map_err(|_| {
                Ldv2Error::InvalidArgument("packed group field offset exceeds u32".into())
            })?;
            member_layouts.push((col_idx, row_off, width));
            col_descs[col_idx].group_id = gid_u32;
            col_descs[col_idx].group_field_off = field_off_u32;
            col_descs[col_idx].data_len = width as u64;
            col_descs[col_idx].codec_id = group_codec_id;
            col_descs[col_idx].codec_param = group_codec_param;
            row_off = row_off.checked_add(width).ok_or_else(|| {
                Ldv2Error::InvalidArgument("packed group row_off overflow".into())
            })?;
        }
        let row_stride = align_up_usize(row_off, max_align)
            .ok_or_else(|| Ldv2Error::InvalidArgument("packed group row_stride overflow".into()))?;
        let row_stride_u32 = u32::try_from(row_stride).map_err(|_| {
            Ldv2Error::InvalidArgument("packed group row_stride exceeds u32".into())
        })?;
        let member_count_u32 = u32::try_from(member_indices.len()).map_err(|_| {
            Ldv2Error::InvalidArgument("packed group member_count exceeds u32".into())
        })?;

        // Populate member ZoneMaps (when num_rows > 0, not a sparse partial patch, and (!encrypted || allow_plaintext_zone_maps)).
        for &(col_idx, _, _) in &member_layouts {
            if num_rows > 0
                && sparse_row_map_bytes.is_none()
                && (!encrypted || opts.allow_plaintext_zone_maps)
            {
                if let ColumnPayload::Scalar {
                    logical_type_id,
                    data,
                } = &columns_in[col_idx].payload
                {
                    let zm =
                        compute_scalar_zone_map(*logical_type_id, num_rows, data, None, false)?;
                    apply_zone_map(&mut col_descs[col_idx], &zm);
                }
            }
        }

        let group_wants_4k =
            opts.align_4k || member_indices.iter().any(|&i| columns_in[i].align_4k);
        let group_align = if group_wants_4k { 4096usize } else { align };
        let mut gdesc = ColumnGroupDescriptor {
            group_id: gid_u32,
            flags: (if encrypted { GROUP_FLAG_ENCRYPTED } else { 0 })
                | (if member_indices.iter().any(|&i| columns_in[i].align_4k) {
                    GROUP_FLAG_ALIGN_4K
                } else {
                    0
                }),
            codec_id: group_codec_id,
            codec_param: group_codec_param,
            row_stride: row_stride_u32,
            member_count: member_count_u32,
            ..Default::default()
        };

        if num_rows == 0 {
            group_descs.push(gdesc);
            continue;
        }

        // Pack row-interleaved bytes for this group.
        let total_uncomp = (num_rows as usize).checked_mul(row_stride).ok_or_else(|| {
            Ldv2Error::InvalidArgument("packed group uncompressed size overflow".into())
        })?;
        gdesc.uncompressed_bytes = total_uncomp as u64;
        let mut packed = vec![0u8; total_uncomp];
        for r in 0..num_rows as usize {
            let dst_base = r * row_stride;
            for &(col_idx, field_off, width) in &member_layouts {
                let src = match &columns_in[col_idx].payload {
                    ColumnPayload::Scalar { data, .. }
                    | ColumnPayload::FixedTensor { data, .. } => &data[r * width..(r + 1) * width],
                    _ => unreachable!(),
                };
                packed[dst_base + field_off..dst_base + field_off + width].copy_from_slice(src);
            }
        }

        pad_to(&mut out, group_align);
        let region_off = out.len() as u64;
        let data_off = region_off;

        if encrypted || group_codec_id != CODEC_NONE {
            let max_bytes = effective_frame_bytes(opts, encrypted, group_codec_id);
            let rows_per_frame =
                compute_fixed_rows_per_frame(opts.max_frame_rows, max_bytes, row_stride);
            let mut frame_specs: Vec<(u32, u32, u32)> = Vec::new();
            let mut first_row = 0u32;
            let mut frame_id = 0u32;
            while first_row < num_rows {
                let rc = (num_rows - first_row).min(rows_per_frame);
                frame_specs.push((frame_id, first_row, rc));
                first_row += rc;
                frame_id += 1;
            }
            if frame_specs.len() > MAX_FRAME_COUNT as usize {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "group frame_count {} exceeds MAX_FRAME_COUNT ({MAX_FRAME_COUNT})",
                    frame_specs.len()
                )));
            }
            let encode_one = |&(fid, frow, rc): &(u32, u32, u32)| -> Ldv2Result<EncodedFrame> {
                let slice =
                    &packed[(frow as usize) * row_stride..((frow + rc) as usize) * row_stride];
                if slice.len() > DEFAULT_MAX_FRAME_UNCOMPRESSED_BYTES as usize {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "group {} frame {} uncompressed size {} exceeds 64 MiB wire cap",
                        gid_u32,
                        fid,
                        slice.len()
                    )));
                }
                let (fc, fp, mut stored) =
                    compress_frame(group_codec_id, group_codec_param, None, slice)?;
                let slice_u32 = u32::try_from(slice.len())
                    .map_err(|_| Ldv2Error::InvalidArgument("group frame exceeds u32".into()))?;
                if let Some(keys) = &chunk_keys {
                    stored = keys.encrypt_stream(
                        STREAM_KIND_GROUP_DATA,
                        gid_u32,
                        fid,
                        frow,
                        rc,
                        fc,
                        fp,
                        slice_u32,
                        &stored,
                    )?;
                }
                let _ = u32::try_from(stored.len()).map_err(|_| {
                    Ldv2Error::InvalidArgument("compressed group frame exceeds u32".into())
                })?;
                let crc = crc32c::crc32c(&stored);
                Ok(EncodedFrame {
                    first_row: frow,
                    row_count: rc,
                    codec_id: fc,
                    codec_param: fp,
                    uncomp_len: slice_u32,
                    crc32c_stored: crc,
                    stored,
                })
            };
            let encoded_frames: Vec<EncodedFrame> =
                if frame_specs.len() >= 2 && total_uncomp >= 64 * 1024 {
                    install_or_run_in_ldv2_pool(|| {
                        frame_specs
                            .par_iter()
                            .map(encode_one)
                            .collect::<Ldv2Result<Vec<_>>>()
                    })?
                } else {
                    frame_specs
                        .iter()
                        .map(encode_one)
                        .collect::<Ldv2Result<Vec<_>>>()?
                };
            let mut frames = Vec::with_capacity(encoded_frames.len());
            for ef in encoded_frames {
                let comp_off = (out.len() as u64) - data_off;
                let stored_u32 = ef.stored.len() as u32;
                out.extend_from_slice(&ef.stored);
                frames.push(FrameDescriptor {
                    first_row: ef.first_row,
                    row_count: ef.row_count,
                    comp_off,
                    comp_len: stored_u32,
                    uncomp_len: ef.uncomp_len,
                    crc32c_stored: ef.crc32c_stored,
                    frame_flags: FrameDescriptor::pack_frame_flags(
                        ef.codec_id,
                        ef.codec_param,
                        encrypted,
                    ),
                });
            }
            let data_len = (out.len() as u64) - data_off;
            pad_to(&mut out, 64);
            let frame_table_off = out.len() as u64;
            let mut ft_bytes = Vec::with_capacity(frames.len() * 32);
            for f in &frames {
                ft_bytes.extend_from_slice(&f.to_le_bytes());
            }
            let ft_stored = if let Some(keys) = &chunk_keys {
                keys.encrypt_stream(
                    STREAM_KIND_GROUP_FRAME_TABLE,
                    gid_u32,
                    0,
                    0,
                    num_rows,
                    0,
                    0,
                    ft_bytes.len() as u32,
                    &ft_bytes,
                )?
            } else {
                ft_bytes
            };
            let ft_crc = crc32c::crc32c(&ft_stored);
            out.extend_from_slice(&ft_stored);

            gdesc.region_off = region_off;
            gdesc.region_len = (out.len() as u64) - region_off;
            gdesc.data_off = data_off;
            gdesc.data_len = data_len;
            gdesc.frame_table_off = frame_table_off;
            gdesc.frame_count = frames.len() as u32;
            gdesc.frame_table_crc32c = ft_crc;
        } else {
            // Unframed unencrypted ColumnGroup
            out.extend_from_slice(&packed);
            let data_len = packed.len() as u64;
            gdesc.region_off = region_off;
            gdesc.data_off = data_off;
            gdesc.data_len = data_len;
            if opts.enable_stripe_crcs && data_len > 0 {
                let shift = choose_stripe_shift(packed.len(), opts.stripe_shift)?;
                gdesc.flags |= GROUP_FLAG_HAS_STRIPE_CRCS;
                gdesc.stripe_shift = shift;
                any_stripe_crcs = true;
                if shift == STRIPE_SHIFT_INLINE {
                    gdesc.frame_table_off = 0;
                    gdesc.frame_count = 0;
                    gdesc.frame_table_crc32c = crc32c::crc32c(&packed);
                } else {
                    let stripes = compute_stripe_crcs_with_shift(&packed, shift)?;
                    pad_to(&mut out, 64);
                    let ft_off = out.len() as u64;
                    let mut stripe_bytes = Vec::with_capacity(stripes.len() * 4);
                    for s in &stripes {
                        stripe_bytes.extend_from_slice(&s.to_le_bytes());
                    }
                    let ft_crc = crc32c::crc32c(&stripe_bytes);
                    out.extend_from_slice(&stripe_bytes);
                    gdesc.frame_table_off = ft_off;
                    gdesc.frame_count = stripes.len() as u32;
                    gdesc.frame_table_crc32c = ft_crc;
                }
            }
            gdesc.region_len = (out.len() as u64) - region_off;
        }

        group_descs.push(gdesc);
    }

    // -------------------------------------------------------------------------
    // 2. Write Standalone Columns
    // -------------------------------------------------------------------------
    for (idx, col) in columns_in.iter().enumerate() {
        if col_group_assignment[idx].is_some() {
            continue;
        }

        // Validate codec legality against Contract 1 §3.2 even for 0-row chunks.
        validate_column_codec(&col_descs[idx], col.codec_id, col.codec_param)?;

        if num_rows == 0 {
            continue;
        }

        let d = &mut col_descs[idx];
        let col_id = col.column_id;
        let codec_id = col.codec_id;
        let codec_param = col.codec_param;
        let col_align = if opts.align_4k || col.align_4k {
            4096usize
        } else {
            align
        };

        pad_to(&mut out, col_align);
        let region_off = out.len() as u64;
        d.region_off = region_off;

        // Sub-component 1: validity bitmap (if nullable)
        if let Some(bm) = &col.validity {
            let val_off = out.len() as u64;
            let stored_bm = if let Some(keys) = &chunk_keys {
                keys.encrypt_stream(
                    STREAM_KIND_COLUMN_VALIDITY,
                    col_id,
                    0,
                    0,
                    num_rows,
                    0,
                    0,
                    bm.len() as u32,
                    bm,
                )?
            } else {
                bm.clone()
            };
            let val_crc = crc32c::crc32c(&stored_bm);
            out.extend_from_slice(&stored_bm);
            d.validity_off = val_off;
            d.validity_len = stored_bm.len() as u64;
            d.validity_crc32c = val_crc;
        }

        // Compute scalar ZoneMap for standalone scalar columns (omit on sparse partial patches
        // since K-row min/max cannot soundly bound all N logical rows in the base chunk).
        if sparse_row_map_bytes.is_none() && (!encrypted || opts.allow_plaintext_zone_maps) {
            if let ColumnPayload::Scalar {
                logical_type_id,
                data,
            } = &col.payload
            {
                let zm = compute_scalar_zone_map(
                    *logical_type_id,
                    num_rows,
                    data,
                    col.validity.as_deref(),
                    false,
                )?;
                apply_zone_map(d, &zm);
            }
        }

        // Determine if this standalone column is framed.
        let elems_per_row_for_bp = match &col.payload {
            ColumnPayload::Scalar { .. } => 1usize,
            ColumnPayload::FixedTensor { shape, .. } => checked_shape_product(shape)?,
            _ => 0,
        };
        let is_framed = encrypted
            || matches!(codec_id, CODEC_LZ4 | CODEC_ZSTD | CODEC_ADAPTIVE)
            || d.encoding_id == ENC_ARROW_PASSTHROUGH
            || (codec_id == CODEC_BITPACK && {
                let bp = BitpackParam::from_wire(codec_param)?;
                elems_per_row_for_bp < 8 || (bp.bit_width == 0 && !bp.for_mode)
            });

        if !is_framed {
            // Unframed, unencrypted path (`NONE` or column-wide `BITPACK` with elems_per_row >= 8).
            // Sub-component 2: global offsets (if varlen / list / var_tensor / temporal)
            match &col.payload {
                ColumnPayload::VarLen { offsets, .. } => {
                    if d.validity_len > 0 {
                        pad_to(&mut out, 64);
                    }
                    let offs_off = out.len() as u64;
                    let mut ob = Vec::with_capacity(offsets.len() * 8);
                    for &o in offsets {
                        ob.extend_from_slice(&o.to_le_bytes());
                    }
                    d.offsets_crc32c = crc32c::crc32c(&ob);
                    out.extend_from_slice(&ob);
                    d.offsets_off = offs_off;
                    d.offsets_len = ob.len() as u64;
                }
                ColumnPayload::ListVarLen { offset_levels, .. } => {
                    if d.validity_len > 0 {
                        pad_to(&mut out, 64);
                    }
                    let offs_off = out.len() as u64;
                    let mut ob = Vec::new();
                    for (li, lvl) in offset_levels.iter().enumerate() {
                        if li > 0 {
                            pad_to(&mut ob, 64);
                        }
                        for &o in lvl {
                            ob.extend_from_slice(&o.to_le_bytes());
                        }
                    }
                    d.offsets_crc32c = crc32c::crc32c(&ob);
                    out.extend_from_slice(&ob);
                    d.offsets_off = offs_off;
                    d.offsets_len = ob.len() as u64;
                }
                ColumnPayload::TemporalArray {
                    clip_offsets,
                    frame_offsets,
                    ..
                } => {
                    if d.validity_len > 0 {
                        pad_to(&mut out, 64);
                    }
                    let offs_off = out.len() as u64;
                    let mut ob = Vec::new();
                    for &o in clip_offsets {
                        ob.extend_from_slice(&o.to_le_bytes());
                    }
                    pad_to(&mut ob, 64);
                    for &o in frame_offsets {
                        ob.extend_from_slice(&o.to_le_bytes());
                    }
                    d.offsets_crc32c = crc32c::crc32c(&ob);
                    out.extend_from_slice(&ob);
                    d.offsets_off = offs_off;
                    d.offsets_len = ob.len() as u64;
                }
                ColumnPayload::VarTensor {
                    row_offsets,
                    row_shapes,
                    ..
                } => {
                    if d.validity_len > 0 {
                        pad_to(&mut out, 64);
                    }
                    let offs_off = out.len() as u64;
                    let mut ob = Vec::new();
                    for &o in row_offsets {
                        ob.extend_from_slice(&o.to_le_bytes());
                    }
                    pad_to(&mut ob, 64);
                    for &s in row_shapes {
                        ob.extend_from_slice(&s.to_le_bytes());
                    }
                    d.offsets_crc32c = crc32c::crc32c(&ob);
                    out.extend_from_slice(&ob);
                    d.offsets_off = offs_off;
                    d.offsets_len = ob.len() as u64;
                }
                _ => {}
            }

            // Sub-component 3: data payload (ALWAYS align even if data_len == 0 for num_rows > 0!)
            if d.validity_len > 0 || d.offsets_len > 0 {
                pad_to(&mut out, col_align);
            }
            let data_off = out.len() as u64;
            let raw_payload: Cow<'_, [u8]> = match &col.payload {
                ColumnPayload::Scalar {
                    logical_type_id,
                    data,
                } => {
                    if *logical_type_id == TYPE_BOOL {
                        Cow::Owned(pack_bool_bitmap(data))
                    } else {
                        Cow::Borrowed(data.as_slice())
                    }
                }
                ColumnPayload::FixedTensor {
                    elem_dtype_id,
                    shape,
                    data,
                } => {
                    if codec_id == CODEC_BITPACK {
                        let bp = BitpackParam::from_wire(codec_param)?;
                        bp.validate_for_dtype(*elem_dtype_id, false)?;
                        let elems_per_row = checked_shape_product(shape)?;
                        let elem_w = primitive_byte_width(*elem_dtype_id).unwrap();
                        let row_native = elems_per_row * elem_w;
                        let packed_row = checked_bitpack_encoded_len_param(elems_per_row, bp)
                            .ok_or_else(|| {
                                Ldv2Error::InvalidArgument("BITPACK row size overflow".into())
                            })?;
                        let n_rows = num_rows as usize;
                        let total_packed = n_rows.checked_mul(packed_row).ok_or_else(|| {
                            Ldv2Error::InvalidArgument("BITPACK encoded size overflow".into())
                        })?;
                        let mut encoded = vec![0u8; total_packed];
                        if total_packed >= 256 * 1024 && n_rows >= 4 {
                            install_or_run_in_ldv2_pool(|| {
                                encoded
                                    .par_chunks_exact_mut(packed_row)
                                    .enumerate()
                                    .try_for_each(|(r, dst_row)| {
                                        let row_slice = &data[r * row_native..(r + 1) * row_native];
                                        bitpack_encode_into(*elem_dtype_id, bp, row_slice, dst_row)
                                    })
                            })?;
                        } else {
                            for r in 0..n_rows {
                                let row_slice = &data[r * row_native..(r + 1) * row_native];
                                bitpack_encode_into(
                                    *elem_dtype_id,
                                    bp,
                                    row_slice,
                                    &mut encoded[r * packed_row..(r + 1) * packed_row],
                                )?;
                            }
                        }
                        Cow::Owned(encoded)
                    } else {
                        Cow::Borrowed(data.as_slice())
                    }
                }
                ColumnPayload::VarLen { data, .. }
                | ColumnPayload::ListVarLen { data, .. }
                | ColumnPayload::VarTensor { data, .. }
                | ColumnPayload::TemporalArray { data, .. } => Cow::Borrowed(data.as_slice()),
                ColumnPayload::BlobRef { rows } => {
                    let mut b = Vec::with_capacity(rows.len() * BLOB_REF_ROW_SIZE);
                    for r in rows {
                        b.extend_from_slice(&r.to_le_bytes());
                    }
                    Cow::Owned(b)
                }
                ColumnPayload::VideoSegment { rows } => {
                    let mut b = Vec::with_capacity(rows.len() * VIDEO_SEGMENT_ROW_SIZE);
                    for r in rows {
                        b.extend_from_slice(&r.to_le_bytes());
                    }
                    Cow::Owned(b)
                }
                ColumnPayload::ArrowPassthrough { .. } => unreachable!(),
            };
            out.extend_from_slice(&raw_payload);
            d.data_off = data_off;
            d.data_len = raw_payload.len() as u64;

            // Sub-component 4: optional stripe CRCs (`stripe_shift == 0` inline, or `16..=22` stripe table)
            if opts.enable_stripe_crcs && d.data_len > 0 {
                let shift = choose_stripe_shift(raw_payload.len(), opts.stripe_shift)?;
                d.flags |= COL_FLAG_HAS_STRIPE_CRCS;
                d.stripe_shift = shift;
                any_stripe_crcs = true;
                if shift == STRIPE_SHIFT_INLINE {
                    d.frame_table_off = 0;
                    d.frame_count = 0;
                    d.frame_table_crc32c = crc32c::crc32c(&raw_payload);
                } else {
                    let stripes = compute_stripe_crcs_with_shift(&raw_payload, shift)?;
                    pad_to(&mut out, 64);
                    let ft_off = out.len() as u64;
                    let mut sb = Vec::with_capacity(stripes.len() * 4);
                    for s in &stripes {
                        sb.extend_from_slice(&s.to_le_bytes());
                    }
                    d.frame_table_crc32c = crc32c::crc32c(&sb);
                    out.extend_from_slice(&sb);
                    d.frame_table_off = ft_off;
                    d.frame_count = stripes.len() as u32;
                }
            }
            d.region_len = (out.len() as u64) - region_off;
        } else {
            // Framed path (compressed, encrypted, framed BITPACK, or ARROW_PASSTHROUGH).
            // Global offsets_off == 0, offsets_len == 0.
            if d.validity_len > 0 {
                pad_to(&mut out, col_align);
            }
            let data_off = out.len() as u64;
            let max_bytes = effective_frame_bytes(opts, encrypted, codec_id);
            let bitpack_dtype = match &col.payload {
                ColumnPayload::Scalar {
                    logical_type_id, ..
                } => Some(*logical_type_id),
                ColumnPayload::FixedTensor { elem_dtype_id, .. } => Some(*elem_dtype_id),
                _ => None,
            };

            let raw_frames =
                build_column_raw_frames(num_rows, &col.payload, opts.max_frame_rows, max_bytes)?;
            if raw_frames.len() > MAX_FRAME_COUNT as usize {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "column frame_count {} exceeds MAX_FRAME_COUNT ({MAX_FRAME_COUNT})",
                    raw_frames.len()
                )));
            }
            let total_raw_bytes: usize = raw_frames
                .iter()
                .map(|(_, _, rf)| rf.len())
                .fold(0usize, |a, b| a.saturating_add(b));
            let encode_col_frame = |(frame_id, (first_row, rc, raw_frame)): (
                usize,
                &RawFrame<'_>,
            )|
             -> Ldv2Result<EncodedFrame> {
                if raw_frame.len() > DEFAULT_MAX_FRAME_UNCOMPRESSED_BYTES as usize {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "column '{}' frame {} uncompressed size {} exceeds 64 MiB wire cap",
                        col.name,
                        frame_id,
                        raw_frame.len()
                    )));
                }
                let effective_codec = if codec_id == CODEC_ADAPTIVE {
                    if bitpack_dtype.is_some_and(is_integer_or_timestamp) {
                        CODEC_BITPACK
                    } else {
                        CODEC_ZSTD
                    }
                } else {
                    codec_id
                };
                let effective_param = if codec_id == CODEC_ADAPTIVE {
                    0
                } else {
                    codec_param
                };
                let (fc, fp, mut stored) =
                    compress_frame(effective_codec, effective_param, bitpack_dtype, raw_frame)?;
                let raw_u32 = u32::try_from(raw_frame.len())
                    .map_err(|_| Ldv2Error::InvalidArgument("column frame exceeds u32".into()))?;
                if let Some(keys) = &chunk_keys {
                    stored = keys.encrypt_stream(
                        STREAM_KIND_COLUMN_DATA,
                        col_id,
                        frame_id as u32,
                        *first_row,
                        *rc,
                        fc,
                        fp,
                        raw_u32,
                        &stored,
                    )?;
                }
                let _ = u32::try_from(stored.len()).map_err(|_| {
                    Ldv2Error::InvalidArgument("compressed column frame exceeds u32".into())
                })?;
                let crc = crc32c::crc32c(&stored);
                Ok(EncodedFrame {
                    first_row: *first_row,
                    row_count: *rc,
                    codec_id: fc,
                    codec_param: fp,
                    uncomp_len: raw_u32,
                    crc32c_stored: crc,
                    stored,
                })
            };

            let encoded_frames: Vec<EncodedFrame> =
                if raw_frames.len() >= 2 && total_raw_bytes >= 64 * 1024 {
                    install_or_run_in_ldv2_pool(|| {
                        raw_frames
                            .par_iter()
                            .enumerate()
                            .map(encode_col_frame)
                            .collect::<Ldv2Result<Vec<_>>>()
                    })?
                } else {
                    raw_frames
                        .iter()
                        .enumerate()
                        .map(encode_col_frame)
                        .collect::<Ldv2Result<Vec<_>>>()?
                };

            let mut frames = Vec::with_capacity(encoded_frames.len());
            for ef in encoded_frames {
                let comp_off = (out.len() as u64) - data_off;
                let stored_u32 = ef.stored.len() as u32;
                out.extend_from_slice(&ef.stored);
                frames.push(FrameDescriptor {
                    first_row: ef.first_row,
                    row_count: ef.row_count,
                    comp_off,
                    comp_len: stored_u32,
                    uncomp_len: ef.uncomp_len,
                    crc32c_stored: ef.crc32c_stored,
                    frame_flags: FrameDescriptor::pack_frame_flags(
                        ef.codec_id,
                        ef.codec_param,
                        encrypted,
                    ),
                });
            }
            let data_len = (out.len() as u64) - data_off;

            pad_to(&mut out, 64);
            let ft_off = out.len() as u64;
            let mut ft_bytes = Vec::with_capacity(frames.len() * 32);
            for f in &frames {
                ft_bytes.extend_from_slice(&f.to_le_bytes());
            }
            let ft_stored = if let Some(keys) = &chunk_keys {
                keys.encrypt_stream(
                    STREAM_KIND_COLUMN_FRAME_TABLE,
                    col_id,
                    0,
                    0,
                    num_rows,
                    0,
                    0,
                    ft_bytes.len() as u32,
                    &ft_bytes,
                )?
            } else {
                ft_bytes
            };
            let ft_crc = crc32c::crc32c(&ft_stored);
            out.extend_from_slice(&ft_stored);

            d.data_off = data_off;
            d.data_len = data_len;
            d.frame_table_off = ft_off;
            d.frame_count = frames.len() as u32;
            d.frame_table_crc32c = ft_crc;
            d.region_len = (out.len() as u64) - region_off;
        }
    }

    // -------------------------------------------------------------------------
    // 3. Finalize FileHeader & Compute Canonical schema_fingerprint
    // -------------------------------------------------------------------------
    let mut header_flags = 0u16;
    if opts.align_4k {
        header_flags |= FLAG_ALIGN_4K;
    }
    if encrypted {
        header_flags |= FLAG_ENCRYPTED_AES_256_GCM;
    }
    if any_stripe_crcs {
        header_flags |= FLAG_HAS_STRIPE_CRCS;
    }
    if sparse_row_map_bytes.is_some() {
        header_flags |= FLAG_SPARSE_PATCH;
    }

    let mut header = FileHeader {
        magic: FILE_HEADER_MAGIC,
        format_major: FORMAT_MAJOR,
        format_minor: FORMAT_MINOR,
        min_reader_ver: FORMAT_VERSION_U16,
        flags: header_flags,
        key_id,
        chunk_uuid,
        num_rows,
        file_kind: opts.file_kind,
        reserved: [0u8; 20],
        header_crc32c: 0,
    };
    let header_bytes = header.to_le_bytes();
    header.header_crc32c = u32::from_le_bytes(header_bytes[60..64].try_into().unwrap());
    out[0..FILE_HEADER_SIZE].copy_from_slice(&header_bytes);

    let fp_inputs: Vec<SchemaFingerprintInput<'_>> = columns_in
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let d = &col_descs[i];
            let shape_dims: &[u32] = if d.shape_ndim > 0 {
                let start = (d.shape_off as usize) / 4;
                &shape_table[start..start + d.shape_ndim as usize]
            } else {
                &[]
            };
            let (gid0, gfo0) = if d.encoding_id == ENC_PACKED_GROUP_MEMBER {
                (d.group_id, d.group_field_off)
            } else {
                (0, 0)
            };
            SchemaFingerprintInput {
                column_id: d.column_id,
                name: &c.name,
                encoding_id: d.encoding_id,
                logical_type_id: d.logical_type_id,
                elem_dtype_id: d.elem_dtype_id,
                nullable: d.is_nullable(),
                list_depth: d.list_depth,
                group_id_or_0: gid0,
                group_field_off_or_0: gfo0,
                shape_dims,
            }
        })
        .collect();
    let schema_fingerprint = compute_schema_fingerprint(&fp_inputs);

    // -------------------------------------------------------------------------
    // 4. Write Canonical Sorted TLV Footer + Optional FooterAuthTag + FileTrailer
    // -------------------------------------------------------------------------
    let mut tlvs: Vec<(u16, u16, Vec<u8>)> = Vec::new();
    tlvs.push((TLV_STRING_TABLE, TLV_FLAG_REQUIRED, string_table));
    if !shape_table.is_empty() {
        let mut sb = Vec::with_capacity(shape_table.len() * 4);
        for &dim in &shape_table {
            sb.extend_from_slice(&dim.to_le_bytes());
        }
        tlvs.push((TLV_SHAPE_TABLE, TLV_FLAG_REQUIRED, sb));
    }
    if !group_descs.is_empty() {
        let mut gb = Vec::with_capacity(group_descs.len() * COLUMN_GROUP_DESC_SIZE);
        for g in &group_descs {
            gb.extend_from_slice(&g.to_le_bytes());
        }
        tlvs.push((TLV_GROUP_DESCRIPTORS, TLV_FLAG_REQUIRED, gb));
    }
    {
        let mut cb = Vec::with_capacity(col_descs.len() * COLUMN_DESC_SIZE);
        for c in &col_descs {
            cb.extend_from_slice(&c.to_le_bytes());
        }
        tlvs.push((TLV_COLUMN_DESCRIPTORS, TLV_FLAG_REQUIRED, cb));
    }
    if let Some(spec) = &opts.pytree_spec {
        tlvs.push((TLV_PYTREE_SPEC, 0, spec.as_bytes().to_vec()));
    }
    if let Some(prov) = &opts.sidecar_provenance {
        tlvs.push((
            TLV_SIDECAR_PROVENANCE,
            TLV_FLAG_REQUIRED,
            prov.to_le_bytes().to_vec(),
        ));
    }
    if !opts.user_metadata.is_empty() {
        let mut mb = Vec::new();
        mb.extend_from_slice(&(opts.user_metadata.len() as u32).to_le_bytes());
        for (k, v) in &opts.user_metadata {
            mb.extend_from_slice(&(k.len() as u32).to_le_bytes());
            mb.extend_from_slice(&(v.len() as u32).to_le_bytes());
            mb.extend_from_slice(k.as_bytes());
            mb.extend_from_slice(v.as_bytes());
        }
        tlvs.push((TLV_USER_METADATA, 0, mb));
    }
    if let Some(bt) = &opts.blob_ref_tables {
        tlvs.push((TLV_BLOB_REF_TABLES, TLV_FLAG_REQUIRED, bt.encode()?));
    }
    if let Some(smap) = sparse_row_map_bytes {
        tlvs.push((TLV_SPARSE_ROW_MAP, TLV_FLAG_REQUIRED, smap));
    }
    for extra in &opts.extra_tlvs {
        tlvs.push(extra.clone());
    }
    tlvs.sort_by_key(|(tag, _, _)| *tag);
    for w in tlvs.windows(2) {
        if w[0].0 == w[1].0 {
            return Err(Ldv2Error::InvalidArgument(format!(
                "duplicate TLV tag {:#06x}",
                w[0].0
            )));
        }
    }

    pad_to(&mut out, align);
    let footer_off = out.len() as u64;

    let fhdr = FooterHeader {
        tlv_count: tlvs.len() as u32,
        footer_version: FOOTER_VERSION,
        reserved: 0,
        schema_fingerprint,
    };
    out.extend_from_slice(&fhdr.to_le_bytes());

    for (tag, flags, payload) in &tlvs {
        let pay_len = u32::try_from(payload.len())
            .map_err(|_| Ldv2Error::InvalidArgument("TLV payload exceeds u32".into()))?;
        let rec_hdr = TlvRecordHeader {
            tag: *tag,
            flags: *flags,
            len: pay_len,
        };
        out.extend_from_slice(&rec_hdr.to_le_bytes());
        out.extend_from_slice(payload);
        let aligned = align_up_usize(payload.len(), 8)
            .ok_or_else(|| Ldv2Error::InvalidArgument("TLV align overflow".into()))?;
        let pad = aligned - payload.len();
        if pad > 0 {
            out.resize(out.len() + pad, 0u8);
        }
    }

    let footer_end = out.len();
    let footer_len_usize = footer_end - (footer_off as usize);
    if (footer_len_usize as u64) > MAX_FOOTER_BYTES {
        return Err(Ldv2Error::InvalidArgument(format!(
            "footer size {footer_len_usize} exceeds MAX_FOOTER_BYTES ({MAX_FOOTER_BYTES})"
        )));
    }
    let footer_len = u32::try_from(footer_len_usize)
        .map_err(|_| Ldv2Error::InvalidArgument("footer exceeds u32".into()))?;
    let footer_crc32c = crc32c::crc32c(&out[footer_off as usize..footer_end]);
    let trailer_flags = if encrypted {
        TRAILER_FLAG_HAS_FOOTER_AUTH_TAG
    } else {
        0
    };

    let trailer = FileTrailer {
        footer_len,
        footer_crc32c,
        trailer_flags,
        magic: FILE_TRAILER_MAGIC,
    };
    let trailer_bytes = trailer.to_le_bytes();

    let footer_auth_or_blake3: [u8; 32] = if let Some(keys) = &chunk_keys {
        let tag = keys.compute_footer_auth_tag(
            &out[0..60],
            &out[footer_off as usize..footer_end],
            footer_len,
            trailer_flags,
        )?;
        out.extend_from_slice(&tag);
        tag
    } else {
        compute_unencrypted_footer_blake3(
            &header_bytes,
            &out[footer_off as usize..footer_end],
            &trailer_bytes,
        )
    };

    out.extend_from_slice(&trailer_bytes);

    Ok(WrittenChunk {
        bytes: out,
        header,
        footer_off,
        footer_len,
        footer_crc32c,
        footer_auth_or_blake3,
        schema_fingerprint,
        groups: group_descs,
        columns: col_descs,
        shape_table,
        sidecar_base_num_rows: opts.sidecar_provenance.as_ref().map(|p| p.base_num_rows),
    })
}

/// Atomically writes a chunk to `path` via unique temp file + `fsync` + `rename` + dir `fsync`.
pub fn write_chunk_to_file(
    path: &Path,
    num_rows: u32,
    columns: Vec<ColumnInput>,
    opts: &ChunkWriteOptions,
) -> Ldv2Result<WrittenChunk> {
    let written = write_chunk_to_vec(num_rows, columns, opts)?;
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    let mut created_dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Some(p) = parent {
        let mut cur = p.to_path_buf();
        while !cur.as_os_str().is_empty() && !cur.exists() {
            created_dirs.push(cur.clone());
            match cur.parent() {
                Some(up) if up != cur => cur = up.to_path_buf(),
                _ => break,
            }
        }
        std::fs::create_dir_all(p)?;
    }
    let nonce = crate::ldv2::format::uuid_to_hex(&generate_uuid_v4()?);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("chunk.ld2");
    let tmp_name = format!(".tmp.{file_name}.{}.{nonce}", std::process::id());
    let tmp_path = match parent {
        Some(p) => p.join(tmp_name),
        None => std::path::PathBuf::from(tmp_name),
    };
    let write_res: Ldv2Result<()> = (|| {
        let mut f = std::fs::File::create(&tmp_path)?;
        f.write_all(&written.bytes)?;
        if opts.sync_file {
            f.sync_all()?;
        }
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Err(e) = crate::ldv2::cache::atomic_rename_replace(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e.into());
    }
    if opts.sync_file {
        let fsync_dir_strict = |dir: &Path| -> Ldv2Result<()> {
            #[cfg(unix)]
            {
                let d = std::fs::File::open(dir).map_err(|e| {
                    Ldv2Error::Io(format!(
                        "open dir '{}' for fsync failed: {e}",
                        dir.display()
                    ))
                })?;
                if let Err(e) = d.sync_all() {
                    let raw = e.raw_os_error();
                    if raw != Some(libc::EINVAL) && raw != Some(libc::EROFS) {
                        return Err(Ldv2Error::Io(format!(
                            "fsync dir '{}' failed: {e}",
                            dir.display()
                        )));
                    }
                }
            }
            #[cfg(not(unix))]
            {
                let _ = dir;
            }
            Ok(())
        };
        if let Some(p) = parent {
            fsync_dir_strict(p)?;
        }
        for cd in &created_dirs {
            if let Some(anc) = cd.parent().filter(|a| !a.as_os_str().is_empty()) {
                fsync_dir_strict(anc)?;
            }
        }
    }
    Ok(written)
}

// =============================================================================
// Helpers
// =============================================================================

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    let aligned = align_up_usize(buf.len(), align).expect("alignment overflow");
    if aligned > buf.len() {
        buf.resize(aligned, 0u8);
    }
}

fn count_null_rows(bm: &[u8], num_rows: u32) -> u32 {
    let mut ones = 0u32;
    let full_bytes = (num_rows as usize) / 8;
    for &b in &bm[..full_bytes] {
        ones += b.count_ones();
    }
    let rem = (num_rows as usize) & 7;
    if rem > 0 {
        let mask = (1u8 << rem) - 1;
        ones += (bm[full_bytes] & mask).count_ones();
    }
    num_rows - ones
}

fn packed_member_width_and_align(payload: &ColumnPayload) -> Ldv2Result<Option<(usize, usize)>> {
    match payload {
        ColumnPayload::Scalar {
            logical_type_id, ..
        } => {
            let w = primitive_byte_width(*logical_type_id).ok_or_else(|| {
                Ldv2Error::InvalidArgument(format!("bad scalar type {logical_type_id}"))
            })?;
            Ok(Some((w, w.min(8))))
        }
        ColumnPayload::FixedTensor {
            elem_dtype_id,
            shape,
            ..
        } => {
            let elems = checked_shape_product(shape)?;
            let total = tensor_row_byte_width(*elem_dtype_id, elems).ok_or_else(|| {
                Ldv2Error::InvalidArgument(format!(
                    "bad elem dtype {elem_dtype_id} or shape overflow"
                ))
            })?;
            let align = primitive_byte_width(*elem_dtype_id).unwrap_or(1).min(8);
            Ok(Some((total, align)))
        }
        _ => Ok(None),
    }
}

fn checked_shape_product(shape: &[u32]) -> Ldv2Result<usize> {
    let mut prod: usize = 1;
    for &d in shape {
        if d == 0 {
            return Err(Ldv2Error::InvalidArgument(
                "FIXED_TENSOR dimension must be > 0".into(),
            ));
        }
        prod = prod
            .checked_mul(d as usize)
            .ok_or_else(|| Ldv2Error::InvalidArgument("shape product overflow".into()))?;
    }
    Ok(prod)
}

fn checked_shape_product_allow_zero(shape: &[u32]) -> Ldv2Result<usize> {
    let mut prod: usize = 1;
    for &d in shape {
        prod = prod
            .checked_mul(d as usize)
            .ok_or_else(|| Ldv2Error::InvalidArgument("shape product overflow".into()))?;
    }
    Ok(prod)
}

fn validate_trailing_bitmap_zero(bm: &[u8], num_rows: u32) -> Ldv2Result<()> {
    let rem = (num_rows as usize) & 7;
    if rem != 0 && !bm.is_empty() {
        let mask = !((1u8 << rem) - 1);
        if (bm[bm.len() - 1] & mask) != 0 {
            return Err(Ldv2Error::InvalidArgument(
                "non-zero trailing bits in validity bitmap".into(),
            ));
        }
    }
    Ok(())
}

fn validate_offsets(
    offsets: &[u64],
    num_items: usize,
    expected_total: u64,
    col_name: &str,
) -> Ldv2Result<()> {
    if offsets.len() != num_items + 1 {
        return Err(Ldv2Error::InvalidArgument(format!(
            "column '{col_name}' offsets len {} != {}",
            offsets.len(),
            num_items + 1
        )));
    }
    validate_monotonic_offsets(offsets, Some(expected_total), col_name)
}

fn validate_monotonic_offsets(
    offsets: &[u64],
    expected_total: Option<u64>,
    col_name: &str,
) -> Ldv2Result<()> {
    if offsets.is_empty() || offsets[0] != 0 {
        return Err(Ldv2Error::InvalidArgument(format!(
            "column '{col_name}' offsets must start at 0"
        )));
    }
    for w in offsets.windows(2) {
        if w[1] < w[0] {
            return Err(Ldv2Error::InvalidArgument(format!(
                "column '{col_name}' offsets are not monotonically non-decreasing"
            )));
        }
    }
    if let Some(exp) = expected_total {
        if *offsets.last().unwrap() != exp {
            return Err(Ldv2Error::InvalidArgument(format!(
                "column '{col_name}' final offset {} != expected {exp}",
                offsets.last().unwrap()
            )));
        }
    }
    Ok(())
}

fn validate_column_codec(d: &ColumnDescriptor, codec_id: u8, codec_param: u8) -> Ldv2Result<()> {
    match d.encoding_id {
        ENC_FIXED_WIDTH => {
            if codec_id == CODEC_BITPACK {
                let dtype = if d.logical_type_id == TYPE_FIXED_TENSOR {
                    d.elem_dtype_id
                } else {
                    d.logical_type_id
                };
                if !is_integer_or_timestamp(dtype) {
                    return Err(Ldv2Error::InvalidArgument(
                        "BITPACK only allowed on integer/timestamp FIXED_WIDTH columns".into(),
                    ));
                }
                let bp = BitpackParam::from_wire(codec_param)?;
                bp.validate_for_dtype(dtype, true)?;
            } else if !matches!(
                codec_id,
                CODEC_NONE | CODEC_LZ4 | CODEC_ZSTD | CODEC_ADAPTIVE
            ) {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "unsupported codec_id {codec_id}"
                )));
            }
        }
        ENC_VARLEN
        | ENC_LIST_VARLEN
        | ENC_VAR_TENSOR
        | ENC_BLOB_REF
        | ENC_VIDEO_SEGMENT
        | ENC_TEMPORAL_ARRAY
        | ENC_ARROW_PASSTHROUGH
            if !matches!(
                codec_id,
                CODEC_NONE | CODEC_LZ4 | CODEC_ZSTD | CODEC_ADAPTIVE
            ) =>
        {
            return Err(Ldv2Error::InvalidArgument(format!(
                "codec_id {codec_id} forbidden for encoding_id {}",
                d.encoding_id
            )));
        }
        _ => {}
    }
    Ok(())
}

fn pack_bool_bitmap(bools: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; bools.len().div_ceil(8)];
    for (i, &b) in bools.iter().enumerate() {
        if b != 0 {
            out[i >> 3] |= 1u8 << (i & 7);
        }
    }
    out
}

fn apply_zone_map(desc: &mut ColumnDescriptor, zm: &ZoneMapStats) {
    desc.flags |= zm.flags;
    desc.zone_min = zm.min;
    desc.zone_max = zm.max;
}

fn effective_frame_bytes(opts: &ChunkWriteOptions, encrypted: bool, codec_id: u8) -> usize {
    let cap = DEFAULT_MAX_FRAME_UNCOMPRESSED_BYTES as usize;
    if encrypted && codec_id == CODEC_NONE {
        opts.max_frame_uncompressed_bytes
            .max(4 * 1024 * 1024)
            .min(cap)
    } else {
        opts.max_frame_uncompressed_bytes.max(1).min(cap)
    }
}

fn compute_fixed_rows_per_frame(max_rows: u32, max_bytes: usize, row_stride: usize) -> u32 {
    let max_rows = max_rows.max(1);
    let by_bytes = max_bytes
        .checked_div(row_stride)
        .map_or(max_rows, |q| q.max(1).min(u32::MAX as usize) as u32);
    // Avoid fragmenting narrow fixed-width scalar columns (e.g. 4-byte f32/i32) into tiny
    // 4 KiB compressed frames under the default 1024-row cap, while honoring explicit
    // `max_frame_rows` overrides verbatim.
    let target_rows = if max_rows == 1024 && row_stride > 0 && row_stride < 64 {
        let min_rows_for_64k = ((64 * 1024) / row_stride).min(u32::MAX as usize) as u32;
        max_rows.max(min_rows_for_64k)
    } else {
        max_rows
    };
    target_rows.min(by_bytes).max(1)
}

struct EncodedFrame {
    first_row: u32,
    row_count: u32,
    codec_id: u8,
    codec_param: u8,
    uncomp_len: u32,
    crc32c_stored: u32,
    stored: Vec<u8>,
}

type RawFrame<'a> = (u32, u32, Cow<'a, [u8]>);

/// Partitions a column's rows into dual-bounded raw uncompressed frame payloads
/// (`(first_row, row_count, frame_bytes)`), borrowing contiguous slices zero-copy where possible.
fn build_column_raw_frames<'a>(
    num_rows: u32,
    payload: &'a ColumnPayload,
    max_rows: u32,
    max_bytes: usize,
) -> Ldv2Result<Vec<RawFrame<'a>>> {
    let max_rows = max_rows.max(1);
    let mut frames: Vec<(u32, u32, Cow<'a, [u8]>)> = Vec::new();

    match payload {
        ColumnPayload::Scalar {
            logical_type_id,
            data,
        } => {
            if *logical_type_id == TYPE_BOOL {
                let max_bool_rows = max_bytes.saturating_mul(8).clamp(1, u32::MAX as usize) as u32;
                let rpf = max_rows.max(1).min(max_bool_rows);
                let mut first = 0u32;
                while first < num_rows {
                    let rc = (num_rows - first).min(rpf);
                    let packed = pack_bool_bitmap(&data[first as usize..(first + rc) as usize]);
                    frames.push((first, rc, Cow::Owned(packed)));
                    first += rc;
                }
            } else {
                let w = primitive_byte_width(*logical_type_id).unwrap();
                let rpf = compute_fixed_rows_per_frame(max_rows, max_bytes, w);
                let mut first = 0u32;
                while first < num_rows {
                    let rc = (num_rows - first).min(rpf);
                    let slice = &data[(first as usize) * w..((first + rc) as usize) * w];
                    frames.push((first, rc, Cow::Borrowed(slice)));
                    first += rc;
                }
            }
        }
        ColumnPayload::FixedTensor {
            elem_dtype_id,
            shape,
            data,
        } => {
            let row_bytes =
                tensor_row_byte_width(*elem_dtype_id, checked_shape_product(shape)?).unwrap();
            let rpf = compute_fixed_rows_per_frame(max_rows, max_bytes, row_bytes);
            let mut first = 0u32;
            while first < num_rows {
                let rc = (num_rows - first).min(rpf);
                let slice =
                    &data[(first as usize) * row_bytes..((first + rc) as usize) * row_bytes];
                frames.push((first, rc, Cow::Borrowed(slice)));
                first += rc;
            }
        }
        ColumnPayload::BlobRef { rows } => {
            let rpf = compute_fixed_rows_per_frame(max_rows, max_bytes, BLOB_REF_ROW_SIZE);
            let mut first = 0u32;
            while first < num_rows {
                let rc = (num_rows - first).min(rpf);
                let mut buf = Vec::with_capacity((rc as usize) * BLOB_REF_ROW_SIZE);
                for r in &rows[first as usize..(first + rc) as usize] {
                    buf.extend_from_slice(&r.to_le_bytes());
                }
                frames.push((first, rc, Cow::Owned(buf)));
                first += rc;
            }
        }
        ColumnPayload::VideoSegment { rows } => {
            let rpf = compute_fixed_rows_per_frame(max_rows, max_bytes, VIDEO_SEGMENT_ROW_SIZE);
            let mut first = 0u32;
            while first < num_rows {
                let rc = (num_rows - first).min(rpf);
                let mut buf = Vec::with_capacity((rc as usize) * VIDEO_SEGMENT_ROW_SIZE);
                for r in &rows[first as usize..(first + rc) as usize] {
                    buf.extend_from_slice(&r.to_le_bytes());
                }
                frames.push((first, rc, Cow::Owned(buf)));
                first += rc;
            }
        }
        ColumnPayload::VarLen { offsets, data, .. } => {
            let mut first = 0usize;
            let n = num_rows as usize;
            while first < n {
                let base_off = offsets[first];
                let mut end = first + 1;
                while end < n && (end - first) < max_rows as usize {
                    let next_payload = (offsets[end + 1] - base_off) as usize;
                    let header_bytes = (end + 1 - first + 1) * 4;
                    if header_bytes + next_payload > max_bytes {
                        break;
                    }
                    end += 1;
                }
                let rc = end - first;
                let frame_data = &data[base_off as usize..offsets[end] as usize];
                let mut buf = Vec::with_capacity((rc + 1) * 4 + frame_data.len());
                for &off in &offsets[first..=end] {
                    let rel = u32::try_from(off - base_off).map_err(|_| {
                        Ldv2Error::InvalidArgument("framed VARLEN row exceeds u32".into())
                    })?;
                    buf.extend_from_slice(&rel.to_le_bytes());
                }
                buf.extend_from_slice(frame_data);
                frames.push((first as u32, rc as u32, Cow::Owned(buf)));
                first = end;
            }
        }
        ColumnPayload::ListVarLen {
            elem_dtype_id,
            offset_levels,
            data,
            ..
        } => {
            let is_var_elem = matches!(*elem_dtype_id, TYPE_UTF8 | TYPE_BINARY);
            let elem_w = if is_var_elem {
                1usize
            } else {
                primitive_byte_width(*elem_dtype_id).unwrap()
            };
            let n = num_rows as usize;
            let mut first = 0usize;
            while first < n {
                let mut end = first + 1;
                while end < n && (end - first) < max_rows as usize {
                    let est = estimate_list_frame_bytes(offset_levels, first, end + 1, elem_w);
                    if est > max_bytes {
                        break;
                    }
                    end += 1;
                }
                let rc = end - first;
                let buf = encode_list_frame(offset_levels, data, first, end, elem_w)?;
                frames.push((first as u32, rc as u32, Cow::Owned(buf)));
                first = end;
            }
        }
        ColumnPayload::TemporalArray {
            clip_offsets,
            frame_offsets,
            data,
        } => {
            let levels = [clip_offsets.as_slice(), frame_offsets.as_slice()];
            let n = num_rows as usize;
            let mut first = 0usize;
            while first < n {
                let mut end = first + 1;
                while end < n && (end - first) < max_rows as usize {
                    let est = estimate_list_frame_bytes(&levels, first, end + 1, 1);
                    if est > max_bytes {
                        break;
                    }
                    end += 1;
                }
                let rc = end - first;
                let buf = encode_list_frame(&levels, data, first, end, 1)?;
                frames.push((first as u32, rc as u32, Cow::Owned(buf)));
                first = end;
            }
        }
        ColumnPayload::VarTensor {
            elem_dtype_id,
            shape_dims,
            row_offsets,
            row_shapes,
            data,
        } => {
            let ndim = shape_dims.len();
            let sub_byte = is_sub_byte_dtype(*elem_dtype_id);
            let elem_w = primitive_byte_width(*elem_dtype_id).unwrap_or(0);
            let elems_to_bytes = |elems: usize| -> usize {
                if sub_byte {
                    elems / 2
                } else {
                    elems * elem_w
                }
            };
            let n = num_rows as usize;
            let mut first = 0usize;
            while first < n {
                let base_elem = row_offsets[first];
                let mut end = first + 1;
                while end < n && (end - first) < max_rows as usize {
                    let rc_next = end + 1 - first;
                    let hdr = align_up_usize(((rc_next + 1) + rc_next * ndim) * 4, 8).unwrap();
                    let pay = elems_to_bytes((row_offsets[end + 1] - base_elem) as usize);
                    if hdr + pay > max_bytes {
                        break;
                    }
                    end += 1;
                }
                let rc = end - first;
                let end_elem = row_offsets[end];
                let mut buf = Vec::new();
                for &off in &row_offsets[first..=end] {
                    let rel = u32::try_from(off - base_elem).map_err(|_| {
                        Ldv2Error::InvalidArgument("VAR_TENSOR frame offset exceeds u32".into())
                    })?;
                    buf.extend_from_slice(&rel.to_le_bytes());
                }
                for &s in &row_shapes[first * ndim..end * ndim] {
                    buf.extend_from_slice(&s.to_le_bytes());
                }
                pad_to(&mut buf, 8);
                buf.extend_from_slice(
                    &data[elems_to_bytes(base_elem as usize)..elems_to_bytes(end_elem as usize)],
                );
                frames.push((first as u32, rc as u32, Cow::Owned(buf)));
                first = end;
            }
        }
        ColumnPayload::ArrowPassthrough { frames: ipc_frames } => {
            let mut first = 0u32;
            for (rc, bytes) in ipc_frames {
                frames.push((first, *rc, Cow::Borrowed(bytes.as_slice())));
                first += *rc;
            }
        }
    }

    Ok(frames)
}

fn estimate_list_frame_bytes(
    levels: &[impl AsRef<[u64]>],
    start: usize,
    end: usize,
    elem_w: usize,
) -> usize {
    let mut lo = start;
    let mut hi = end;
    let mut hdr_u32s = 0usize;
    for lvl in levels {
        let lvl = lvl.as_ref();
        hdr_u32s += (hi - lo) + 1;
        lo = lvl[lo] as usize;
        hi = lvl[hi] as usize;
    }
    align_up_usize(hdr_u32s * 4, 8).unwrap() + (hi - lo) * elem_w
}

fn encode_list_frame(
    levels: &[impl AsRef<[u64]>],
    data: &[u8],
    start: usize,
    end: usize,
    elem_w: usize,
) -> Ldv2Result<Vec<u8>> {
    let mut lo = start;
    let mut hi = end;
    let mut buf = Vec::new();
    for lvl in levels {
        let lvl = lvl.as_ref();
        let base = lvl[lo];
        for &v in &lvl[lo..=hi] {
            let rel = u32::try_from(v - base)
                .map_err(|_| Ldv2Error::InvalidArgument("framed list offset exceeds u32".into()))?;
            buf.extend_from_slice(&rel.to_le_bytes());
        }
        lo = lvl[lo] as usize;
        hi = lvl[hi] as usize;
    }
    pad_to(&mut buf, 8);
    buf.extend_from_slice(&data[lo * elem_w..hi * elem_w]);
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_fixed_rows_per_frame_clamps_zero_and_respects_custom_max() {
        assert_eq!(compute_fixed_rows_per_frame(0, 1024, 8), 1);
        assert_eq!(compute_fixed_rows_per_frame(16, 1024, 8), 16);
        assert_eq!(compute_fixed_rows_per_frame(1024, 65536, 8), 8192);
        assert_eq!(compute_fixed_rows_per_frame(1024, 64, 1_000_000_000), 1);
    }
}
