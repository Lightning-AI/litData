//! Contract 1 Zero-Copy Reference Reader (`mmap` & slice) with Full Anti-DoS Validation,
//! CRC32C Verification, Domain-Separated `AES-256-GCM` Decryption, and Targeted Row/Column Reads.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use memmap2::Mmap;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use subtle::ConstantTimeEq;

use crate::ldv2::codecs::{
    bitpack_decode_into, checked_bitpack_encoded_len_param, decompress_frame,
    decompress_frame_into, verify_stripe_crcs_with_shift, BitpackParam,
};
use crate::ldv2::crypto::{
    ChunkKeys, KeyRing, GCM_TAG_SIZE, STREAM_KIND_COLUMN_DATA, STREAM_KIND_COLUMN_FRAME_TABLE,
    STREAM_KIND_COLUMN_VALIDITY, STREAM_KIND_GROUP_DATA, STREAM_KIND_GROUP_FRAME_TABLE,
};
use crate::ldv2::format::{
    align_up_u64, align_up_usize, bitmap_bytes, compute_schema_fingerprint,
    is_integer_or_timestamp, is_known_column_codec, is_known_encoding, is_known_group_codec,
    is_known_logical_type, is_primitive_scalar, is_sub_byte_dtype, is_valid_list_elem_dtype,
    is_valid_stripe_shift, is_valid_tensor_elem_dtype, primitive_byte_width, stripe_size_for_shift,
    tensor_row_byte_width, validate_column_type_encoding_combo, BlobRefRow, BlobRefTables,
    ColumnDescriptor, ColumnGroupDescriptor, FileHeader, FileTrailer, FooterHeader,
    FrameDescriptor, Ldv2Error, Ldv2Result, SchemaFingerprintInput, SidecarProvenance,
    TlvRecordHeader, VideoSegmentRow, BLOB_REF_ROW_SIZE, CODEC_ADAPTIVE, CODEC_BITPACK, CODEC_NONE,
    COLUMN_DESC_SIZE, COLUMN_GROUP_DESC_SIZE, COL_FLAG_ALIGN_4K, COL_FLAG_ENCRYPTED,
    COL_FLAG_HAS_STRIPE_CRCS, COL_FLAG_HAS_ZONE_MAP, COL_FLAG_NULLABLE, COL_FLAG_ZONE_ALL_NULL,
    COL_FLAG_ZONE_HAS_NAN, COL_FLAG_ZONE_HAS_NULLS, DEFAULT_MAX_FRAME_UNCOMPRESSED_BYTES,
    ENC_ARROW_PASSTHROUGH, ENC_BLOB_REF, ENC_FIXED_WIDTH, ENC_LIST_VARLEN, ENC_PACKED_GROUP_MEMBER,
    ENC_TEMPORAL_ARRAY, ENC_VARLEN, ENC_VAR_TENSOR, ENC_VIDEO_SEGMENT, FILE_HEADER_INCOMPAT_MASK,
    FILE_HEADER_KNOWN_FLAGS, FILE_HEADER_MAGIC, FILE_HEADER_SIZE, FILE_KIND_BASE_CHUNK,
    FILE_KIND_SIDECAR_CHUNK, FILE_TRAILER_MAGIC, FILE_TRAILER_SIZE, FLAG_ENCRYPTED_AES_256_GCM,
    FLAG_HAS_STRIPE_CRCS, FLAG_SPARSE_PATCH, FOOTER_AUTH_TAG_SIZE, FOOTER_HEADER_SIZE,
    FORMAT_MAJOR, FORMAT_MINOR, FORMAT_VERSION_U16, FRAME_DESC_SIZE, GROUP_FLAG_ALIGN_4K,
    GROUP_FLAG_ENCRYPTED, GROUP_FLAG_HAS_STRIPE_CRCS, MAX_FRAME_COUNT, MAX_USER_METADATA_COUNT,
    STRIPE_SHIFT_INLINE, TLV_BLOB_REF_TABLES, TLV_COLUMN_DESCRIPTORS, TLV_FLAG_REQUIRED,
    TLV_GROUP_DESCRIPTORS, TLV_PYTREE_SPEC, TLV_SHAPE_TABLE, TLV_SIDECAR_PROVENANCE,
    TLV_SPARSE_ROW_MAP, TLV_STRING_TABLE, TLV_USER_METADATA, TYPE_BINARY, TYPE_BOOL,
    TYPE_FIXED_TENSOR, TYPE_LIST, TYPE_UTF8, TYPE_VAR_TENSOR, VIDEO_SEGMENT_ROW_SIZE,
};
use crate::ldv2::install_or_run_in_ldv2_pool;
use crate::ldv2::manifest::{
    ChunkDirHeader, DirSpanEntry, SidecarChunkDirHeader, DIR_SPAN_ALIGN_4K, DIR_SPAN_ENCRYPTED,
    DIR_SPAN_HAS_FRAME_TABLE, DIR_SPAN_HAS_STRIPE_CRCS, DIR_SPAN_NULLABLE, SPAN_KIND_COLUMN,
    SPAN_KIND_GROUP,
};
use crate::ldv2::writer::compute_unencrypted_footer_blake3;

/// Hard anti-DoS cap on total decoded output bytes pre-allocated for a single framed column/group.
const MAX_FRAMED_DECODE_BYTES: usize = 2 * 1024 * 1024 * 1024; // 2 GiB

/// Chunk-level metadata extracted from `LDPG` (`ChunkDirHeader` / `SidecarChunkDirHeader`)
/// used by `ChunkReaderV2::open_from_dir_spans` for zero-Footer 1-RTT/2-RTT reads.
#[derive(Clone, Debug)]
pub struct DirChunkMeta {
    pub chunk_uuid: [u8; 16],
    pub footer_auth_or_blake3: [u8; 32],
    pub schema_fingerprint: u64,
    pub chunk_bytes: u64,
    pub footer_off: u64,
    pub footer_len: u32,
    pub footer_crc32c: u32,
    pub num_rows: u32,
    pub key_id: u32,
    pub format_major: u16,
    pub file_flags: u16,
    pub is_sidecar: bool,
}

impl From<&ChunkDirHeader> for DirChunkMeta {
    fn from(h: &ChunkDirHeader) -> Self {
        Self {
            chunk_uuid: h.chunk_uuid,
            footer_auth_or_blake3: h.footer_auth_or_blake3,
            schema_fingerprint: h.schema_fingerprint,
            chunk_bytes: h.chunk_bytes,
            footer_off: h.footer_off,
            footer_len: h.footer_len,
            footer_crc32c: h.footer_crc32c,
            num_rows: h.num_rows,
            key_id: h.key_id,
            format_major: h.format_major,
            file_flags: h.file_flags,
            is_sidecar: false,
        }
    }
}

impl From<&SidecarChunkDirHeader> for DirChunkMeta {
    fn from(h: &SidecarChunkDirHeader) -> Self {
        Self {
            chunk_uuid: h.sidecar_uuid,
            footer_auth_or_blake3: h.footer_auth_or_blake3,
            schema_fingerprint: h.schema_fingerprint,
            chunk_bytes: h.chunk_bytes,
            footer_off: h.footer_off,
            footer_len: h.footer_len,
            footer_crc32c: h.footer_crc32c,
            num_rows: h.num_rows,
            key_id: h.key_id,
            format_major: h.format_major,
            file_flags: h.file_flags,
            is_sidecar: true,
        }
    }
}

/// Column layout specification from `LDSM` (`LogicalSchema` + `group_layouts_json`) used by
/// `ChunkReaderV2::open_from_dir_spans` to reconstruct descriptors without fetching the `.ld2` Footer.
#[derive(Clone, Debug)]
pub struct DirColumnSpec {
    pub file_local_column_id: u32,
    pub name: String,
    pub logical_type_id: u16,
    pub elem_dtype_id: u16,
    pub list_depth: u8,
    pub shape: Vec<u32>,
    pub group_id: Option<u32>,
    pub group_field_off: u32,
    pub byte_width: u32,
}

#[derive(Clone)]
pub(crate) struct SparseBacking {
    pub total_len: u64,
    /// Sorted, non-overlapping, merged byte ranges `(start_offset, bytes)`.
    pub segments: Vec<(u64, Bytes)>,
}

impl SparseBacking {
    pub(crate) fn from_segments(total_len: u64, segments: Vec<(u64, Vec<u8>)>) -> Self {
        Self::from_bytes_segments(
            total_len,
            segments
                .into_iter()
                .map(|(s, v)| (s, Bytes::from(v)))
                .collect(),
        )
    }

    pub(crate) fn from_bytes_segments(total_len: u64, mut segments: Vec<(u64, Bytes)>) -> Self {
        segments.retain(|(_, b)| !b.is_empty());
        segments.sort_unstable_by_key(|(s, _)| *s);
        let mut merged: Vec<(u64, Bytes)> = Vec::with_capacity(segments.len());
        for (start, bytes) in segments {
            if let Some((prev_start, prev_bytes)) = merged.last_mut() {
                let prev_end = prev_start.saturating_add(prev_bytes.len() as u64);
                if start <= prev_end {
                    let next_end = start.saturating_add(bytes.len() as u64);
                    if next_end > prev_end {
                        let skip = (prev_end - start) as usize;
                        let mut combined =
                            Vec::with_capacity(prev_bytes.len() + bytes.len() - skip);
                        combined.extend_from_slice(prev_bytes);
                        combined.extend_from_slice(&bytes[skip..]);
                        *prev_bytes = Bytes::from(combined);
                    }
                    continue;
                }
            }
            merged.push((start, bytes));
        }
        Self {
            total_len,
            segments: merged,
        }
    }
}

#[derive(Clone)]
pub(crate) enum Backing {
    Owned(Bytes),
    Mmap(Arc<Mmap>),
    /// Zero-copy memory-mapped prefix of length `len` (e.g. `.ldcb` NodeCache entry before its 16B footer).
    MmapSlice {
        mmap: Arc<Mmap>,
        len: usize,
    },
    Sparse(Arc<SparseBacking>),
}

impl Backing {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_ref(),
            Self::Mmap(m) => m.as_ref(),
            Self::MmapSlice { mmap, len } => &mmap[..*len],
            Self::Sparse(_) => &[],
        }
    }

    #[inline]
    pub(crate) fn total_len(&self) -> u64 {
        match self {
            Self::Owned(v) => v.len() as u64,
            Self::Mmap(m) => m.len() as u64,
            Self::MmapSlice { len, .. } => *len as u64,
            Self::Sparse(s) => s.total_len,
        }
    }

    #[inline]
    pub(crate) fn slice_range(&self, off: u64, len: u64) -> Ldv2Result<&[u8]> {
        let end = off
            .checked_add(len)
            .ok_or_else(|| Ldv2Error::InvalidFormat("slice range overflow".into()))?;
        let total = self.total_len();
        if end > total {
            return Err(Ldv2Error::InvalidFormat(format!(
                "slice [{off}..{end}) exceeds file_len {total}"
            )));
        }
        if len == 0 {
            return Ok(&[]);
        }
        match self {
            Self::Owned(v) => Ok(&v[off as usize..end as usize]),
            Self::Mmap(m) => Ok(&m[off as usize..end as usize]),
            Self::MmapSlice { mmap, .. } => Ok(&mmap[off as usize..end as usize]),
            Self::Sparse(s) => {
                // `s.segments` is sorted and non-overlapping; find the last segment with start <= off.
                let idx = s
                    .segments
                    .partition_point(|(seg_start, _)| *seg_start <= off);
                if idx > 0 {
                    let (seg_start, seg_bytes) = &s.segments[idx - 1];
                    let seg_end = seg_start.saturating_add(seg_bytes.len() as u64);
                    if end <= seg_end {
                        let lo = (off - *seg_start) as usize;
                        let hi = (end - *seg_start) as usize;
                        return Ok(&seg_bytes[lo..hi]);
                    }
                }
                Err(Ldv2Error::InvalidFormat(format!(
                    "sparse backing missing range [{off}..{end})"
                )))
            }
        }
    }
}

/// Decoded column values returned by `ChunkReaderV2::read_column` / `take_column_rows`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedColumn {
    pub column_id: u32,
    pub name: String,
    pub logical_type_id: u16,
    pub elem_dtype_id: u16,
    pub num_rows: usize,
    /// `None` if non-nullable; `Some(vec)` of 0/1 validity flags per returned row.
    pub validity: Option<Vec<u8>>,
    pub values: DecodedValues,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodedValues {
    /// Fixed-width primitive scalars (BOOL unpacked to `0`/`1` bytes) or fixed-shape tensors.
    Fixed {
        row_byte_width: usize,
        shape: Vec<u32>,
        data: Vec<u8>,
    },
    /// `UTF8` or `BINARY` rows.
    VarLen {
        is_utf8: bool,
        offsets: Vec<u64>,
        data: Vec<u8>,
    },
    /// Ragged list (`list_depth` in `1..=4`).
    ListVarLen {
        elem_dtype_id: u16,
        list_depth: u8,
        offset_levels: Vec<Vec<u64>>,
        data: Vec<u8>,
    },
    /// Variable-shape N-D tensor.
    VarTensor {
        elem_dtype_id: u16,
        shape_dims: Vec<u32>,
        row_offsets: Vec<u64>,
        row_shapes: Vec<u32>,
        data: Vec<u8>,
    },
    BlobRef(Vec<BlobRefRow>),
    VideoSegment(Vec<VideoSegmentRow>),
    TemporalArray {
        clip_offsets: Vec<u64>,
        frame_offsets: Vec<u64>,
        data: Vec<u8>,
    },
    ArrowPassthrough(Vec<(u32, Vec<u8>)>),
}

/// Per-column / per-group lock-free atomic bitset tracking which 256 KiB data stripes have
/// already passed CRC32C verification. Allows sparse `take_column_rows()` to verify ONLY the
/// stripes actually touched by `row_indices` (0 redundant CRC work) while guaranteeing every
/// byte returned to the caller is verified before use.
struct StripeVerifyState {
    table_verified: AtomicBool,
    all_verified: AtomicBool,
    stripe_bits: Box<[AtomicU64]>,
}

impl StripeVerifyState {
    fn new(has_stripe_crcs: bool, stripe_shift: u8, frame_count: u32) -> Self {
        let words = if has_stripe_crcs && stripe_shift != STRIPE_SHIFT_INLINE && frame_count > 0 {
            (frame_count as usize).div_ceil(64)
        } else {
            0
        };
        Self {
            table_verified: AtomicBool::new(false),
            all_verified: AtomicBool::new(false),
            stripe_bits: (0..words)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }

    #[inline]
    fn is_stripe_verified(&self, st: usize) -> bool {
        let w = st >> 6;
        if w >= self.stripe_bits.len() {
            return false;
        }
        ((self.stripe_bits[w].load(Ordering::Acquire) >> (st & 63)) & 1) != 0
    }

    #[inline]
    fn mark_stripe_verified(&self, st: usize) {
        let w = st >> 6;
        if w < self.stripe_bits.len() {
            self.stripe_bits[w].fetch_or(1u64 << (st & 63), Ordering::Release);
        }
    }
}

/// Zero-copy validated slice descriptor for direct read-only DLPack v1.0 export
/// from an `Mmap` or `SharedBytes` backing without heap copying.
#[cfg(any(feature = "python", test))]
pub(crate) struct ZeroCopyDlpackSlice {
    pub backing: Backing,
    pub offset: usize,
    pub len: usize,
    pub logical_type_id: u16,
    pub dlpack_dtype_id: u16,
    pub shape: Vec<i64>,
}

/// Zero-copy validated `.ld2` / `.col.ld2` chunk reader.
pub struct ChunkReaderV2 {
    backing: Backing,
    pub header: FileHeader,
    pub trailer: FileTrailer,
    pub footer_off: u64,
    pub footer_header: FooterHeader,
    /// `FooterAuthTag` (HMAC-SHA256) when encrypted, or `BLAKE3-256(FileHeader || Footer || FileTrailer)` when unencrypted (M6).
    pub footer_auth_or_blake3: [u8; 32],
    pub groups: Vec<ColumnGroupDescriptor>,
    pub columns: Vec<ColumnDescriptor>,
    pub column_names: Vec<String>,
    pub name_to_index: HashMap<String, usize>,
    pub id_to_index: HashMap<u32, usize>,
    pub shape_table: Vec<u32>,
    pub pytree_spec: Option<String>,
    pub sidecar_provenance: Option<SidecarProvenance>,
    pub sparse_row_map: Option<RoaringBitmap>,
    pub user_metadata: Vec<(String, String)>,
    pub blob_ref_tables: Option<BlobRefTables>,
    chunk_keys: Option<ChunkKeys>,
    max_frame_alloc: usize,
    verified_offsets_crc: Box<[AtomicBool]>,
    verified_col_stripes: Box<[StripeVerifyState]>,
    verified_group_stripes: Box<[StripeVerifyState]>,
    fast_fixed_cache: Box<[OnceLock<Option<FastFixedLayout>>]>,
    fast_varlen_cache: Box<[OnceLock<Option<FastVarLenLayout>>]>,
    fast_list_binary_cache: Box<[OnceLock<Option<FastListBinaryLayout>>]>,
    advise_dontneed_on_drop: bool,
}

impl Drop for ChunkReaderV2 {
    fn drop(&mut self) {
        #[cfg(unix)]
        if self.advise_dontneed_on_drop {
            if let Backing::Mmap(ref mut m) = self.backing {
                if let Some(mmap) = Arc::get_mut(m) {
                    // SAFETY: `Arc::get_mut` guarantees unique ownership of this read-only,
                    // file-backed `Mmap` with no other `Arc` clones alive. `MADV_DONTNEED`
                    // merely releases clean file-backed page-cache pages right before unmapping.
                    unsafe {
                        let _ = mmap.unchecked_advise(memmap2::UncheckedAdvice::DontNeed);
                    }
                }
            }
        }
    }
}

impl ChunkReaderV2 {
    pub fn backing_overlaps(&self, ptr: *const u8, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let a_start = ptr as usize;
        let a_end = a_start.saturating_add(len);
        let check = |s: &[u8]| {
            if s.is_empty() {
                return false;
            }
            let b_start = s.as_ptr() as usize;
            let b_end = b_start.saturating_add(s.len());
            a_start < b_end && b_start < a_end
        };
        match &self.backing {
            Backing::Owned(v) => check(v),
            Backing::Mmap(m) => check(m),
            Backing::MmapSlice { mmap, len } => check(&mmap[..*len]),
            Backing::Sparse(sp) => sp.segments.iter().any(|(_, b)| check(b)),
        }
    }

    pub fn open_bytes(bytes: Vec<u8>, key_ring: Option<&KeyRing>) -> Ldv2Result<Self> {
        Self::open_bytes_with_options(bytes, key_ring, false)
    }

    pub fn open_bytes_with_options(
        bytes: Vec<u8>,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
    ) -> Ldv2Result<Self> {
        Self::open_bytes_shared_with_options(Bytes::from(bytes), key_ring, require_encryption)
    }

    pub fn open_bytes_shared_with_options(
        bytes: Bytes,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
    ) -> Ldv2Result<Self> {
        Self::open_backing(
            Backing::Owned(bytes),
            key_ring,
            DEFAULT_MAX_FRAME_UNCOMPRESSED_BYTES as usize,
            require_encryption,
        )
    }

    pub fn open_mmap_slice_with_options(
        mmap: Arc<Mmap>,
        len: usize,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
    ) -> Ldv2Result<Self> {
        if len > mmap.len() {
            return Err(Ldv2Error::InvalidFormat(format!(
                "mmap slice len {len} exceeds mmap len {}",
                mmap.len()
            )));
        }
        Self::open_backing(
            Backing::MmapSlice { mmap, len },
            key_ring,
            DEFAULT_MAX_FRAME_UNCOMPRESSED_BYTES as usize,
            require_encryption,
        )
    }

    pub fn open_sparse(
        total_len: u64,
        segments: Vec<(u64, Vec<u8>)>,
        key_ring: Option<&KeyRing>,
    ) -> Ldv2Result<Self> {
        Self::open_sparse_with_options(total_len, segments, key_ring, false)
    }

    pub fn open_sparse_with_options(
        total_len: u64,
        segments: Vec<(u64, Vec<u8>)>,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
    ) -> Ldv2Result<Self> {
        Self::open_backing(
            Backing::Sparse(Arc::new(SparseBacking::from_segments(total_len, segments))),
            key_ring,
            DEFAULT_MAX_FRAME_UNCOMPRESSED_BYTES as usize,
            require_encryption,
        )
    }

    pub fn open_sparse_bytes_with_options(
        total_len: u64,
        segments: Vec<(u64, Bytes)>,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
    ) -> Ldv2Result<Self> {
        Self::open_backing(
            Backing::Sparse(Arc::new(SparseBacking::from_bytes_segments(
                total_len, segments,
            ))),
            key_ring,
            DEFAULT_MAX_FRAME_UNCOMPRESSED_BYTES as usize,
            require_encryption,
        )
    }

    /// Zero-Footer 1-RTT/2-RTT constructor: reconstructs `ChunkReaderV2`
    /// directly from `LDPG` `DirChunkMeta` + `DirSpanEntry[]` + `LDSM` `DirColumnSpec[]`,
    /// requiring **zero** `[0..64]` header GETs and **zero** Footer GETs!
    pub fn open_from_dir_spans(
        meta: &DirChunkMeta,
        spans: &[DirSpanEntry],
        col_specs: &[DirColumnSpec],
        segments: Vec<(u64, Bytes)>,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
    ) -> Ldv2Result<Self> {
        if meta.format_major != FORMAT_MAJOR {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unsupported DirChunkMeta format_major {} (expected {FORMAT_MAJOR})",
                meta.format_major
            )));
        }
        if meta.num_rows == u32::MAX {
            return Err(Ldv2Error::InvalidFormat(
                "DirChunkMeta num_rows == u32::MAX violates contract invariant".into(),
            ));
        }
        if (meta.file_flags & FILE_HEADER_INCOMPAT_MASK) & !FILE_HEADER_KNOWN_FLAGS != 0 {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown DirChunkMeta incompat file_flags: {:#06x}",
                meta.file_flags
            )));
        }
        if (meta.file_flags & FLAG_SPARSE_PATCH) != 0 {
            return Err(Ldv2Error::InvalidFormat(
                "FLAG_SPARSE_PATCH sidecars require footer read (unsupported via open_from_dir_spans)"
                    .into(),
            ));
        }
        let is_encrypted = (meta.file_flags & FLAG_ENCRYPTED_AES_256_GCM) != 0;
        if is_encrypted != (meta.key_id != 0) {
            return Err(Ldv2Error::InvalidFormat(
                "DirChunkMeta key_id inconsistent with FLAG_ENCRYPTED_AES_256_GCM".into(),
            ));
        }
        let trailer_overhead = if is_encrypted {
            (FILE_TRAILER_SIZE + FOOTER_AUTH_TAG_SIZE) as u64
        } else {
            FILE_TRAILER_SIZE as u64
        };
        let footer_end = meta
            .footer_off
            .checked_add(meta.footer_len as u64)
            .and_then(|v| v.checked_add(trailer_overhead))
            .ok_or_else(|| {
                Ldv2Error::InvalidFormat("DirChunkMeta footer bounds overflow".into())
            })?;
        if meta.footer_off < FILE_HEADER_SIZE as u64
            || meta.footer_len == 0
            || footer_end > meta.chunk_bytes
        {
            return Err(Ldv2Error::InvalidFormat(format!(
                "DirChunkMeta footer [{}, +{}) + trailer {trailer_overhead} out of chunk bounds ({})",
                meta.footer_off, meta.footer_len, meta.chunk_bytes
            )));
        }
        if require_encryption && !is_encrypted {
            return Err(Ldv2Error::Crypto(
                "require_encryption=true rejected unencrypted chunk via DirSpanEntry".into(),
            ));
        }
        let chunk_keys = if is_encrypted {
            let kr = key_ring.ok_or_else(|| {
                Ldv2Error::Crypto("encrypted chunk opened without KeyRing".into())
            })?;
            let dek = kr.get(meta.key_id)?;
            Some(ChunkKeys::derive(dek, meta.chunk_uuid)?)
        } else {
            None
        };

        // Validate every DirSpanEntry against chunk metadata and bounds before constructing descriptors.
        let mut seen_span_keys: std::collections::HashSet<(u8, u32)> =
            std::collections::HashSet::with_capacity(spans.len());
        let mut non_empty_regions: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
        for sp in spans {
            if !seen_span_keys.insert((sp.kind, sp.id)) {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "duplicate DirSpanEntry (kind={}, id={})",
                    sp.kind, sp.id
                )));
            }
            let span_encrypted = (sp.flags & DIR_SPAN_ENCRYPTED) != 0;
            if span_encrypted != is_encrypted {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "DirSpanEntry (kind={}, id={}) ENCRYPTED flag disagrees with chunk encryption state",
                    sp.kind, sp.id
                )));
            }
            if !is_valid_stripe_shift(sp.stripe_shift) {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "DirSpanEntry (kind={}, id={}) invalid stripe_shift {}",
                    sp.kind, sp.id, sp.stripe_shift
                )));
            }
            let region_end = sp.region_off.checked_add(sp.region_len).ok_or_else(|| {
                Ldv2Error::InvalidFormat("DirSpanEntry region_off + region_len overflow".into())
            })?;
            if region_end > meta.footer_off
                || (sp.region_len > 0 && sp.region_off < FILE_HEADER_SIZE as u64)
            {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "DirSpanEntry (kind={}, id={}) region [{}..{region_end}) out of pre-footer bounds ({})",
                    sp.kind, sp.id, sp.region_off, meta.footer_off
                )));
            }
            if sp.region_len > 0 {
                non_empty_regions.push((sp.region_off, region_end));
            }
            let data_end = sp.data_rel_off.checked_add(sp.data_len).ok_or_else(|| {
                Ldv2Error::InvalidFormat("DirSpanEntry data_rel_off + data_len overflow".into())
            })?;
            if data_end > sp.region_len {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "DirSpanEntry (kind={}, id={}) data span exceeds region_len",
                    sp.kind, sp.id
                )));
            }
            let has_stripes = (sp.flags & DIR_SPAN_HAS_STRIPE_CRCS) != 0;
            let has_ft_flag = (sp.flags & DIR_SPAN_HAS_FRAME_TABLE) != 0;
            if has_stripes && has_ft_flag {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "DirSpanEntry (kind={}, id={}) sets both HAS_STRIPE_CRCS and HAS_FRAME_TABLE",
                    sp.kind, sp.id
                )));
            }
            if meta.num_rows == 0 && (has_ft_flag || has_stripes || sp.frame_count != 0) {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "DirSpanEntry (kind={}, id={}) cannot have frame/stripe table when num_rows == 0",
                    sp.kind, sp.id
                )));
            }
            if has_ft_flag && sp.frame_count == 0 {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "DirSpanEntry (kind={}, id={}) sets HAS_FRAME_TABLE with frame_count == 0",
                    sp.kind, sp.id
                )));
            }
            if !has_ft_flag && !has_stripes && sp.frame_count != 0 {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "DirSpanEntry (kind={}, id={}) has frame_count {} without HAS_FRAME_TABLE or HAS_STRIPE_CRCS",
                    sp.kind, sp.id, sp.frame_count
                )));
            }
            if !has_stripes && sp.stripe_shift != 0 {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "non-striped DirSpanEntry (kind={}, id={}) must have stripe_shift == 0 (got {})",
                    sp.kind, sp.id, sp.stripe_shift
                )));
            }
            if has_stripes {
                if sp.data_len == 0 {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "striped DirSpanEntry (kind={}, id={}) requires data_len > 0",
                        sp.kind, sp.id
                    )));
                }
                if sp.stripe_shift == STRIPE_SHIFT_INLINE {
                    if sp.frame_count != 0 {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "inline stripe CRC DirSpanEntry (kind={}, id={}) must have frame_count == 0",
                            sp.kind, sp.id
                        )));
                    }
                } else {
                    if sp.frame_count > MAX_FRAME_COUNT {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry (kind={}, id={}) stripe frame_count {} exceeds MAX_FRAME_COUNT",
                            sp.kind, sp.id, sp.frame_count
                        )));
                    }
                    let stripe_size = stripe_size_for_shift(sp.stripe_shift).ok_or_else(|| {
                        Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry (kind={}, id={}) invalid stripe_shift {}",
                            sp.kind, sp.id, sp.stripe_shift
                        ))
                    })? as u64;
                    let expected_stripes = sp.data_len.div_ceil(stripe_size);
                    if (sp.frame_count as u64) != expected_stripes {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry (kind={}, id={}) stripe frame_count {} != expected {expected_stripes}",
                            sp.kind, sp.id, sp.frame_count
                        )));
                    }
                }
            }
            match sp.kind {
                SPAN_KIND_GROUP => {
                    if !is_known_group_codec(sp.codec_id) {
                        return Err(Ldv2Error::UnsupportedFeature(format!(
                            "DirSpanEntry group {} unsupported codec_id {}",
                            sp.id, sp.codec_id
                        )));
                    }
                    if sp.row_stride == 0 {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry group {} has row_stride == 0",
                            sp.id
                        )));
                    }
                    if has_stripes && (is_encrypted || sp.codec_id != CODEC_NONE) {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry group {} illegally sets HAS_STRIPE_CRCS",
                            sp.id
                        )));
                    }
                    if meta.num_rows > 0 {
                        if is_encrypted || sp.codec_id != CODEC_NONE {
                            if !has_ft_flag || sp.frame_count == 0 {
                                return Err(Ldv2Error::InvalidFormat(format!(
                                    "encrypted or compressed DirSpanEntry group {} MUST have a non-empty frame table",
                                    sp.id
                                )));
                            }
                        } else {
                            if has_ft_flag {
                                return Err(Ldv2Error::InvalidFormat(format!(
                                    "unencrypted CODEC_NONE DirSpanEntry group {} cannot set HAS_FRAME_TABLE",
                                    sp.id
                                )));
                            }
                            let min_group_bytes = (meta.num_rows as u64)
                                .checked_mul(sp.row_stride as u64)
                                .ok_or_else(|| {
                                    Ldv2Error::InvalidFormat(
                                        "DirSpanEntry group size overflow".into(),
                                    )
                                })?;
                            if sp.data_len < min_group_bytes {
                                return Err(Ldv2Error::InvalidFormat(format!(
                                    "unframed DirSpanEntry group {} data_len {} < num_rows*row_stride {min_group_bytes}",
                                    sp.id, sp.data_len
                                )));
                            }
                        }
                    }
                }
                SPAN_KIND_COLUMN => {
                    if !is_known_encoding(sp.encoding_id as u16) {
                        return Err(Ldv2Error::UnsupportedFeature(format!(
                            "DirSpanEntry column {} unsupported encoding_id {}",
                            sp.id, sp.encoding_id
                        )));
                    }
                    if sp.encoding_id == ENC_PACKED_GROUP_MEMBER as u8 {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry column {} cannot be nullable/standalone PACKED_GROUP_MEMBER",
                            sp.id
                        )));
                    }
                    if !is_known_column_codec(sp.codec_id) {
                        return Err(Ldv2Error::UnsupportedFeature(format!(
                            "DirSpanEntry column {} unsupported codec_id {}",
                            sp.id, sp.codec_id
                        )));
                    }
                    if sp.physical_elem_dtype_id != 0
                        && !is_known_logical_type(sp.physical_elem_dtype_id)
                    {
                        return Err(Ldv2Error::UnsupportedFeature(format!(
                            "DirSpanEntry column {} unknown physical_elem_dtype_id {}",
                            sp.id, sp.physical_elem_dtype_id
                        )));
                    }
                    if sp.list_depth > 4 || sp.shape_ndim > 8 {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry column {} invalid list_depth={} or shape_ndim={}",
                            sp.id, sp.list_depth, sp.shape_ndim
                        )));
                    }
                    let offs_end =
                        sp.offsets_rel_off
                            .checked_add(sp.offsets_len)
                            .ok_or_else(|| {
                                Ldv2Error::InvalidFormat(
                                    "DirSpanEntry offsets_rel_off + offsets_len overflow".into(),
                                )
                            })?;
                    if offs_end > sp.region_len {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry column {} offsets span exceeds region_len",
                            sp.id
                        )));
                    }
                    let is_unframed_bitpack = !is_encrypted
                        && !has_ft_flag
                        && sp.encoding_id == ENC_FIXED_WIDTH as u8
                        && sp.codec_id == CODEC_BITPACK
                        && BitpackParam::from_wire(sp.codec_param)
                            .is_ok_and(|bp| bp.bit_width != 0 || bp.for_mode);
                    if has_stripes
                        && (is_encrypted
                            || sp.encoding_id == ENC_ARROW_PASSTHROUGH as u8
                            || (sp.codec_id != CODEC_NONE && !is_unframed_bitpack))
                    {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry column {} illegally sets HAS_STRIPE_CRCS",
                            sp.id
                        )));
                    }
                    if meta.num_rows > 0
                        && (is_encrypted
                            || sp.encoding_id == ENC_ARROW_PASSTHROUGH as u8
                            || (sp.codec_id != CODEC_NONE && !is_unframed_bitpack))
                        && (!has_ft_flag || sp.frame_count == 0)
                    {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry column {} (encrypted/compressed/arrow) MUST have a non-empty frame table",
                            sp.id
                        )));
                    }
                    if (is_encrypted || has_ft_flag) && sp.offsets_len != 0 {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "framed/encrypted DirSpanEntry column {} must have offsets_len == 0",
                            sp.id
                        )));
                    }
                }
                other => {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "DirSpanEntry unknown kind {other}"
                    )));
                }
            }
            let mut ft_span: Option<(u64, u64)> = None;
            if (has_ft_flag || has_stripes) && sp.frame_count > 0 {
                if sp.frame_count > MAX_FRAME_COUNT {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "DirSpanEntry (kind={}, id={}) frame_count {} exceeds MAX_FRAME_COUNT",
                        sp.kind, sp.id, sp.frame_count
                    )));
                }
                let ft_len = if has_stripes {
                    (sp.frame_count as u64).checked_mul(4)
                } else {
                    (sp.frame_count as u64)
                        .checked_mul(FRAME_DESC_SIZE as u64)
                        .and_then(|n| {
                            n.checked_add(if is_encrypted { GCM_TAG_SIZE as u64 } else { 0 })
                        })
                }
                .ok_or_else(|| {
                    Ldv2Error::InvalidFormat("DirSpanEntry frame table size overflow".into())
                })?;
                let ft_end = sp.frame_table_rel_off.checked_add(ft_len).ok_or_else(|| {
                    Ldv2Error::InvalidFormat("DirSpanEntry frame_table_rel_off overflow".into())
                })?;
                if ft_end > sp.region_len {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "DirSpanEntry (kind={}, id={}) frame/stripe table exceeds region_len",
                        sp.kind, sp.id
                    )));
                }
                if ft_len > 0 {
                    ft_span = Some((sp.frame_table_rel_off, ft_end));
                }
            }
            // Verify internal sub-regions (validity / offsets / data / frame_table) do not overlap.
            let mut sub_spans: Vec<(u64, u64)> = Vec::with_capacity(4);
            if (sp.flags & DIR_SPAN_NULLABLE) != 0 && meta.num_rows > 0 {
                let raw_val_len = (meta.num_rows as u64).div_ceil(8);
                let val_len = raw_val_len
                    .checked_add(if is_encrypted { GCM_TAG_SIZE as u64 } else { 0 })
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat("DirSpanEntry validity_len overflow".into())
                    })?;
                if val_len > sp.region_len {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "DirSpanEntry (kind={}, id={}) validity span exceeds region_len",
                        sp.kind, sp.id
                    )));
                }
                if val_len > 0 {
                    sub_spans.push((0, val_len));
                }
            }
            if sp.offsets_len > 0 {
                sub_spans.push((sp.offsets_rel_off, sp.offsets_rel_off + sp.offsets_len));
            }
            if sp.data_len > 0 {
                sub_spans.push((sp.data_rel_off, sp.data_rel_off + sp.data_len));
            }
            if let Some(fs) = ft_span {
                sub_spans.push(fs);
            }
            sub_spans.sort_unstable_by_key(|&(s, _)| s);
            for w in sub_spans.windows(2) {
                if w[0].1 > w[1].0 {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "DirSpanEntry (kind={}, id={}) overlapping sub-regions [{}, {}) and [{}, {})",
                        sp.kind, sp.id, w[0].0, w[0].1, w[1].0, w[1].1
                    )));
                }
            }
        }
        non_empty_regions.sort_unstable_by_key(|&(s, _)| s);
        for w in non_empty_regions.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "overlapping DirSpanEntry regions [{}, {}) and [{}, {})",
                    w[0].0, w[0].1, w[1].0, w[1].1
                )));
            }
        }

        let header = FileHeader {
            magic: FILE_HEADER_MAGIC,
            format_major: meta.format_major,
            format_minor: FORMAT_MINOR,
            min_reader_ver: FORMAT_VERSION_U16,
            flags: meta.file_flags,
            key_id: meta.key_id,
            chunk_uuid: meta.chunk_uuid,
            num_rows: meta.num_rows,
            file_kind: if meta.is_sidecar {
                FILE_KIND_SIDECAR_CHUNK
            } else {
                FILE_KIND_BASE_CHUNK
            },
            reserved: [0u8; 20],
            header_crc32c: 0,
        };
        let trailer = FileTrailer {
            footer_len: meta.footer_len,
            footer_crc32c: meta.footer_crc32c,
            trailer_flags: 0,
            magic: FILE_TRAILER_MAGIC,
        };
        let footer_header = FooterHeader {
            tlv_count: 0,
            footer_version: 1,
            reserved: 0,
            schema_fingerprint: meta.schema_fingerprint,
        };

        let mut groups: Vec<ColumnGroupDescriptor> = Vec::new();
        for sp in spans.iter().filter(|s| s.kind == SPAN_KIND_GROUP) {
            let mut gflags = 0u16;
            if (sp.flags & DIR_SPAN_ENCRYPTED) != 0 {
                gflags |= GROUP_FLAG_ENCRYPTED;
            }
            if (sp.flags & DIR_SPAN_HAS_STRIPE_CRCS) != 0 {
                gflags |= GROUP_FLAG_HAS_STRIPE_CRCS;
            }
            if (sp.flags & DIR_SPAN_ALIGN_4K) != 0 {
                gflags |= GROUP_FLAG_ALIGN_4K;
            }
            let has_ft = (sp.flags & DIR_SPAN_HAS_FRAME_TABLE) != 0
                || ((sp.flags & DIR_SPAN_HAS_STRIPE_CRCS) != 0
                    && sp.stripe_shift != STRIPE_SHIFT_INLINE);
            let frame_table_off = if has_ft {
                let off = sp
                    .region_off
                    .checked_add(sp.frame_table_rel_off)
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat("group frame_table_off overflow".into())
                    })?;
                if off == 0 {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "DirSpanEntry group {} frame_table_off must be non-zero",
                        sp.id
                    )));
                }
                off
            } else {
                0
            };
            let data_off = sp
                .region_off
                .checked_add(sp.data_rel_off)
                .ok_or_else(|| Ldv2Error::InvalidFormat("group data_off overflow".into()))?;
            groups.push(ColumnGroupDescriptor {
                group_id: sp.id,
                flags: gflags,
                codec_id: sp.codec_id,
                codec_param: sp.codec_param,
                row_stride: sp.row_stride,
                member_count: 0,
                region_off: sp.region_off,
                region_len: sp.region_len,
                data_off,
                data_len: sp.data_len,
                frame_table_off,
                frame_count: sp.frame_count,
                frame_table_crc32c: sp.frame_table_crc32c,
                uncompressed_bytes: sp.uncompressed_bytes,
                stripe_shift: sp.stripe_shift,
                reserved: [0u8; 7],
            });
        }
        groups.sort_by_key(|g| g.group_id);

        let mut columns = Vec::with_capacity(col_specs.len());
        let mut column_names = Vec::with_capacity(col_specs.len());
        let mut name_to_index = HashMap::with_capacity(col_specs.len());
        let mut id_to_index = HashMap::with_capacity(col_specs.len());
        let mut shape_table: Vec<u32> = Vec::new();

        for spec in col_specs {
            if name_to_index.contains_key(&spec.name) {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "duplicate column name '{}' in DirColumnSpec[]",
                    spec.name
                )));
            }
            if id_to_index.contains_key(&spec.file_local_column_id) {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "duplicate file_local_column_id {} in DirColumnSpec[]",
                    spec.file_local_column_id
                )));
            }
            if spec.logical_type_id == TYPE_FIXED_TENSOR && spec.shape.contains(&0) {
                return Err(Ldv2Error::InvalidFormat(
                    "FIXED_TENSOR dimension must be > 0".into(),
                ));
            }
            let shape_off = u32::try_from(shape_table.len().saturating_mul(4))
                .map_err(|_| Ldv2Error::InvalidFormat("shape_table offset exceeds u32".into()))?;
            let shape_ndim = u8::try_from(spec.shape.len())
                .map_err(|_| Ldv2Error::InvalidArgument("shape ndim exceeds u8".into()))?;
            shape_table.extend_from_slice(&spec.shape);

            let desc = if let Some(gid) = spec.group_id {
                let parent = groups.iter().find(|g| g.group_id == gid).ok_or_else(|| {
                    Ldv2Error::InvalidFormat(format!("DirSpanEntry missing for group_id {gid}"))
                })?;
                if spec.byte_width == 0
                    || (spec.group_field_off as u64)
                        .checked_add(spec.byte_width as u64)
                        .is_none_or(|end| end > parent.row_stride as u64)
                {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "PACKED_GROUP_MEMBER column {} field [{}, +{}) exceeds group {} row_stride {}",
                        spec.file_local_column_id,
                        spec.group_field_off,
                        spec.byte_width,
                        gid,
                        parent.row_stride
                    )));
                }
                let cflags = if is_encrypted { COL_FLAG_ENCRYPTED } else { 0 };
                ColumnDescriptor {
                    column_id: spec.file_local_column_id,
                    name_str_off: 0,
                    name_str_len: 0,
                    logical_type_id: spec.logical_type_id,
                    elem_dtype_id: spec.elem_dtype_id,
                    encoding_id: ENC_PACKED_GROUP_MEMBER,
                    codec_id: parent.codec_id,
                    codec_param: parent.codec_param,
                    list_depth: spec.list_depth,
                    flags: cflags,
                    shape_ndim,
                    shape_off,
                    group_id: gid,
                    group_field_off: spec.group_field_off,
                    region_off: 0,
                    region_len: 0,
                    validity_off: 0,
                    validity_len: 0,
                    offsets_off: 0,
                    offsets_len: 0,
                    data_off: 0,
                    data_len: spec.byte_width as u64,
                    frame_table_off: 0,
                    frame_count: 0,
                    validity_crc32c: 0,
                    offsets_crc32c: 0,
                    frame_table_crc32c: 0,
                    null_count: 0,
                    zone_min: [0u8; 8],
                    zone_max: [0u8; 8],
                    total_elements: meta.num_rows as u64,
                    uncompressed_bytes: (meta.num_rows as u64)
                        .saturating_mul(spec.byte_width as u64),
                    stripe_shift: 0,
                    reserved: [0u8; 15],
                }
            } else {
                let sp = spans
                    .iter()
                    .find(|s| s.kind == SPAN_KIND_COLUMN && s.id == spec.file_local_column_id)
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry missing for standalone column_id {}",
                            spec.file_local_column_id
                        ))
                    })?;
                if sp.shape_ndim != 0 && sp.shape_ndim != shape_ndim {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "DirSpanEntry column {} shape_ndim {} disagrees with spec shape len {shape_ndim}",
                        spec.file_local_column_id, sp.shape_ndim
                    )));
                }
                let mut cflags = 0u16;
                if (sp.flags & DIR_SPAN_NULLABLE) != 0 {
                    cflags |= COL_FLAG_NULLABLE;
                }
                if (sp.flags & DIR_SPAN_ENCRYPTED) != 0 {
                    cflags |= COL_FLAG_ENCRYPTED;
                }
                if (sp.flags & DIR_SPAN_HAS_STRIPE_CRCS) != 0 {
                    cflags |= COL_FLAG_HAS_STRIPE_CRCS;
                }
                if (sp.flags & DIR_SPAN_ALIGN_4K) != 0 {
                    cflags |= COL_FLAG_ALIGN_4K;
                }
                let is_nullable = (sp.flags & DIR_SPAN_NULLABLE) != 0;
                let (validity_off, validity_len) = if is_nullable && meta.num_rows > 0 {
                    let vlen = (bitmap_bytes(meta.num_rows) as u64)
                        + if is_encrypted { GCM_TAG_SIZE as u64 } else { 0 };
                    if vlen > sp.region_len {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry column {} validity_len {vlen} exceeds region_len {}",
                            spec.file_local_column_id, sp.region_len
                        )));
                    }
                    (sp.region_off, vlen)
                } else {
                    (0u64, 0u64)
                };
                let offsets_off = if sp.offsets_len > 0 {
                    sp.region_off
                        .checked_add(sp.offsets_rel_off)
                        .ok_or_else(|| {
                            Ldv2Error::InvalidFormat("column offsets_off overflow".into())
                        })?
                } else {
                    0
                };
                let has_ft = (sp.flags & DIR_SPAN_HAS_FRAME_TABLE) != 0
                    || ((sp.flags & DIR_SPAN_HAS_STRIPE_CRCS) != 0
                        && sp.stripe_shift != STRIPE_SHIFT_INLINE);
                let frame_table_off = if has_ft {
                    let off = sp
                        .region_off
                        .checked_add(sp.frame_table_rel_off)
                        .ok_or_else(|| {
                            Ldv2Error::InvalidFormat("column frame_table_off overflow".into())
                        })?;
                    if off == 0 {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "DirSpanEntry column {} frame_table_off must be non-zero",
                            spec.file_local_column_id
                        )));
                    }
                    off
                } else {
                    0
                };
                let data_off = sp
                    .region_off
                    .checked_add(sp.data_rel_off)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("column data_off overflow".into()))?;
                let elem_dtype_id =
                    if sp.encoding_id == ENC_TEMPORAL_ARRAY as u8 && spec.elem_dtype_id == 0 {
                        TYPE_BINARY
                    } else {
                        spec.elem_dtype_id
                    };
                ColumnDescriptor {
                    column_id: spec.file_local_column_id,
                    name_str_off: 0,
                    name_str_len: 0,
                    logical_type_id: spec.logical_type_id,
                    elem_dtype_id,
                    encoding_id: sp.encoding_id as u16,
                    codec_id: sp.codec_id,
                    codec_param: sp.codec_param,
                    list_depth: sp.list_depth,
                    flags: cflags,
                    shape_ndim,
                    shape_off,
                    group_id: u32::MAX,
                    group_field_off: 0,
                    region_off: sp.region_off,
                    region_len: sp.region_len,
                    validity_off,
                    validity_len,
                    offsets_off,
                    offsets_len: sp.offsets_len,
                    data_off,
                    data_len: sp.data_len,
                    frame_table_off,
                    frame_count: sp.frame_count,
                    validity_crc32c: sp.validity_crc32c,
                    offsets_crc32c: sp.offsets_crc32c,
                    frame_table_crc32c: sp.frame_table_crc32c,
                    null_count: sp.null_count,
                    zone_min: [0u8; 8],
                    zone_max: [0u8; 8],
                    total_elements: sp.total_elements,
                    uncompressed_bytes: sp.uncompressed_bytes,
                    stripe_shift: sp.stripe_shift,
                    reserved: [0u8; 15],
                }
            };

            validate_column_type_encoding_combo(&desc)?;

            if desc.encoding_id == ENC_PACKED_GROUP_MEMBER {
                let expected_w = expected_packed_member_width(&desc, &shape_table)?;
                if spec.byte_width as usize != expected_w {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "PACKED_GROUP_MEMBER column {} byte_width {} != expected {expected_w}",
                        spec.file_local_column_id, spec.byte_width
                    )));
                }
            } else if meta.num_rows > 0 && !desc.is_framed() {
                match desc.encoding_id {
                    ENC_FIXED_WIDTH => {
                        if desc.codec_id == CODEC_BITPACK {
                            if desc.logical_type_id == TYPE_BOOL {
                                return Err(Ldv2Error::InvalidFormat(format!(
                                    "unframed BITPACK column {} cannot have logical_type_id TYPE_BOOL",
                                    desc.column_id
                                )));
                            }
                            let dtype = if desc.logical_type_id == TYPE_FIXED_TENSOR {
                                desc.elem_dtype_id
                            } else {
                                desc.logical_type_id
                            };
                            let bp = BitpackParam::from_wire(desc.codec_param)?;
                            bp.validate_for_dtype(dtype, false)?;
                            let row_w = standalone_fixed_row_bytes(&desc, &spec.shape)?;
                            let elem_w = primitive_byte_width(dtype).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("invalid BITPACK dtype".into())
                            })?;
                            let elems_per_row = row_w / elem_w;
                            if elems_per_row < 8 {
                                return Err(Ldv2Error::InvalidFormat(format!(
                                    "unframed BITPACK column {} requires elems_per_row >= 8",
                                    desc.column_id
                                )));
                            }
                            let packed_row = checked_bitpack_encoded_len_param(elems_per_row, bp)
                                .ok_or_else(|| {
                                    Ldv2Error::InvalidFormat("BITPACK row size overflow".into())
                                })? as u64;
                            let min_data = (meta.num_rows as u64)
                                .checked_mul(packed_row)
                                .ok_or_else(|| {
                                    Ldv2Error::InvalidFormat("BITPACK data size overflow".into())
                                })?;
                            if desc.data_len < min_data {
                                return Err(Ldv2Error::InvalidFormat(format!(
                                    "unframed BITPACK column {} data_len {} < required {min_data}",
                                    desc.column_id, desc.data_len
                                )));
                            }
                        } else {
                            let min_data = if desc.logical_type_id == TYPE_BOOL {
                                bitmap_bytes(meta.num_rows) as u64
                            } else {
                                let row_w = standalone_fixed_row_bytes(&desc, &spec.shape)? as u64;
                                (meta.num_rows as u64).checked_mul(row_w).ok_or_else(|| {
                                    Ldv2Error::InvalidFormat("fixed data size overflow".into())
                                })?
                            };
                            if desc.data_len < min_data {
                                return Err(Ldv2Error::InvalidFormat(format!(
                                    "unframed FIXED_WIDTH column {} data_len {} < required {min_data}",
                                    desc.column_id, desc.data_len
                                )));
                            }
                        }
                    }
                    ENC_BLOB_REF => {
                        let min_data = (meta.num_rows as u64)
                            .checked_mul(BLOB_REF_ROW_SIZE as u64)
                            .ok_or_else(|| {
                                Ldv2Error::InvalidFormat("BLOB_REF data size overflow".into())
                            })?;
                        if desc.data_len < min_data {
                            return Err(Ldv2Error::InvalidFormat(format!(
                                "unframed BLOB_REF column {} data_len {} < required {min_data}",
                                desc.column_id, desc.data_len
                            )));
                        }
                    }
                    ENC_VIDEO_SEGMENT => {
                        let min_data = (meta.num_rows as u64)
                            .checked_mul(VIDEO_SEGMENT_ROW_SIZE as u64)
                            .ok_or_else(|| {
                                Ldv2Error::InvalidFormat("VIDEO_SEGMENT data size overflow".into())
                            })?;
                        if desc.data_len < min_data {
                            return Err(Ldv2Error::InvalidFormat(format!(
                                "unframed VIDEO_SEGMENT column {} data_len {} < required {min_data}",
                                desc.column_id, desc.data_len
                            )));
                        }
                    }
                    ENC_VARLEN | ENC_LIST_VARLEN | ENC_VAR_TENSOR | ENC_TEMPORAL_ARRAY => {
                        let min_offs =
                            ((meta.num_rows as u64) + 1).checked_mul(8).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("min offsets overflow".into())
                            })?;
                        let required_offs = if desc.encoding_id == ENC_VAR_TENSOR {
                            let shapes_start = align_up_u64(min_offs, 64).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("VAR_TENSOR shapes align overflow".into())
                            })?;
                            let shapes_bytes = (meta.num_rows as u64)
                                .checked_mul(spec.shape.len() as u64)
                                .and_then(|n| n.checked_mul(4))
                                .ok_or_else(|| {
                                    Ldv2Error::InvalidFormat("VAR_TENSOR shapes overflow".into())
                                })?;
                            shapes_start.checked_add(shapes_bytes).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("VAR_TENSOR total offs overflow".into())
                            })?
                        } else {
                            min_offs
                        };
                        if desc.offsets_off == 0 || desc.offsets_len < required_offs {
                            return Err(Ldv2Error::InvalidFormat(format!(
                                "unframed column {} offsets_len {} < required {required_offs}",
                                desc.column_id, desc.offsets_len
                            )));
                        }
                    }
                    _ => {}
                }
            }

            let idx = columns.len();
            name_to_index.insert(spec.name.clone(), idx);
            id_to_index.insert(spec.file_local_column_id, idx);
            column_names.push(spec.name.clone());
            columns.push(desc);
        }

        let num_cols = columns.len();
        let verified_col_stripes: Box<[StripeVerifyState]> = columns
            .iter()
            .map(|c| StripeVerifyState::new(c.has_stripe_crcs(), c.stripe_shift, c.frame_count))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let verified_group_stripes: Box<[StripeVerifyState]> = groups
            .iter()
            .map(|g| StripeVerifyState::new(g.has_stripe_crcs(), g.stripe_shift, g.frame_count))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(Self {
            backing: Backing::Sparse(Arc::new(SparseBacking::from_bytes_segments(
                meta.chunk_bytes,
                segments,
            ))),
            header,
            trailer,
            footer_off: meta.footer_off,
            footer_header,
            footer_auth_or_blake3: meta.footer_auth_or_blake3,
            groups,
            columns,
            column_names,
            name_to_index,
            id_to_index,
            shape_table,
            pytree_spec: None,
            sidecar_provenance: None,
            sparse_row_map: None,
            user_metadata: Vec::new(),
            blob_ref_tables: None,
            chunk_keys,
            max_frame_alloc: DEFAULT_MAX_FRAME_UNCOMPRESSED_BYTES as usize,
            verified_offsets_crc: (0..num_cols).map(|_| AtomicBool::new(false)).collect(),
            verified_col_stripes,
            verified_group_stripes,
            fast_fixed_cache: (0..num_cols).map(|_| OnceLock::new()).collect(),
            fast_varlen_cache: (0..num_cols).map(|_| OnceLock::new()).collect(),
            fast_list_binary_cache: (0..num_cols).map(|_| OnceLock::new()).collect(),
            advise_dontneed_on_drop: false,
        })
    }

    /// Computes exact RTT-2 data byte ranges needed to decode `row_indices` for `col_names`
    /// once RTT-1 metadata sub-spans (`validity` + `offsets` / `frame_table`) are loaded into
    /// `self` (via `open_from_dir_spans`).
    pub fn plan_sparse_random_rows_rtt2(
        &self,
        col_names: &[&str],
        row_indices: &[u32],
    ) -> Ldv2Result<Vec<crate::ldv2::planner::ByteRange>> {
        use crate::ldv2::planner::ByteRange;
        let num_rows = self.header.num_rows;
        if num_rows == 0 || row_indices.is_empty() {
            return Ok(Vec::new());
        }
        for &r in row_indices {
            if r >= num_rows {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "row index {r} >= num_rows {num_rows}"
                )));
            }
        }
        let mut ranges: Vec<ByteRange> = Vec::new();
        let mut seen_groups = std::collections::HashSet::<u32>::new();
        for &name in col_names {
            let &idx = self
                .name_to_index
                .get(name)
                .ok_or_else(|| Ldv2Error::InvalidArgument(format!("unknown column '{name}'")))?;
            let desc = &self.columns[idx];
            if desc.encoding_id == ENC_PACKED_GROUP_MEMBER {
                if !seen_groups.insert(desc.group_id) {
                    continue;
                }
                let g = self
                    .groups
                    .iter()
                    .find(|g| g.group_id == desc.group_id)
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat(format!("missing group_id {}", desc.group_id))
                    })?;
                if g.is_framed() {
                    let frames = self.read_group_frame_table(g)?;
                    let mut touched = std::collections::HashSet::<usize>::new();
                    for &r in row_indices {
                        let fi = find_frame_for_row(&frames, r)?;
                        if touched.insert(fi) {
                            let fd = &frames[fi];
                            let s = g.data_off.checked_add(fd.comp_off).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("group frame start offset overflow".into())
                            })?;
                            let e = s.checked_add(fd.comp_len as u64).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("group frame end offset overflow".into())
                            })?;
                            ranges.push(ByteRange::new(s, e));
                        }
                    }
                } else if g.has_stripe_crcs() {
                    // Striped unframed group requires full data verification (or full region)
                    let region_end = g.region_off.checked_add(g.region_len).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("group region end overflow".into())
                    })?;
                    ranges.push(ByteRange::new(g.region_off, region_end));
                } else {
                    let stride = g.row_stride as u64;
                    for &r in row_indices {
                        let rel = (r as u64).checked_mul(stride).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("packed group row offset overflow".into())
                        })?;
                        let rel_end = rel.checked_add(stride).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("packed group row end overflow".into())
                        })?;
                        if rel_end > g.data_len {
                            return Err(Ldv2Error::InvalidFormat(
                                "packed group row exceeds data_len".into(),
                            ));
                        }
                        let s = g.data_off.checked_add(rel).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("packed group data_off overflow".into())
                        })?;
                        let e = g.data_off.checked_add(rel_end).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("packed group data_end overflow".into())
                        })?;
                        ranges.push(ByteRange::new(s, e));
                    }
                }
                continue;
            }
            if desc.is_framed() {
                let frames = self.read_column_frame_table(desc)?;
                let mut touched = std::collections::HashSet::<usize>::new();
                for &r in row_indices {
                    let fi = find_frame_for_row(&frames, r)?;
                    if touched.insert(fi) {
                        let fd = &frames[fi];
                        let s = desc.data_off.checked_add(fd.comp_off).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("column frame start offset overflow".into())
                        })?;
                        let e = s.checked_add(fd.comp_len as u64).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("column frame end offset overflow".into())
                        })?;
                        ranges.push(ByteRange::new(s, e));
                    }
                }
            } else if desc.encoding_id == ENC_VARLEN
                && (!desc.has_stripe_crcs() || desc.stripe_shift != STRIPE_SHIFT_INLINE)
            {
                let offs_raw = self.slice_range(desc.offsets_off, desc.offsets_len)?;
                self.verify_offsets_crc_once(idx, offs_raw, desc.offsets_crc32c, "VARLEN")?;
                let offs = parse_u64_offsets(offs_raw, num_rows as usize, Some(desc.data_len))?;
                if desc.has_stripe_crcs() {
                    let stripe_sz = stripe_size_for_shift(desc.stripe_shift)
                        .ok_or_else(|| Ldv2Error::InvalidFormat("invalid stripe_shift".into()))?
                        as u64;
                    let tbl_len = (desc.frame_count as u64).checked_mul(4).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("stripe table byte length overflow".into())
                    })?;
                    if tbl_len > 0 {
                        let tbl_end =
                            desc.frame_table_off.checked_add(tbl_len).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("stripe table end offset overflow".into())
                            })?;
                        ranges.push(ByteRange::new(desc.frame_table_off, tbl_end));
                    }
                    let mut touched = std::collections::HashSet::<u64>::new();
                    for &r in row_indices {
                        let s = offs[r as usize];
                        let e = offs[r as usize + 1];
                        if s < e {
                            let first_st = s / stripe_sz;
                            let last_st = (e - 1) / stripe_sz;
                            for st in first_st..=last_st {
                                if touched.insert(st) {
                                    let st_off = st.checked_mul(stripe_sz).ok_or_else(|| {
                                        Ldv2Error::InvalidFormat("stripe offset overflow".into())
                                    })?;
                                    let st_end = st_off
                                        .checked_add(stripe_sz)
                                        .unwrap_or(desc.data_len)
                                        .min(desc.data_len);
                                    let rs =
                                        desc.data_off.checked_add(st_off).ok_or_else(|| {
                                            Ldv2Error::InvalidFormat(
                                                "stripe start offset overflow".into(),
                                            )
                                        })?;
                                    let re =
                                        desc.data_off.checked_add(st_end).ok_or_else(|| {
                                            Ldv2Error::InvalidFormat(
                                                "stripe end offset overflow".into(),
                                            )
                                        })?;
                                    ranges.push(ByteRange::new(rs, re));
                                }
                            }
                        }
                    }
                } else {
                    for &r in row_indices {
                        let s = desc.data_off.checked_add(offs[r as usize]).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("VARLEN start offset overflow".into())
                        })?;
                        let e =
                            desc.data_off
                                .checked_add(offs[r as usize + 1])
                                .ok_or_else(|| {
                                    Ldv2Error::InvalidFormat("VARLEN end offset overflow".into())
                                })?;
                        if s < e {
                            ranges.push(ByteRange::new(s, e));
                        }
                    }
                }
            } else if desc.has_stripe_crcs() {
                let region_end = desc
                    .region_off
                    .checked_add(desc.region_len)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("column region end overflow".into()))?;
                ranges.push(ByteRange::new(desc.region_off, region_end));
            } else if desc.encoding_id == ENC_VAR_TENSOR {
                let offs_raw = self.slice_range(desc.offsets_off, desc.offsets_len)?;
                self.verify_offsets_crc_once(idx, offs_raw, desc.offsets_crc32c, "VAR_TENSOR")?;
                let off_bytes = (num_rows as usize)
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(8))
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat("VAR_TENSOR offsets byte size overflow".into())
                    })?;
                if offs_raw.len() < off_bytes {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "VAR_TENSOR offsets_len {} < required {off_bytes}",
                        offs_raw.len()
                    )));
                }
                let sub_byte = is_sub_byte_dtype(desc.elem_dtype_id);
                let elem_w = primitive_byte_width(desc.elem_dtype_id).unwrap_or(0);
                let total_elems = if sub_byte {
                    desc.data_len.checked_mul(2).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("VAR_TENSOR sub-byte elem count overflow".into())
                    })?
                } else {
                    desc.data_len / (elem_w.max(1) as u64)
                };
                let offs = parse_u64_offsets(
                    &offs_raw[..off_bytes],
                    num_rows as usize,
                    Some(total_elems),
                )?;
                for &r in row_indices {
                    let e0 = offs[r as usize];
                    let e1 = offs[r as usize + 1];
                    if sub_byte && ((e0 & 1) != 0 || (e1 & 1) != 0) {
                        return Err(Ldv2Error::InvalidFormat(
                            "VAR_TENSOR sub-byte offset must be even".into(),
                        ));
                    }
                    let (b0, b1) = if sub_byte {
                        (e0 / 2, e1 / 2)
                    } else {
                        (
                            e0.checked_mul(elem_w as u64).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("VAR_TENSOR byte start overflow".into())
                            })?,
                            e1.checked_mul(elem_w as u64).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("VAR_TENSOR byte end overflow".into())
                            })?,
                        )
                    };
                    if b1 > desc.data_len {
                        return Err(Ldv2Error::InvalidFormat(
                            "VAR_TENSOR row span exceeds data_len".into(),
                        ));
                    }
                    if b0 < b1 {
                        let s = desc.data_off.checked_add(b0).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("VAR_TENSOR data start overflow".into())
                        })?;
                        let e = desc.data_off.checked_add(b1).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("VAR_TENSOR data end overflow".into())
                        })?;
                        ranges.push(ByteRange::new(s, e));
                    }
                }
            } else if desc.encoding_id == ENC_FIXED_WIDTH
                || desc.encoding_id == ENC_BLOB_REF
                || desc.encoding_id == ENC_VIDEO_SEGMENT
            {
                let shape = self.column_shape(desc);
                if desc.encoding_id == ENC_FIXED_WIDTH && desc.logical_type_id == TYPE_BOOL {
                    for &r in row_indices {
                        let byte_idx = (r as u64) >> 3;
                        if byte_idx >= desc.data_len {
                            return Err(Ldv2Error::InvalidFormat(
                                "BOOL row exceeds data_len".into(),
                            ));
                        }
                        let s = desc.data_off.checked_add(byte_idx).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("BOOL row offset overflow".into())
                        })?;
                        let e = s.checked_add(1).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("BOOL row end overflow".into())
                        })?;
                        ranges.push(ByteRange::new(s, e));
                    }
                } else {
                    let stride: u64 = match desc.encoding_id {
                        ENC_BLOB_REF => BLOB_REF_ROW_SIZE as u64,
                        ENC_VIDEO_SEGMENT => VIDEO_SEGMENT_ROW_SIZE as u64,
                        ENC_FIXED_WIDTH if desc.codec_id == CODEC_BITPACK => {
                            let dtype = if desc.logical_type_id == TYPE_FIXED_TENSOR {
                                desc.elem_dtype_id
                            } else {
                                desc.logical_type_id
                            };
                            let bp = BitpackParam::from_wire(desc.codec_param)?;
                            bp.validate_for_dtype(dtype, false)?;
                            let row_w = standalone_fixed_row_bytes(desc, &shape)?;
                            let ew = primitive_byte_width(dtype).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("invalid BITPACK dtype".into())
                            })?;
                            let elems_per_row = row_w / ew;
                            if elems_per_row < 8 {
                                return Err(Ldv2Error::InvalidFormat(
                                    "unframed BITPACK requires elems_per_row >= 8".into(),
                                ));
                            }
                            checked_bitpack_encoded_len_param(elems_per_row, bp).ok_or_else(
                                || Ldv2Error::InvalidFormat("BITPACK row stride overflow".into()),
                            )? as u64
                        }
                        _ => standalone_fixed_row_bytes(desc, &shape)? as u64,
                    };
                    for &r in row_indices {
                        let rel = (r as u64).checked_mul(stride).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("fixed row offset overflow".into())
                        })?;
                        let rel_end = rel.checked_add(stride).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("fixed row end overflow".into())
                        })?;
                        if rel_end > desc.data_len {
                            return Err(Ldv2Error::InvalidFormat(
                                "fixed row exceeds data_len".into(),
                            ));
                        }
                        let s = desc.data_off.checked_add(rel).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("fixed data_off overflow".into())
                        })?;
                        let e = desc.data_off.checked_add(rel_end).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("fixed data_end overflow".into())
                        })?;
                        ranges.push(ByteRange::new(s, e));
                    }
                }
            } else {
                let region_end = desc
                    .region_off
                    .checked_add(desc.region_len)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("column region end overflow".into()))?;
                ranges.push(ByteRange::new(desc.region_off, region_end));
            }
        }
        Ok(ranges)
    }

    /// Computes exact byte ranges required to decode the given file-local column indices
    /// (for Contract 3 §1.2 HTTP Range-Request column projection without full-chunk downloads).
    pub fn column_byte_ranges(
        &self,
        col_indices: &[usize],
    ) -> Ldv2Result<Vec<crate::ldv2::planner::ByteRange>> {
        let mut ranges = Vec::with_capacity(col_indices.len() * 2);
        let mut seen_groups = std::collections::HashSet::<u32>::new();
        for &idx in col_indices {
            let desc = self.columns.get(idx).ok_or_else(|| {
                Ldv2Error::InvalidArgument(format!("column index {idx} out of range"))
            })?;
            if desc.encoding_id == ENC_PACKED_GROUP_MEMBER {
                if seen_groups.insert(desc.group_id) {
                    if let Some(g) = self.groups.iter().find(|g| g.group_id == desc.group_id) {
                        if g.region_len > 0 {
                            ranges.push(crate::ldv2::planner::ByteRange::new(
                                g.region_off,
                                g.region_off + g.region_len,
                            ));
                        }
                    }
                }
                if desc.validity_len > 0 {
                    ranges.push(crate::ldv2::planner::ByteRange::new(
                        desc.validity_off,
                        desc.validity_off + desc.validity_len,
                    ));
                }
            } else if desc.region_len > 0 {
                ranges.push(crate::ldv2::planner::ByteRange::new(
                    desc.region_off,
                    desc.region_off + desc.region_len,
                ));
            }
        }
        Ok(ranges)
    }

    pub fn open_file(path: &Path, key_ring: Option<&KeyRing>) -> Ldv2Result<Self> {
        Self::open_file_with_options(path, key_ring, false)
    }

    pub fn open_file_with_options(
        path: &Path,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
    ) -> Ldv2Result<Self> {
        Self::open_file_with_advise(path, key_ring, require_encryption, false)
    }

    /// Opens an `.ld2` chunk with explicit page-cache advice:
    /// - `sequential == true`: `MADV_SEQUENTIAL` + `MADV_DONTNEED` on last `Drop` (ideal for full-shard streaming).
    /// - `sequential == false`: `MADV_RANDOM` (ideal for column-projected or point lookups).
    pub fn open_file_with_advise(
        path: &Path,
        key_ring: Option<&KeyRing>,
        require_encryption: bool,
        sequential: bool,
    ) -> Ldv2Result<Self> {
        #[cfg_attr(not(windows), allow(unused_mut))]
        let mut file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(Ldv2Error::InvalidFormat(format!(
                "LDV2 chunk path '{}' is not a regular file",
                path.display()
            )));
        }
        let min_len = (FILE_HEADER_SIZE + FILE_TRAILER_SIZE) as u64;
        if meta.len() < min_len {
            return Err(Ldv2Error::InvalidFormat(format!(
                "LDV2 chunk '{}' too small ({} bytes < {min_len})",
                path.display(),
                meta.len()
            )));
        }
        #[cfg(windows)]
        let backing = {
            use std::io::Read as _;
            let mut buf = Vec::with_capacity(meta.len() as usize);
            file.read_to_end(&mut buf)?;
            Backing::Owned(Bytes::from(buf))
        };
        #[cfg(not(windows))]
        let backing = {
            // SAFETY: LDV2 chunks are immutable write-once regular files verified above.
            let mmap = unsafe { Mmap::map(&file)? };
            #[cfg(unix)]
            let _ = mmap.advise(if sequential {
                memmap2::Advice::Sequential
            } else {
                memmap2::Advice::Random
            });
            Backing::Mmap(Arc::new(mmap))
        };
        let mut reader = Self::open_backing(
            backing,
            key_ring,
            DEFAULT_MAX_FRAME_UNCOMPRESSED_BYTES as usize,
            require_encryption,
        )?;
        reader.advise_dontneed_on_drop = sequential;
        Ok(reader)
    }

    #[cfg(feature = "python")]
    #[inline]
    pub(crate) fn backing_clone(&self) -> Backing {
        self.backing.clone()
    }

    #[cfg(feature = "python")]
    #[inline]
    pub(crate) fn raw_bytes(&self) -> &[u8] {
        self.backing.as_slice()
    }

    pub fn with_max_frame_alloc(mut self, max_bytes: usize) -> Self {
        self.max_frame_alloc = max_bytes;
        self
    }

    fn open_backing(
        backing: Backing,
        key_ring: Option<&KeyRing>,
        max_frame_alloc: usize,
        require_encryption: bool,
    ) -> Ldv2Result<Self> {
        let file_len = backing.total_len();
        if file_len < (FILE_HEADER_SIZE + FILE_TRAILER_SIZE) as u64 {
            return Err(Ldv2Error::InvalidFormat(format!(
                "file too small ({file_len} bytes)"
            )));
        }

        let header_bytes = backing.slice_range(0, FILE_HEADER_SIZE as u64)?;
        let header = FileHeader::from_le_bytes(header_bytes)?;
        let trailer_bytes = backing.slice_range(
            file_len - (FILE_TRAILER_SIZE as u64),
            FILE_TRAILER_SIZE as u64,
        )?;
        let trailer = FileTrailer::from_le_bytes(trailer_bytes)?;

        if header.is_encrypted() != trailer.has_auth_tag() {
            return Err(Ldv2Error::InvalidFormat(
                "FileHeader.ENCRYPTED does not match FileTrailer.HAS_FOOTER_AUTH_TAG".into(),
            ));
        }

        let tail_overhead = if trailer.has_auth_tag() {
            (FILE_TRAILER_SIZE + FOOTER_AUTH_TAG_SIZE) as u64
        } else {
            FILE_TRAILER_SIZE as u64
        };
        let footer_len = trailer.footer_len as u64;
        if footer_len < FOOTER_HEADER_SIZE as u64 {
            return Err(Ldv2Error::InvalidFormat(
                "footer_len smaller than FooterHeader (16 B)".into(),
            ));
        }
        let footer_off = file_len
            .checked_sub(tail_overhead)
            .and_then(|v| v.checked_sub(footer_len))
            .ok_or_else(|| Ldv2Error::InvalidFormat("footer_off underflow".into()))?;
        if footer_off < FILE_HEADER_SIZE as u64 {
            return Err(Ldv2Error::InvalidFormat(format!(
                "footer_off {footer_off} overlaps FileHeader"
            )));
        }
        let align = header.align();
        if footer_off % align != 0 {
            return Err(Ldv2Error::InvalidFormat(format!(
                "footer_off {footer_off} is not {align}-byte aligned"
            )));
        }

        let footer_slice = backing.slice_range(footer_off, footer_len)?;
        let computed_footer_crc = crc32c::crc32c(footer_slice);
        if computed_footer_crc != trailer.footer_crc32c {
            return Err(Ldv2Error::Corruption(format!(
                "Footer CRC32C mismatch: stored={:#010x}, computed={:#010x}",
                trailer.footer_crc32c, computed_footer_crc
            )));
        }

        // Verify FooterAuthTag in constant time BEFORE parsing any TLV byte!
        if require_encryption
            && (!header.is_encrypted() || !trailer.has_auth_tag() || header.key_id == 0)
        {
            return Err(Ldv2Error::Crypto(
                "require_encryption=true rejected unencrypted or unauthenticated .ld2 chunk".into(),
            ));
        }
        let (chunk_keys, footer_auth_or_blake3) = if header.is_encrypted() {
            let kr = key_ring.ok_or_else(|| {
                Ldv2Error::Crypto("encrypted chunk opened without KeyRing".into())
            })?;
            let dek = kr.get(header.key_id)?;
            let keys = ChunkKeys::derive(dek, header.chunk_uuid)?;
            let stored_tag =
                backing.slice_range(footer_off + footer_len, FOOTER_AUTH_TAG_SIZE as u64)?;
            keys.verify_footer_auth_tag(
                &header_bytes[0..60],
                footer_slice,
                trailer.footer_len,
                trailer.trailer_flags,
                stored_tag,
            )?;
            let tag_arr: [u8; 32] = stored_tag.try_into().unwrap();
            (Some(keys), tag_arr)
        } else {
            let hdr_arr: &[u8; FILE_HEADER_SIZE] = header_bytes.try_into().unwrap();
            let trl_arr: &[u8; FILE_TRAILER_SIZE] = trailer_bytes.try_into().unwrap();
            (
                None,
                compute_unencrypted_footer_blake3(hdr_arr, footer_slice, trl_arr),
            )
        };

        // Parse FooterHeader & strictly sorted TLVs
        let strict_v1_0 = header.is_strict_v1_0();
        let footer_header =
            FooterHeader::from_le_bytes_ver(&footer_slice[0..FOOTER_HEADER_SIZE], strict_v1_0)?;
        let mut pos = FOOTER_HEADER_SIZE;
        let mut last_tag: Option<u16> = None;

        let mut string_table_bytes: Option<&[u8]> = None;
        let mut shape_table = Vec::<u32>::new();
        let mut groups = Vec::<ColumnGroupDescriptor>::new();
        let mut columns = Vec::<ColumnDescriptor>::new();
        let mut pytree_spec = None;
        let mut sidecar_provenance = None;
        let mut sparse_row_map: Option<RoaringBitmap> = None;
        let mut user_metadata = Vec::new();
        let mut blob_ref_tables = None;

        for tlv_i in 0..footer_header.tlv_count {
            let rec_end = pos
                .checked_add(8)
                .ok_or_else(|| Ldv2Error::InvalidFormat("TLV offset overflow".into()))?;
            if rec_end > footer_slice.len() {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "truncated TlvRecordHeader at index {tlv_i}"
                )));
            }
            let hdr = TlvRecordHeader::from_le_bytes(&footer_slice[pos..rec_end])?;
            if let Some(prev) = last_tag {
                if hdr.tag <= prev {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "TLV tags not strictly ascending: {prev:#06x} -> {:#06x}",
                        hdr.tag
                    )));
                }
            }
            last_tag = Some(hdr.tag);

            let pay_start = rec_end;
            let pay_end = pay_start
                .checked_add(hdr.len as usize)
                .ok_or_else(|| Ldv2Error::InvalidFormat("TLV payload length overflow".into()))?;
            let aligned_end = align_up_usize(pay_end, 8)
                .ok_or_else(|| Ldv2Error::InvalidFormat("TLV align overflow".into()))?;
            if aligned_end > footer_slice.len() {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "TLV {:#06x} extends past Footer end",
                    hdr.tag
                )));
            }
            // Reject non-zero TLV padding bytes (Contract 1 §1.4)
            if footer_slice[pay_end..aligned_end].iter().any(|&b| b != 0) {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "non-zero alignment padding after TLV {:#06x}",
                    hdr.tag
                )));
            }
            let payload = &footer_slice[pay_start..pay_end];
            pos = aligned_end;

            match hdr.tag {
                TLV_STRING_TABLE => {
                    string_table_bytes = Some(payload);
                }
                TLV_SHAPE_TABLE => {
                    if !payload.len().is_multiple_of(4) {
                        return Err(Ldv2Error::InvalidFormat(
                            "SHAPE_TABLE byte length not divisible by 4".into(),
                        ));
                    }
                    shape_table = payload
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| u32::from_le_bytes(*c))
                        .collect();
                }
                TLV_GROUP_DESCRIPTORS => {
                    if !payload.len().is_multiple_of(COLUMN_GROUP_DESC_SIZE) {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "GROUP_DESCRIPTORS length not divisible by {COLUMN_GROUP_DESC_SIZE}"
                        )));
                    }
                    for chunk in payload.as_chunks::<COLUMN_GROUP_DESC_SIZE>().0 {
                        groups.push(ColumnGroupDescriptor::from_le_bytes_ver(
                            chunk,
                            strict_v1_0,
                        )?);
                    }
                }
                TLV_COLUMN_DESCRIPTORS => {
                    if !payload.len().is_multiple_of(COLUMN_DESC_SIZE) {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "COLUMN_DESCRIPTORS length not divisible by {COLUMN_DESC_SIZE}"
                        )));
                    }
                    for chunk in payload.as_chunks::<COLUMN_DESC_SIZE>().0 {
                        columns.push(ColumnDescriptor::from_le_bytes_ver(chunk, strict_v1_0)?);
                    }
                }
                TLV_PYTREE_SPEC => {
                    let s = std::str::from_utf8(payload).map_err(|_| {
                        Ldv2Error::InvalidFormat("invalid UTF-8 in PYTREE_SPEC".into())
                    })?;
                    pytree_spec = Some(s.to_string());
                }
                TLV_SIDECAR_PROVENANCE => {
                    sidecar_provenance =
                        Some(SidecarProvenance::from_le_bytes_ver(payload, strict_v1_0)?);
                }
                TLV_USER_METADATA => {
                    user_metadata = parse_user_metadata(payload)?;
                }
                TLV_BLOB_REF_TABLES => {
                    blob_ref_tables = Some(BlobRefTables::decode(payload)?);
                }
                TLV_SPARSE_ROW_MAP => {
                    let mut cur = std::io::Cursor::new(payload);
                    let bm = RoaringBitmap::deserialize_from(&mut cur).map_err(|e| {
                        Ldv2Error::InvalidFormat(format!(
                            "invalid SPARSE_ROW_MAP RoaringBitmap: {e}"
                        ))
                    })?;
                    if (cur.position() as usize) != payload.len() {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "trailing {} bytes in TLV 0x0009 SPARSE_ROW_MAP",
                            payload.len() - cur.position() as usize
                        )));
                    }
                    sparse_row_map = Some(bm);
                }
                unknown => {
                    if (hdr.flags & TLV_FLAG_REQUIRED) != 0 {
                        return Err(Ldv2Error::UnsupportedFeature(format!(
                            "unknown required TLV tag {unknown:#06x}"
                        )));
                    }
                }
            }
        }

        if pos != footer_slice.len() {
            return Err(Ldv2Error::InvalidFormat(format!(
                "trailing {} bytes after last TLV record in Footer",
                footer_slice.len() - pos
            )));
        }

        let string_table = string_table_bytes.ok_or_else(|| {
            Ldv2Error::InvalidFormat("missing required TLV 0x0001 STRING_TABLE".into())
        })?;
        if columns.is_empty() {
            return Err(Ldv2Error::InvalidFormat(
                "missing or empty TLV 0x0004 COLUMN_DESCRIPTORS".into(),
            ));
        }
        if header.file_kind == FILE_KIND_SIDECAR_CHUNK && sidecar_provenance.is_none() {
            return Err(Ldv2Error::InvalidFormat(
                "SIDECAR_CHUNK missing required TLV 0x0006 SIDECAR_PROVENANCE".into(),
            ));
        }
        let has_sparse_flag = (header.flags & FLAG_SPARSE_PATCH) != 0;
        if has_sparse_flag {
            if header.file_kind != FILE_KIND_SIDECAR_CHUNK {
                return Err(Ldv2Error::InvalidFormat(
                    "FLAG_SPARSE_PATCH requires FILE_KIND_SIDECAR_CHUNK".into(),
                ));
            }
            let Some(ref bm) = sparse_row_map else {
                return Err(Ldv2Error::InvalidFormat(
                    "FLAG_SPARSE_PATCH set but TLV 0x0009 SPARSE_ROW_MAP is missing".into(),
                ));
            };
            if bm.len() != header.num_rows as u64 {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "SPARSE_ROW_MAP cardinality {} != FileHeader.num_rows {}",
                    bm.len(),
                    header.num_rows
                )));
            }
            if let (Some(max_row), Some(ref prov)) = (bm.max(), &sidecar_provenance) {
                if max_row >= prov.base_num_rows {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "SPARSE_ROW_MAP max row {max_row} >= base_num_rows {}",
                        prov.base_num_rows
                    )));
                }
            }
            // Strip any legacy K-row ZoneMaps on sparse patches so readers never falsely prune
            // unpatched base rows using partial patch min/max bounds.
            for c in &mut columns {
                c.flags &= !(COL_FLAG_HAS_ZONE_MAP
                    | COL_FLAG_ZONE_HAS_NULLS
                    | COL_FLAG_ZONE_ALL_NULL
                    | COL_FLAG_ZONE_HAS_NAN);
            }
        } else if sparse_row_map.is_some() {
            return Err(Ldv2Error::InvalidFormat(
                "TLV 0x0009 SPARSE_ROW_MAP present without FLAG_SPARSE_PATCH".into(),
            ));
        }

        // Validate column_ids strictly ascending, per-slice UTF-8 names unique, shapes, groups, and regions!
        let mut column_names = Vec::with_capacity(columns.len());
        let mut name_to_index = HashMap::with_capacity(columns.len());
        let mut id_to_index = HashMap::with_capacity(columns.len());
        let mut prev_col_id: Option<u32> = None;
        let mut needs_blob_tables = false;
        let mut any_stripe_crcs = false;

        for (i, c) in columns.iter().enumerate() {
            if let Some(prev) = prev_col_id {
                if c.column_id <= prev {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "column_ids not strictly ascending: {prev} -> {}",
                        c.column_id
                    )));
                }
            }
            prev_col_id = Some(c.column_id);

            let ns = c.name_str_off as usize;
            let ne = ns
                .checked_add(c.name_str_len as usize)
                .ok_or_else(|| Ldv2Error::InvalidFormat("column name slice overflow".into()))?;
            if ne > string_table.len() {
                return Err(Ldv2Error::InvalidFormat(
                    "column name slice outside STRING_TABLE".into(),
                ));
            }
            let name = std::str::from_utf8(&string_table[ns..ne])
                .map_err(|_| {
                    Ldv2Error::InvalidFormat(format!(
                        "column {} name slice is not valid UTF-8",
                        c.column_id
                    ))
                })?
                .to_string();
            if name_to_index.contains_key(&name) {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "duplicate column name '{name}'"
                )));
            }
            name_to_index.insert(name.clone(), i);
            id_to_index.insert(c.column_id, i);
            column_names.push(name);

            if matches!(c.encoding_id, ENC_BLOB_REF | ENC_VIDEO_SEGMENT) {
                needs_blob_tables = true;
            }
            if c.is_encrypted() != header.is_encrypted() {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "column {} ENCRYPTED flag disagrees with FileHeader",
                    c.column_id
                )));
            }
            if c.has_stripe_crcs() {
                if c.encoding_id == ENC_PACKED_GROUP_MEMBER || c.is_encrypted() || c.data_len == 0 {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "column {} illegally sets HAS_STRIPE_CRCS",
                        c.column_id
                    )));
                }
                any_stripe_crcs = true;
            }

            // Validate shapes
            if c.shape_ndim > 0 {
                if c.shape_ndim > 8 || c.shape_off % 4 != 0 {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "column {} invalid shape_ndim/shape_off",
                        c.column_id
                    )));
                }
                let start = (c.shape_off as usize) / 4;
                let end = start + (c.shape_ndim as usize);
                if end > shape_table.len() {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "column {} shape outside SHAPE_TABLE",
                        c.column_id
                    )));
                }
                if c.logical_type_id == TYPE_FIXED_TENSOR {
                    if !is_valid_tensor_elem_dtype(c.elem_dtype_id) {
                        return Err(Ldv2Error::InvalidFormat(
                            "bad FIXED_TENSOR elem_dtype_id".into(),
                        ));
                    }
                    if shape_table[start..end].contains(&0) {
                        return Err(Ldv2Error::InvalidFormat(
                            "FIXED_TENSOR dimension must be > 0".into(),
                        ));
                    }
                } else if c.logical_type_id == TYPE_VAR_TENSOR
                    && !is_valid_tensor_elem_dtype(c.elem_dtype_id)
                {
                    return Err(Ldv2Error::InvalidFormat(
                        "bad VAR_TENSOR elem_dtype_id".into(),
                    ));
                }
            } else if matches!(c.logical_type_id, TYPE_FIXED_TENSOR | TYPE_VAR_TENSOR) {
                return Err(Ldv2Error::InvalidFormat(
                    "tensor column must have shape_ndim in 1..=8".into(),
                ));
            }

            if c.logical_type_id == TYPE_LIST
                && (c.list_depth == 0
                    || c.list_depth > 4
                    || !is_valid_list_elem_dtype(c.elem_dtype_id))
            {
                return Err(Ldv2Error::InvalidFormat(
                    "invalid LIST list_depth or elem_dtype_id".into(),
                ));
            }
        }

        if needs_blob_tables && blob_ref_tables.is_none() {
            return Err(Ldv2Error::InvalidFormat(
                "missing required TLV 0x0008 BLOB_REF_TABLES".into(),
            ));
        }

        // Validate ColumnGroups & member layouts
        let mut group_member_spans: Vec<Vec<(u64, u64)>> = vec![Vec::new(); groups.len()];
        for (gi, g) in groups.iter().enumerate() {
            if g.group_id != gi as u32 {
                return Err(Ldv2Error::InvalidFormat(
                    "ColumnGroup group_ids not contiguous 0..num_groups".into(),
                ));
            }
            if g.member_count == 0 || g.row_stride == 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "ColumnGroup must have member_count > 0 and row_stride > 0".into(),
                ));
            }
            if g.is_encrypted() != header.is_encrypted() {
                return Err(Ldv2Error::InvalidFormat(
                    "ColumnGroup ENCRYPTED flag disagrees with FileHeader".into(),
                ));
            }
            if g.has_stripe_crcs() {
                if g.is_encrypted() || g.codec_id != CODEC_NONE || g.data_len == 0 {
                    return Err(Ldv2Error::InvalidFormat(
                        "ColumnGroup illegally sets HAS_STRIPE_CRCS".into(),
                    ));
                }
                any_stripe_crcs = true;
            }
        }

        for c in &columns {
            validate_column_type_encoding_combo(c)?;
            if c.encoding_id == ENC_PACKED_GROUP_MEMBER {
                if c.is_nullable() {
                    return Err(Ldv2Error::InvalidFormat(
                        "PACKED_GROUP_MEMBER cannot be NULLABLE".into(),
                    ));
                }
                let gi = c.group_id as usize;
                if gi >= groups.len() {
                    return Err(Ldv2Error::InvalidFormat(
                        "PACKED_GROUP_MEMBER references out-of-range group_id".into(),
                    ));
                }
                let expected_w = expected_packed_member_width(c, &shape_table)?;
                if c.data_len != expected_w as u64 {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "PACKED_GROUP_MEMBER column {} data_len {} != expected {expected_w}",
                        c.column_id, c.data_len
                    )));
                }
                let start = c.group_field_off as u64;
                let end = start
                    .checked_add(c.data_len)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("group_field_off overflow".into()))?;
                if end > groups[gi].row_stride as u64 {
                    return Err(Ldv2Error::InvalidFormat(
                        "PACKED_GROUP_MEMBER span exceeds group row_stride".into(),
                    ));
                }
                group_member_spans[gi].push((start, end));
                if header.num_rows == 0 && c.has_zone_map() {
                    return Err(Ldv2Error::InvalidFormat(
                        "num_rows == 0 PACKED_GROUP_MEMBER must have HAS_ZONE_MAP == 0".into(),
                    ));
                }
            } else if c.group_id != u32::MAX {
                return Err(Ldv2Error::InvalidFormat(
                    "standalone column must have group_id == u32::MAX".into(),
                ));
            }
        }

        for (gi, spans) in group_member_spans.iter_mut().enumerate() {
            if spans.len() != groups[gi].member_count as usize {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "group {gi} member_count {} != actual {}",
                    groups[gi].member_count,
                    spans.len()
                )));
            }
            spans.sort_unstable();
            for w in spans.windows(2) {
                if w[0].1 > w[1].0 {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "group {gi} has overlapping member spans"
                    )));
                }
            }
        }

        // Verify FileHeader.FLAG_HAS_STRIPE_CRCS consistency
        let hdr_stripes = (header.flags & FLAG_HAS_STRIPE_CRCS) != 0;
        if hdr_stripes != any_stripe_crcs {
            return Err(Ldv2Error::InvalidFormat(
                "FileHeader.FLAG_HAS_STRIPE_CRCS inconsistent with descriptors".into(),
            ));
        }

        // Verify canonical schema_fingerprint matches FooterHeader!
        let fp_inputs: Vec<SchemaFingerprintInput<'_>> = columns
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let shape_dims: &[u32] = if d.shape_ndim > 0 {
                    let s = (d.shape_off as usize) / 4;
                    &shape_table[s..s + d.shape_ndim as usize]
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
                    name: &column_names[i],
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
        let computed_fp = compute_schema_fingerprint(&fp_inputs);
        if computed_fp != footer_header.schema_fingerprint {
            return Err(Ldv2Error::InvalidFormat(format!(
                "schema_fingerprint mismatch: footer={:#018x}, computed={:#018x}",
                footer_header.schema_fingerprint, computed_fp
            )));
        }

        // Validate region packing & pairwise non-overlap inside [64 .. footer_off)
        validate_all_regions(&header, footer_off, &groups, &columns, &shape_table)?;

        let verified_offsets_crc: Box<[AtomicBool]> = (0..columns.len())
            .map(|_| AtomicBool::new(false))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let verified_col_stripes: Box<[StripeVerifyState]> = columns
            .iter()
            .map(|c| StripeVerifyState::new(c.has_stripe_crcs(), c.stripe_shift, c.frame_count))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let verified_group_stripes: Box<[StripeVerifyState]> = groups
            .iter()
            .map(|g| StripeVerifyState::new(g.has_stripe_crcs(), g.stripe_shift, g.frame_count))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let fast_fixed_cache: Box<[OnceLock<Option<FastFixedLayout>>]> = (0..columns.len())
            .map(|_| OnceLock::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let fast_varlen_cache: Box<[OnceLock<Option<FastVarLenLayout>>]> = (0..columns.len())
            .map(|_| OnceLock::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let fast_list_binary_cache: Box<[OnceLock<Option<FastListBinaryLayout>>]> = (0..columns
            .len())
            .map(|_| OnceLock::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Ok(Self {
            backing,
            header,
            trailer,
            footer_off,
            footer_header,
            footer_auth_or_blake3,
            groups,
            columns,
            column_names,
            name_to_index,
            id_to_index,
            shape_table,
            pytree_spec,
            sidecar_provenance,
            sparse_row_map,
            user_metadata,
            blob_ref_tables,
            chunk_keys,
            max_frame_alloc,
            verified_offsets_crc,
            verified_col_stripes,
            verified_group_stripes,
            fast_fixed_cache,
            fast_varlen_cache,
            fast_list_binary_cache,
            advise_dontneed_on_drop: false,
        })
    }

    /// Verifies that this chunk's `chunk_uuid` and 256-bit `footer_auth_or_blake3` match the
    /// manifest `ChunkDirHeader` / `SidecarChunkDirHeader` Merkle anchor (M6 + D12).
    pub fn verify_manifest_identity(
        &self,
        expected_chunk_uuid: &[u8; 16],
        expected_footer_auth_or_blake3: &[u8; 32],
    ) -> Ldv2Result<()> {
        if &self.header.chunk_uuid != expected_chunk_uuid {
            return Err(Ldv2Error::Corruption(
                "chunk_uuid mismatch against LDPG manifest entry (possible chunk swap)".into(),
            ));
        }
        // Constant-time comparison of the 32-byte Merkle anchor / FooterAuthTag.
        if !bool::from(
            self.footer_auth_or_blake3
                .ct_eq(expected_footer_auth_or_blake3),
        ) {
            return Err(Ldv2Error::Corruption(
                "footer_auth_or_blake3 mismatch against LDPG manifest Merkle anchor".into(),
            ));
        }
        Ok(())
    }

    /// Returns `true` when every non-empty column and column-group data region in this chunk is
    /// covered end-to-end by AES-256-GCM, per-frame CRC32C, or per-stripe CRC32C (header/footer,
    /// validity bitmaps, offsets arrays, and frame tables are always verified by CRC32C/BLAKE3).
    pub fn is_payload_integrity_protected(&self) -> bool {
        self.groups
            .iter()
            .all(|g| g.data_len == 0 || g.is_encrypted() || g.is_framed() || g.has_stripe_crcs())
            && self.columns.iter().all(|c| {
                c.encoding_id == ENC_PACKED_GROUP_MEMBER
                    || c.data_len == 0
                    || c.is_encrypted()
                    || c.is_framed()
                    || c.has_stripe_crcs()
            })
    }

    #[inline]
    fn group_index_for_id(&self, group_id: u32) -> Ldv2Result<usize> {
        let idx = group_id as usize;
        if let Some(g) = self.groups.get(idx) {
            if g.group_id == group_id {
                return Ok(idx);
            }
        }
        self.groups
            .iter()
            .position(|g| g.group_id == group_id)
            .ok_or_else(|| Ldv2Error::InvalidFormat(format!("missing group_id {group_id}")))
    }

    pub fn file_bytes(&self) -> &[u8] {
        self.backing.as_slice()
    }

    /// Runs full verification (`deep = true` verifies every CRC32C, stripe CRC, AES-GCM frame,
    /// frame partition, `BOOL` `0/1`, UTF-8, and `VAR_TENSOR` constraint).
    pub fn verify(&self, deep: bool) -> Ldv2Result<()> {
        if self.header.num_rows == 0 || !deep {
            return Ok(());
        }
        // Verify all groups
        for gi in 0..self.groups.len() {
            self.decode_group_full(gi)?;
        }
        // Verify all columns (including standalone validity, offsets, frames, stripes, UTF-8, BOOL, VAR_TENSOR)
        for name in &self.column_names {
            self.read_column(name)?;
        }
        Ok(())
    }

    /// Reads an entire column by name.
    pub fn read_column(&self, name: &str) -> Ldv2Result<DecodedColumn> {
        let &idx = self
            .name_to_index
            .get(name)
            .ok_or_else(|| Ldv2Error::InvalidArgument(format!("column '{name}' not found")))?;
        self.read_column_by_index(idx)
    }

    /// Reads multiple columns in a single pass, decoding each referenced packed `ColumnGroup`
    /// at most once (zero-copy `Cow::Borrowed` for unframed unencrypted groups).
    pub fn read_columns(&self, names: &[&str]) -> Ldv2Result<Vec<DecodedColumn>> {
        let mut group_cache: HashMap<usize, Cow<'_, [u8]>> = HashMap::new();
        let mut out = Vec::with_capacity(names.len());
        let num_rows = self.header.num_rows as usize;

        #[cfg(unix)]
        if num_rows > 0 {
            let mmap_opt = match &self.backing {
                Backing::Mmap(m) => Some((m, m.len())),
                Backing::MmapSlice { mmap, len } => Some((mmap, (*len).min(mmap.len()))),
                _ => None,
            };
            if let Some((mmap, mmap_len)) = mmap_opt {
                // Issue non-blocking MADV_WILLNEED on ONLY the exact requested column/group
                // byte regions so Linux streams them with large NVMe readahead IOs instead of
                // 4 KiB MADV_RANDOM page faults, with zero unprojected-column read amplification.
                let mut advised_groups = vec![false; self.groups.len()];
                for &name in names {
                    if let Some(&idx) = self.name_to_index.get(name) {
                        let desc = &self.columns[idx];
                        let (off, len) = if desc.encoding_id == ENC_PACKED_GROUP_MEMBER {
                            if let Ok(gi) = self.group_index_for_id(desc.group_id) {
                                if gi < advised_groups.len() {
                                    if advised_groups[gi] {
                                        continue;
                                    }
                                    advised_groups[gi] = true;
                                }
                                let g = &self.groups[gi];
                                (
                                    usize::try_from(g.region_off).unwrap_or(usize::MAX),
                                    usize::try_from(g.region_len).unwrap_or(0),
                                )
                            } else {
                                (0, 0)
                            }
                        } else {
                            (
                                usize::try_from(desc.region_off).unwrap_or(usize::MAX),
                                usize::try_from(desc.region_len).unwrap_or(0),
                            )
                        };
                        if len >= 16 * 1024 && off.saturating_add(len) <= mmap_len {
                            let _ = mmap.advise_range(memmap2::Advice::WillNeed, off, len);
                        }
                    }
                }
            }
        }

        let mut indices = Vec::with_capacity(names.len());
        let mut seen_heavy_standalone: Vec<usize> = Vec::new();
        let mut touched_groups: Vec<usize> = Vec::new();
        for &name in names {
            let &idx = self
                .name_to_index
                .get(name)
                .ok_or_else(|| Ldv2Error::InvalidArgument(format!("column '{name}' not found")))?;
            let desc = &self.columns[idx];
            if num_rows > 0 {
                if desc.encoding_id == ENC_PACKED_GROUP_MEMBER {
                    let gi = self.group_index_for_id(desc.group_id)?;
                    if !touched_groups.contains(&gi) {
                        touched_groups.push(gi);
                    }
                } else if (desc.is_framed() || desc.is_encrypted())
                    && !seen_heavy_standalone.contains(&idx)
                {
                    seen_heavy_standalone.push(idx);
                }
            }
            indices.push(idx);
        }

        // Parallelize across standalone framed/encrypted columns using the shared work-stealing
        // Rayon pool when >= 3 distinct framed/encrypted columns are requested, avoiding extra
        // Rayon dispatch overhead when only 1-2 fast columns (like LZ4) are framed.
        if seen_heavy_standalone.len() >= 3 {
            for gi in touched_groups {
                let decoded = self.decode_group_cow(gi)?;
                group_cache.insert(gi, decoded);
            }
            return install_or_run_in_ldv2_pool(|| {
                indices
                    .par_iter()
                    .map(|&idx| {
                        let desc = &self.columns[idx];
                        if num_rows > 0 && desc.encoding_id == ENC_PACKED_GROUP_MEMBER {
                            let gi = self.group_index_for_id(desc.group_id)?;
                            let group_bytes = group_cache[&gi].as_ref();
                            self.extract_packed_member_full(idx, group_bytes)
                        } else {
                            self.read_column_by_index(idx)
                        }
                    })
                    .collect()
            });
        }

        for idx in indices {
            let desc = &self.columns[idx];
            if num_rows > 0 && desc.encoding_id == ENC_PACKED_GROUP_MEMBER {
                let gi = self.group_index_for_id(desc.group_id)?;
                let group_bytes = match group_cache.get(&gi) {
                    Some(b) => b.as_ref(),
                    None => {
                        let decoded = self.decode_group_cow(gi)?;
                        group_cache.insert(gi, decoded);
                        group_cache.get(&gi).unwrap().as_ref()
                    }
                };
                out.push(self.extract_packed_member_full(idx, group_bytes)?);
            } else {
                out.push(self.read_column_by_index(idx)?);
            }
        }
        Ok(out)
    }

    /// Attempts a true zero-copy read-only DLPack slice straight into `Backing::Mmap` or
    /// `Backing::SharedBytes` for non-nullable, unframed, uncompressed, unencrypted standalone
    /// `ENC_FIXED_WIDTH` columns (including `f32`, `u16`, `bf16`, `fp8_*`).
    /// Verifies stripe CRCs at most once per open reader via `verified_col_stripes`.
    /// Returns `Ok(None)` when a copy/decode fallback is required (compressed, encrypted,
    /// packed-group, nullable, `TYPE_BOOL`, or `Backing::Sparse`).
    #[cfg(any(feature = "python", test))]
    pub(crate) fn read_column_dlpack_slice(
        &self,
        name: &str,
    ) -> Ldv2Result<Option<ZeroCopyDlpackSlice>> {
        let &idx = self
            .name_to_index
            .get(name)
            .ok_or_else(|| Ldv2Error::InvalidArgument(format!("column '{name}' not found")))?;
        let desc = &self.columns[idx];
        if desc.is_nullable()
            || desc.is_framed()
            || desc.is_encrypted()
            || self.header.is_encrypted()
            || desc.encoding_id != ENC_FIXED_WIDTH
            || desc.codec_id != CODEC_NONE
            || matches!(self.backing, Backing::Sparse(_))
        {
            return Ok(None);
        }
        let dlpack_dtype_id = if desc.logical_type_id == TYPE_FIXED_TENSOR {
            if desc.elem_dtype_id == TYPE_BOOL {
                return Ok(None);
            }
            desc.elem_dtype_id
        } else {
            if desc.logical_type_id == TYPE_BOOL {
                return Ok(None);
            }
            desc.logical_type_id
        };
        if crate::ldv2::dlpack::ldv2_dtype_to_dlpack(dlpack_dtype_id).is_none() {
            return Ok(None);
        }
        let num_rows = self.header.num_rows as usize;
        let col_shape = self.column_shape(desc);
        let width = standalone_fixed_row_bytes(desc, &col_shape)?;
        let expected_len = num_rows
            .checked_mul(width)
            .ok_or_else(|| Ldv2Error::InvalidFormat("DLPack column byte length overflow".into()))?;
        if desc.data_len as usize != expected_len {
            return Ok(None);
        }
        let offset = usize::try_from(desc.data_off)
            .map_err(|_| Ldv2Error::InvalidFormat("column data_off exceeds usize".into()))?;
        let raw_bytes = self.backing.as_slice();
        if offset
            .checked_add(expected_len)
            .is_none_or(|e| e > raw_bytes.len())
        {
            return Ok(None);
        }
        let elem_align = crate::ldv2::dlpack::ldv2_dlpack_elem_align(dlpack_dtype_id).unwrap_or(1);
        if expected_len > 0 {
            let effective_addr = (raw_bytes.as_ptr() as usize)
                .checked_add(offset)
                .ok_or_else(|| Ldv2Error::InvalidFormat("DLPack address overflow".into()))?;
            if !effective_addr.is_multiple_of(elem_align) {
                return Ok(None);
            }
        }
        #[cfg(unix)]
        if expected_len >= 16 * 1024
            && !self.verified_col_stripes[idx]
                .all_verified
                .load(Ordering::Acquire)
        {
            match &self.backing {
                Backing::Mmap(mmap) => {
                    let _ = mmap.advise_range(memmap2::Advice::WillNeed, offset, expected_len);
                }
                Backing::MmapSlice { mmap, len }
                    if offset.saturating_add(expected_len) <= (*len).min(mmap.len()) =>
                {
                    let _ = mmap.advise_range(memmap2::Advice::WillNeed, offset, expected_len);
                }
                _ => {}
            }
        }
        let raw = &raw_bytes[offset..offset + expected_len];
        self.verify_col_stripes_once(idx, desc, raw)?;

        let mut shape = Vec::with_capacity(1 + col_shape.len());
        shape.push(
            i64::try_from(num_rows)
                .map_err(|_| Ldv2Error::InvalidFormat("num_rows exceeds i64::MAX".into()))?,
        );
        if desc.logical_type_id == TYPE_FIXED_TENSOR {
            for &d in &col_shape {
                shape.push(i64::from(d));
            }
        }
        Ok(Some(ZeroCopyDlpackSlice {
            backing: self.backing.clone(),
            offset,
            len: expected_len,
            logical_type_id: desc.logical_type_id,
            dlpack_dtype_id,
            shape,
        }))
    }

    #[cfg(unix)]
    fn advise_take_rows_with_tables(
        &self,
        col_indices: &[usize],
        row_indices: &[u32],
        precol_tables: &HashMap<usize, Vec<FrameDescriptor>>,
        pregroup_tables: &PreGroupFrameTables,
    ) {
        if row_indices.is_empty() || col_indices.is_empty() {
            return;
        }
        let (mmap, mmap_len) = match &self.backing {
            Backing::Mmap(m) => (m, m.len()),
            Backing::MmapSlice { mmap, len } => (mmap, (*len).min(mmap.len())),
            _ => return,
        };
        if mmap_len == 0 {
            return;
        }
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(col_indices.len() * 4);
        let mut advised_groups = vec![false; self.groups.len()];

        let push_clamped = |ranges: &mut Vec<(usize, usize)>, off: u64, len: u64| {
            if len == 0 {
                return;
            }
            let Ok(s) = usize::try_from(off) else { return };
            let Ok(l) = usize::try_from(len) else { return };
            let e = s.saturating_add(l).min(mmap_len);
            if s < e {
                if let Some(last) = ranges.last_mut() {
                    if s <= last.1.saturating_add(64 * 1024) && s >= last.0 {
                        if e > last.1 {
                            last.1 = e;
                        }
                        return;
                    }
                }
                ranges.push((s, e));
            }
        };

        let advise_frame_table = |ranges: &mut Vec<(usize, usize)>,
                                  data_off: u64,
                                  frames: &[FrameDescriptor],
                                  precomputed_row_frames: Option<&[usize]>| {
            if frames.is_empty() {
                return;
            }
            // When batch row count strongly exceeds frame count, virtually every frame is touched:
            // advise the contiguous compressed frame span directly in O(1) without redundant binary searches.
            if precomputed_row_frames.is_none()
                && frames.len() > 8
                && row_indices.len() >= frames.len().saturating_mul(4)
            {
                let first = &frames[0];
                let last = &frames[frames.len() - 1];
                let span_start = data_off.saturating_add(first.comp_off);
                let span_end = data_off
                    .saturating_add(last.comp_off)
                    .saturating_add(u64::from(last.comp_len));
                push_clamped(ranges, span_start, span_end.saturating_sub(span_start));
                return;
            }
            let mut seen = vec![false; frames.len()];
            let mut min_fi = usize::MAX;
            let mut max_fi = 0usize;
            let mut unique_count = 0usize;
            if let Some(rfs) = precomputed_row_frames {
                for &fi in rfs {
                    if !seen[fi] {
                        seen[fi] = true;
                        unique_count += 1;
                        if fi < min_fi {
                            min_fi = fi;
                        }
                        if fi > max_fi {
                            max_fi = fi;
                        }
                        let f = &frames[fi];
                        push_clamped(
                            ranges,
                            data_off.saturating_add(f.comp_off),
                            u64::from(f.comp_len),
                        );
                    }
                }
            } else {
                let mut last_fi = 0usize;
                let mut last_first = frames[0].first_row;
                let mut last_end = last_first.saturating_add(frames[0].row_count);
                for &r in row_indices {
                    let fi = if r >= last_first && r < last_end {
                        last_fi
                    } else if let Ok(idx) = find_frame_for_row(frames, r) {
                        let f = &frames[idx];
                        last_fi = idx;
                        last_first = f.first_row;
                        last_end = last_first.saturating_add(f.row_count);
                        idx
                    } else {
                        continue;
                    };
                    if !seen[fi] {
                        seen[fi] = true;
                        unique_count += 1;
                        if fi < min_fi {
                            min_fi = fi;
                        }
                        if fi > max_fi {
                            max_fi = fi;
                        }
                        let f = &frames[fi];
                        push_clamped(
                            ranges,
                            data_off.saturating_add(f.comp_off),
                            u64::from(f.comp_len),
                        );
                    }
                }
            }
            if unique_count > 8 && unique_count * 2 >= frames.len() && min_fi <= max_fi {
                let first = &frames[min_fi];
                let last = &frames[max_fi];
                let span_start = data_off.saturating_add(first.comp_off);
                let span_end = data_off
                    .saturating_add(last.comp_off)
                    .saturating_add(u64::from(last.comp_len));
                ranges.clear();
                push_clamped(ranges, span_start, span_end.saturating_sub(span_start));
            }
        };

        for &idx in col_indices {
            let desc = &self.columns[idx];
            if desc.encoding_id == ENC_PACKED_GROUP_MEMBER {
                let Ok(gi) = self.group_index_for_id(desc.group_id) else {
                    continue;
                };
                if gi < advised_groups.len() {
                    if advised_groups[gi] {
                        continue;
                    }
                    advised_groups[gi] = true;
                }
                let Some(g) = self.groups.get(gi) else {
                    continue;
                };
                if !g.is_framed() && g.data_len > 0 {
                    let stride = g.row_stride as usize;
                    if g.has_stripe_crcs() && g.stripe_shift == STRIPE_SHIFT_INLINE {
                        push_clamped(&mut ranges, g.data_off, g.data_len);
                    } else if g.has_stripe_crcs() {
                        if let Some(ss) = stripe_size_for_shift(g.stripe_shift) {
                            push_clamped(
                                &mut ranges,
                                g.frame_table_off,
                                u64::from(g.frame_count) * 4,
                            );
                            let data_len_usize = usize::try_from(g.data_len).unwrap_or(usize::MAX);
                            let total_stripes = data_len_usize.div_ceil(ss);
                            if row_indices.len().saturating_mul(2) >= total_stripes {
                                push_clamped(&mut ranges, g.data_off, g.data_len);
                            } else {
                                for &r in row_indices {
                                    let b0 = (r as usize).saturating_mul(stride);
                                    let b1 = b0.saturating_add(stride).min(data_len_usize);
                                    if b0 < b1 {
                                        let st0 = b0 / ss;
                                        let st1 = (b1 - 1) / ss;
                                        let s_off = st0.saturating_mul(ss);
                                        let s_end =
                                            (st1 + 1).saturating_mul(ss).min(data_len_usize);
                                        push_clamped(
                                            &mut ranges,
                                            g.data_off.saturating_add(s_off as u64),
                                            (s_end - s_off) as u64,
                                        );
                                    }
                                }
                            }
                        }
                    } else {
                        let mut i = 0;
                        while i < row_indices.len() {
                            let start_r = row_indices[i];
                            let mut prev_r = start_r;
                            let mut j = i + 1;
                            while j < row_indices.len() && row_indices[j] == prev_r + 1 {
                                prev_r = row_indices[j];
                                j += 1;
                            }
                            let b0 = (start_r as usize).saturating_mul(stride);
                            let run_len = (j - i).saturating_mul(stride);
                            push_clamped(
                                &mut ranges,
                                g.data_off.saturating_add(b0 as u64),
                                run_len as u64,
                            );
                            i = j;
                        }
                    }
                } else if g.is_framed() && g.frame_count > 0 {
                    if let Some((frames, rfs, _)) = pregroup_tables.get(&gi) {
                        advise_frame_table(&mut ranges, g.data_off, frames, Some(rfs));
                    } else if let Ok(frames) = self.read_group_frame_table(g) {
                        advise_frame_table(&mut ranges, g.data_off, &frames, None);
                    }
                }
                continue;
            }

            // Standalone column
            if desc.is_nullable() && desc.validity_len > 0 {
                push_clamped(&mut ranges, desc.validity_off, desc.validity_len);
            }
            if !desc.is_framed()
                && desc.encoding_id == ENC_FIXED_WIDTH
                && desc.codec_id == CODEC_NONE
            {
                if desc.data_len == 0 {
                    continue;
                }
                let shape = self.column_shape(desc);
                let is_scalar_bool = desc.logical_type_id == TYPE_BOOL;
                let width = if is_scalar_bool {
                    1usize
                } else {
                    match standalone_fixed_row_bytes(desc, &shape) {
                        Ok(w) => w,
                        Err(_) => continue,
                    }
                };
                if desc.has_stripe_crcs() && desc.stripe_shift == STRIPE_SHIFT_INLINE {
                    push_clamped(&mut ranges, desc.data_off, desc.data_len);
                } else if desc.has_stripe_crcs() {
                    if let Some(ss) = stripe_size_for_shift(desc.stripe_shift) {
                        push_clamped(
                            &mut ranges,
                            desc.frame_table_off,
                            u64::from(desc.frame_count) * 4,
                        );
                        let data_len_usize = usize::try_from(desc.data_len).unwrap_or(usize::MAX);
                        let total_stripes = data_len_usize.div_ceil(ss);
                        if row_indices.len().saturating_mul(2) >= total_stripes {
                            push_clamped(&mut ranges, desc.data_off, desc.data_len);
                        } else {
                            for &r in row_indices {
                                let (b0, b1) = if is_scalar_bool {
                                    let bi = (r as usize) >> 3;
                                    (bi, (bi + 1).min(data_len_usize))
                                } else {
                                    let s = (r as usize).saturating_mul(width);
                                    (s, s.saturating_add(width).min(data_len_usize))
                                };
                                if b0 < b1 {
                                    let st0 = b0 / ss;
                                    let st1 = (b1 - 1) / ss;
                                    let s_off = st0.saturating_mul(ss);
                                    let s_end = (st1 + 1).saturating_mul(ss).min(data_len_usize);
                                    push_clamped(
                                        &mut ranges,
                                        desc.data_off.saturating_add(s_off as u64),
                                        (s_end - s_off) as u64,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    let mut i = 0;
                    while i < row_indices.len() {
                        let start_r = row_indices[i];
                        let mut prev_r = start_r;
                        let mut j = i + 1;
                        while j < row_indices.len() && row_indices[j] == prev_r + 1 {
                            prev_r = row_indices[j];
                            j += 1;
                        }
                        let count = j - i;
                        let (b0, blen) = if is_scalar_bool {
                            (
                                (start_r as usize) >> 3,
                                ((prev_r as usize) >> 3) - ((start_r as usize) >> 3) + 1,
                            )
                        } else {
                            ((start_r as usize).saturating_mul(width), count.saturating_mul(width))
                        };
                        push_clamped(
                            &mut ranges,
                            desc.data_off.saturating_add(b0 as u64),
                            blen as u64,
                        );
                        i = j;
                    }
                }
            } else if desc.is_framed() && desc.frame_count > 0 {
                if let Some(frames) = precol_tables.get(&idx) {
                    advise_frame_table(&mut ranges, desc.data_off, frames, None);
                } else if let Ok(frames) = self.read_column_frame_table(desc) {
                    advise_frame_table(&mut ranges, desc.data_off, &frames, None);
                }
            } else if !desc.is_framed() && desc.offsets_len > 0 {
                push_clamped(&mut ranges, desc.offsets_off, desc.offsets_len);
                if desc.has_stripe_crcs() && desc.stripe_shift == STRIPE_SHIFT_INLINE {
                    push_clamped(&mut ranges, desc.data_off, desc.data_len);
                } else {
                    if desc.has_stripe_crcs() && desc.frame_count > 0 {
                        push_clamped(
                            &mut ranges,
                            desc.frame_table_off,
                            u64::from(desc.frame_count) * 4,
                        );
                    }
                    if desc.data_len > 0
                        && row_indices.len() >= 16
                        && desc.data_len <= 8 * 1024 * 1024
                    {
                        push_clamped(&mut ranges, desc.data_off, desc.data_len);
                    }
                }
            }
        }

        if ranges.is_empty() {
            return;
        }
        ranges.sort_unstable_by_key(|&(s, _)| s);
        const COALESCE_GAP: usize = 64 * 1024;
        let mut cur_s = ranges[0].0;
        let mut cur_e = ranges[0].1;
        for &(s, e) in &ranges[1..] {
            if s <= cur_e.saturating_add(COALESCE_GAP) {
                cur_e = cur_e.max(e);
            } else {
                if cur_e > cur_s {
                    let _ = mmap.advise_range(memmap2::Advice::WillNeed, cur_s, cur_e - cur_s);
                }
                cur_s = s;
                cur_e = e;
            }
        }
        if cur_e > cur_s {
            let _ = mmap.advise_range(memmap2::Advice::WillNeed, cur_s, cur_e - cur_s);
        }
    }

    #[cfg(not(unix))]
    fn advise_take_rows_with_tables(
        &self,
        _col_indices: &[usize],
        _row_indices: &[u32],
        _precol_tables: &HashMap<usize, Vec<FrameDescriptor>>,
        _pregroup_tables: &HashMap<usize, (Vec<FrameDescriptor>, Vec<usize>, Vec<usize>)>,
    ) {
    }

    /// Reads specific row indices across multiple columns in a single pass, decoding each
    /// touched framed packed `ColumnGroup` frame at most once across all requested columns and
    /// parallelizing multi-column / multi-frame decoding across the LDV2 Rayon pool.
    pub fn take_columns_rows(
        &self,
        names: &[&str],
        row_indices: &[u32],
    ) -> Ldv2Result<Vec<DecodedColumn>> {
        for &r in row_indices {
            if r >= self.header.num_rows {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "row index {r} >= num_rows {}",
                    self.header.num_rows
                )));
            }
        }
        let mut col_indices = Vec::with_capacity(names.len());
        for &name in names {
            let &idx = self
                .name_to_index
                .get(name)
                .ok_or_else(|| Ldv2Error::InvalidArgument(format!("column '{name}' not found")))?;
            col_indices.push(idx);
        }

        if row_indices.is_empty() {
            let mut out = Vec::with_capacity(names.len());
            for (&name, &idx) in names.iter().zip(col_indices.iter()) {
                let desc = &self.columns[idx];
                let shape = self.column_shape(desc);
                out.push(DecodedColumn {
                    column_id: desc.column_id,
                    name: name.to_string(),
                    logical_type_id: desc.logical_type_id,
                    elem_dtype_id: desc.elem_dtype_id,
                    num_rows: 0,
                    validity: if desc.is_nullable() {
                        Some(Vec::new())
                    } else {
                        None
                    },
                    values: empty_decoded_values(desc, shape),
                });
            }
            return Ok(out);
        }

        let n_cols = col_indices.len();
        let n_rows = row_indices.len();

        struct PackedMemberPlan {
            out_pos: usize,
            col_idx: usize,
            spec: PackedMemberSpec,
        }
        struct FramedGroupBatch {
            gi: usize,
            frames: Vec<FrameDescriptor>,
            needed: Vec<usize>,
            row_frames: Vec<usize>,
            members: Vec<PackedMemberPlan>,
        }

        // Pre-read frame tables for framed standalone columns and touched framed ColumnGroups
        // ONCE so we never compute frame-table CRC32C + parse twice across advise and decode.
        // Frame tables are tiny (~24 B/frame), so reading them sequentially avoids a redundant
        // Rayon pool wakeup and lets us issue MADV_WILLNEED BEFORE frame decompression starts.
        let mut precol_tables: HashMap<usize, Vec<FrameDescriptor>> = HashMap::new();
        let mut standalone_positions: Vec<usize> = Vec::new();
        let mut unframed_packed_positions: Vec<usize> = Vec::new();
        let mut framed_group_batches: Vec<FramedGroupBatch> = Vec::new();
        let mut group_batch_idx: HashMap<usize, usize> = HashMap::new();
        let mut pregroup_tables: PreGroupFrameTables = HashMap::new();

        for (pos, &idx) in col_indices.iter().enumerate() {
            let desc = &self.columns[idx];
            if desc.encoding_id == ENC_PACKED_GROUP_MEMBER {
                let gi = self.group_index_for_id(desc.group_id)?;
                let g = self.groups.get(gi).ok_or_else(|| {
                    Ldv2Error::InvalidFormat(format!("group index {gi} out of bounds"))
                })?;
                if g.is_framed() {
                    let b_idx = if let Some(&existing) = group_batch_idx.get(&gi) {
                        existing
                    } else {
                        let frames = self.read_group_frame_table(g)?;
                        let (needed, row_frames) =
                            collect_unique_frames_fast(&frames, row_indices)?;
                        pregroup_tables.insert(gi, (frames.clone(), needed.clone(), Vec::new()));
                        let new_idx = framed_group_batches.len();
                        framed_group_batches.push(FramedGroupBatch {
                            gi,
                            frames,
                            needed,
                            row_frames,
                            members: Vec::new(),
                        });
                        group_batch_idx.insert(gi, new_idx);
                        new_idx
                    };
                    framed_group_batches[b_idx].members.push(PackedMemberPlan {
                        out_pos: pos,
                        col_idx: idx,
                        spec: PackedMemberSpec {
                            stride: g.row_stride as usize,
                            field_off: desc.group_field_off as usize,
                            width: desc.data_len as usize,
                            is_bool: desc.logical_type_id == TYPE_BOOL
                                || (desc.logical_type_id == TYPE_FIXED_TENSOR
                                    && desc.elem_dtype_id == TYPE_BOOL),
                        },
                    });
                } else {
                    unframed_packed_positions.push(pos);
                }
            } else {
                if desc.is_framed() {
                    precol_tables.insert(idx, self.read_column_frame_table(desc)?);
                }
                standalone_positions.push(pos);
            }
        }

        // Issue coalesced MADV_WILLNEED BEFORE decompressing any frames so kernel readahead
        // overlaps with frame-table processing and decode startup.
        self.advise_take_rows_with_tables(
            &col_indices,
            row_indices,
            &precol_tables,
            &pregroup_tables,
        );
        drop(pregroup_tables);

        let mut slots: Vec<Option<DecodedColumn>> = (0..n_cols).map(|_| None).collect();

        // Phase 1: Frame-major L2-resident parallel decode + gather for framed packed
        // ColumnGroups. Each touched frame is decoded into a thread-local reusable scratch
        // buffer and immediately gathered across all requested members while hot in L2 cache.
        for batch in &framed_group_batches {
            let g = &self.groups[batch.gi];
            let member_cols = self.gather_framed_group_members(
                g,
                &batch.frames,
                &batch.needed,
                &batch.row_frames,
                row_indices,
                &batch.members,
                |m| &m.spec,
            )?;
            for (m, data) in batch.members.iter().zip(member_cols) {
                let name = names[m.out_pos];
                let desc = &self.columns[m.col_idx];
                let shape = self.column_shape(desc);
                slots[m.out_pos] = Some(DecodedColumn {
                    column_id: desc.column_id,
                    name: name.to_string(),
                    logical_type_id: desc.logical_type_id,
                    elem_dtype_id: desc.elem_dtype_id,
                    num_rows: n_rows,
                    validity: None,
                    values: DecodedValues::Fixed {
                        row_byte_width: m.spec.width,
                        shape,
                        data,
                    },
                });
            }
        }

        // Phase 2: Unframed packed-group members (direct slice/striped gather).
        for &pos in &unframed_packed_positions {
            let name = names[pos];
            let idx = col_indices[pos];
            slots[pos] = Some(self.take_packed_group_member_rows_unframed(
                name,
                &self.columns[idx],
                row_indices,
            )?);
        }

        // Phase 3: Standalone columns (parallelized across columns when >= 2 standalone columns
        // are decoding independently, with frame-level parallelism when only 1 standalone column).
        let standalone_count = standalone_positions.len();
        let parallel_cols =
            standalone_count >= 2 && (standalone_count >= 4 || standalone_count * n_rows >= 2048);

        if parallel_cols {
            let decoded_standalone: Ldv2Result<Vec<(usize, DecodedColumn)>> =
                install_or_run_in_ldv2_pool(|| {
                    standalone_positions
                        .par_iter()
                        .map(|&pos| {
                            let name = names[pos];
                            let idx = col_indices[pos];
                            let col = self.take_column_rows_resolved(
                                name,
                                idx,
                                row_indices,
                                false,
                                false,
                                precol_tables.get(&idx).map(|v| v.as_slice()),
                            )?;
                            Ok((pos, col))
                        })
                        .collect()
                });
            for (pos, col) in decoded_standalone? {
                slots[pos] = Some(col);
            }
        } else {
            for &pos in &standalone_positions {
                let name = names[pos];
                let idx = col_indices[pos];
                slots[pos] = Some(self.take_column_rows_resolved(
                    name,
                    idx,
                    row_indices,
                    false,
                    true,
                    precol_tables.get(&idx).map(|v| v.as_slice()),
                )?);
            }
        }

        Ok(slots.into_iter().flatten().collect())
    }

    fn take_packed_group_member_rows_unframed(
        &self,
        name: &str,
        desc: &ColumnDescriptor,
        row_indices: &[u32],
    ) -> Ldv2Result<DecodedColumn> {
        let gi = self.group_index_for_id(desc.group_id)?;
        let g = self.groups.get(gi).ok_or_else(|| {
            Ldv2Error::InvalidFormat(format!("group index {gi} out of bounds"))
        })?;
        let stride = g.row_stride as usize;
        let field_off = desc.group_field_off as usize;
        let width = desc.data_len as usize;
        let shape = self.column_shape(desc);
        let is_bool = desc.logical_type_id == TYPE_BOOL
            || (desc.logical_type_id == TYPE_FIXED_TENSOR && desc.elem_dtype_id == TYPE_BOOL);

        let buf = match self.slice_range(g.data_off, g.data_len) {
            Ok(raw) => gather_unframed_fixed_runs(
                raw,
                row_indices,
                stride,
                field_off,
                width,
                is_bool,
                "packed group",
                |base, end| self.verify_group_stripes_for_range(gi, g, raw, base, end),
            )?,
            Err(_) if matches!(self.backing, Backing::Sparse(_)) => {
                let buf_cap = row_indices.len().checked_mul(width).ok_or_else(|| {
                    Ldv2Error::InvalidFormat("output buffer size overflow".into())
                })?;
                let mut buf = Vec::with_capacity(buf_cap);
                for &r in row_indices {
                    let rel_off = (r as u64)
                        .checked_mul(stride as u64)
                        .and_then(|v| v.checked_add(field_off as u64))
                        .ok_or_else(|| {
                            Ldv2Error::InvalidFormat("packed group field offset overflow".into())
                        })?;
                    let rel_end = rel_off.checked_add(width as u64).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("packed group row end overflow".into())
                    })?;
                    if rel_end > g.data_len {
                        return Err(Ldv2Error::InvalidFormat(
                            "packed group row exceeds data_len".into(),
                        ));
                    }
                    self.verify_sparse_group_stripes_for_range(gi, g, rel_off, rel_end)?;
                    let row_off = g.data_off.checked_add(rel_off).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("packed group abs offset overflow".into())
                    })?;
                    let slice = self.slice_range(row_off, width as u64)?;
                    if is_bool {
                        validate_bool_bytes(slice)?;
                    }
                    buf.extend_from_slice(slice);
                }
                buf
            }
            Err(err) => return Err(err),
        };
        Ok(DecodedColumn {
            column_id: desc.column_id,
            name: name.to_string(),
            logical_type_id: desc.logical_type_id,
            elem_dtype_id: desc.elem_dtype_id,
            num_rows: row_indices.len(),
            validity: None,
            values: DecodedValues::Fixed {
                row_byte_width: width,
                shape,
                data: buf,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_framed_group_members<T, F>(
        &self,
        g: &ColumnGroupDescriptor,
        frames: &[FrameDescriptor],
        needed: &[usize],
        row_frames: &[usize],
        row_indices: &[u32],
        items: &[T],
        get_spec: F,
    ) -> Ldv2Result<Vec<Vec<u8>>>
    where
        T: Sync,
        F: Fn(&T) -> &PackedMemberSpec + Sync,
    {
        let n_members = items.len();
        let n_rows = row_indices.len();
        let n_frames = frames.len();
        let total_comp_bytes: u64 = needed.iter().map(|&fi| frames[fi].comp_len as u64).sum();

        #[derive(Clone, Copy)]
        struct GatherEntry {
            row_pos: u32,
            m_idx: u32,
            local_r: u32,
        }

        // Build compact per-frame CSR of (row_pos, member_idx, local_row) entries in
        // O(n_rows * n_members). Both the parallel gather pass and the scatter pass traverse
        // `entries[start..end]` in identical order, restoring exact `row_indices` output order
        // even for arbitrary shuffled/interleaved frames.
        let mut frame_counts = vec![0usize; n_frames];
        for &fi in row_frames {
            frame_counts[fi] += 1;
        }
        let mut frame_offsets = vec![0usize; n_frames + 1];
        for fi in 0..n_frames {
            frame_offsets[fi + 1] = frame_offsets[fi] + frame_counts[fi] * n_members;
        }
        let mut write_off = frame_offsets[..n_frames].to_vec();
        let mut entries = Vec::with_capacity(n_rows * n_members);
        entries.resize(
            n_rows * n_members,
            GatherEntry {
                row_pos: 0,
                m_idx: 0,
                local_r: 0,
            },
        );
        for (row_pos, &fi) in row_frames.iter().enumerate() {
            let local_r = row_indices[row_pos] - frames[fi].first_row;
            let base = write_off[fi];
            for m_idx in 0..n_members {
                entries[base + m_idx] = GatherEntry {
                    row_pos: row_pos as u32,
                    m_idx: m_idx as u32,
                    local_r,
                };
            }
            write_off[fi] = base + n_members;
        }

        let use_parallel = needed.len() >= 2 && total_comp_bytes >= 32 * 1024;
        let decode_and_pack = |scratch: &mut Vec<u8>, fi: usize| -> Ldv2Result<Vec<u8>> {
            let expected = (frames[fi].row_count as usize).saturating_mul(g.row_stride as usize);
            if expected > self.max_frame_alloc {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "frame uncomp_len {expected} exceeds MAX_READER_FRAME_ALLOC ({})",
                    self.max_frame_alloc
                )));
            }
            scratch.resize(expected, 0);
            self.decode_group_frame_into(g, fi, &frames[fi], scratch)?;
            let start = frame_offsets[fi];
            let end = frame_offsets[fi + 1];
            let frame_out_bytes: usize = entries[start..end]
                .iter()
                .map(|e| get_spec(&items[e.m_idx as usize]).width)
                .sum();
            let mut packed = Vec::with_capacity(frame_out_bytes);
            for e in &entries[start..end] {
                let spec = get_spec(&items[e.m_idx as usize]);
                let src = (e.local_r as usize) * spec.stride + spec.field_off;
                let slice = &scratch[src..src + spec.width];
                if spec.is_bool {
                    validate_bool_bytes(slice)?;
                }
                packed.extend_from_slice(slice);
            }
            Ok(packed)
        };

        let per_frame: Ldv2Result<Vec<Vec<u8>>> = if use_parallel {
            install_or_run_in_ldv2_pool(|| {
                needed
                    .par_iter()
                    .map_init(Vec::new, |scratch, &fi| decode_and_pack(scratch, fi))
                    .collect()
            })
        } else {
            let mut scratch = Vec::new();
            needed
                .iter()
                .map(|&fi| decode_and_pack(&mut scratch, fi))
                .collect()
        };
        let per_frame = per_frame?;

        let mut out: Vec<Vec<u8>> = items
            .iter()
            .map(|item| vec![0u8; n_rows.saturating_mul(get_spec(item).width)])
            .collect();
        for (&fi, packed) in needed.iter().zip(per_frame.iter()) {
            let start = frame_offsets[fi];
            let end = frame_offsets[fi + 1];
            let mut off = 0usize;
            for e in &entries[start..end] {
                let w = get_spec(&items[e.m_idx as usize]).width;
                let dst_off = (e.row_pos as usize) * w;
                out[e.m_idx as usize][dst_off..dst_off + w]
                    .copy_from_slice(&packed[off..off + w]);
                off += w;
            }
        }
        Ok(out)
    }

    /// Returns the total element count across all rows of a non-nullable column without
    /// touching or decompressing the column's payload (reads only footer/offsets).
    /// Returns `Ok(None)` when a fast metadata/offsets count is not applicable (e.g. framed
    /// variable-length or nullable columns), signaling callers to use the standard read path.
    pub fn column_total_elements(&self, name: &str) -> Ldv2Result<Option<u64>> {
        let &idx = self
            .name_to_index
            .get(name)
            .ok_or_else(|| Ldv2Error::InvalidArgument(format!("column '{name}' not found")))?;
        let desc = &self.columns[idx];
        let num_rows = self.header.num_rows as usize;
        if num_rows == 0 {
            return Ok(Some(0));
        }
        if desc.is_nullable() {
            return Ok(None);
        }
        if matches!(desc.encoding_id, ENC_FIXED_WIDTH | ENC_PACKED_GROUP_MEMBER) {
            let elems_per_row: u64 = if desc.logical_type_id == TYPE_FIXED_TENSOR {
                self.column_shape(desc)
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat("FIXED_TENSOR shape product overflow".into())
                    })?
            } else {
                1
            };
            return Ok(Some((num_rows as u64).saturating_mul(elems_per_row)));
        }
        if !desc.is_framed()
            && (desc.encoding_id == ENC_VAR_TENSOR
                || (desc.encoding_id == ENC_LIST_VARLEN
                    && desc.list_depth == 1
                    && !matches!(desc.elem_dtype_id, TYPE_UTF8 | TYPE_BINARY)))
        {
            let offs_raw = self.slice_range(desc.offsets_off, desc.offsets_len)?;
            self.verify_offsets_crc_once(idx, offs_raw, desc.offsets_crc32c, "ELEM_COUNT")?;
            let off_bytes = (num_rows + 1) * 8;
            if offs_raw.len() < off_bytes {
                return Err(Ldv2Error::InvalidFormat(
                    "column offsets table truncated".into(),
                ));
            }
            let first = u64::from_le_bytes(offs_raw[0..8].try_into().unwrap());
            if first != 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "column offsets table must start at 0".into(),
                ));
            }
            let total = u64::from_le_bytes(
                offs_raw[num_rows * 8..(num_rows + 1) * 8]
                    .try_into()
                    .unwrap(),
            );
            return Ok(Some(total));
        }
        Ok(None)
    }

    /// Returns the total element count across `row_indices` of a non-nullable column without
    /// touching or decompressing the column's payload (reads only footer/offsets).
    pub fn column_rows_elements(
        &self,
        name: &str,
        row_indices: &[usize],
    ) -> Ldv2Result<Option<u64>> {
        let &idx = self
            .name_to_index
            .get(name)
            .ok_or_else(|| Ldv2Error::InvalidArgument(format!("column '{name}' not found")))?;
        let desc = &self.columns[idx];
        let num_rows = self.header.num_rows as usize;
        for &r in row_indices {
            if r >= num_rows {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "row index {r} >= num_rows {num_rows}"
                )));
            }
        }
        if row_indices.is_empty() {
            return Ok(Some(0));
        }
        if desc.is_nullable() {
            return Ok(None);
        }
        if matches!(desc.encoding_id, ENC_FIXED_WIDTH | ENC_PACKED_GROUP_MEMBER) {
            let elems_per_row: u64 = if desc.logical_type_id == TYPE_FIXED_TENSOR {
                self.column_shape(desc)
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat("FIXED_TENSOR shape product overflow".into())
                    })?
            } else {
                1
            };
            return Ok(Some(
                (row_indices.len() as u64).saturating_mul(elems_per_row),
            ));
        }
        if !desc.is_framed()
            && (desc.encoding_id == ENC_VAR_TENSOR
                || (desc.encoding_id == ENC_LIST_VARLEN
                    && desc.list_depth == 1
                    && !matches!(desc.elem_dtype_id, TYPE_UTF8 | TYPE_BINARY)))
        {
            let offs_raw = self.slice_range(desc.offsets_off, desc.offsets_len)?;
            self.verify_offsets_crc_once(idx, offs_raw, desc.offsets_crc32c, "ELEM_COUNT")?;
            let off_bytes = (num_rows + 1) * 8;
            if offs_raw.len() < off_bytes {
                return Err(Ldv2Error::InvalidFormat(
                    "column offsets table truncated".into(),
                ));
            }
            let mut total = 0u64;
            for &r in row_indices {
                let s = u64::from_le_bytes(offs_raw[r * 8..(r + 1) * 8].try_into().unwrap());
                let e = u64::from_le_bytes(offs_raw[(r + 1) * 8..(r + 2) * 8].try_into().unwrap());
                if e < s {
                    return Err(Ldv2Error::InvalidFormat(
                        "non-monotonic column offsets".into(),
                    ));
                }
                total = total.saturating_add(e - s);
            }
            return Ok(Some(total));
        }
        Ok(None)
    }

    fn extract_packed_member_full(
        &self,
        idx: usize,
        group_bytes: &[u8],
    ) -> Ldv2Result<DecodedColumn> {
        let desc = &self.columns[idx];
        let name = self.column_names[idx].clone();
        let num_rows = self.header.num_rows as usize;
        let shape = self.column_shape(desc);
        let gi = self.group_index_for_id(desc.group_id)?;
        let g = self
            .groups
            .get(gi)
            .ok_or_else(|| Ldv2Error::InvalidFormat(format!("group index {gi} out of bounds")))?;
        let stride = g.row_stride as usize;
        let field_off = desc.group_field_off as usize;
        let width = desc.data_len as usize;
        let is_bool = desc.logical_type_id == TYPE_BOOL
            || (desc.logical_type_id == TYPE_FIXED_TENSOR && desc.elem_dtype_id == TYPE_BOOL);
        let out_cap = num_rows
            .checked_mul(width)
            .ok_or_else(|| Ldv2Error::InvalidFormat("packed member output overflow".into()))?;
        let mut out = Vec::with_capacity(out_cap);
        for r in 0..num_rows {
            let slice = &group_bytes[r * stride + field_off..r * stride + field_off + width];
            if is_bool {
                validate_bool_bytes(slice)?;
            }
            out.extend_from_slice(slice);
        }
        Ok(DecodedColumn {
            column_id: desc.column_id,
            name,
            logical_type_id: desc.logical_type_id,
            elem_dtype_id: desc.elem_dtype_id,
            num_rows,
            validity: None,
            values: DecodedValues::Fixed {
                row_byte_width: width,
                shape,
                data: out,
            },
        })
    }

    /// Reads an entire column by descriptor index.
    pub fn read_column_by_index(&self, idx: usize) -> Ldv2Result<DecodedColumn> {
        let desc = &self.columns[idx];
        let name = self.column_names[idx].clone();
        let num_rows = self.header.num_rows as usize;
        let shape = self.column_shape(desc);

        if num_rows == 0 {
            let validity = if desc.is_nullable() {
                Some(Vec::new())
            } else {
                None
            };
            let values = empty_decoded_values(desc, shape);
            return Ok(DecodedColumn {
                column_id: desc.column_id,
                name,
                logical_type_id: desc.logical_type_id,
                elem_dtype_id: desc.elem_dtype_id,
                num_rows: 0,
                validity,
                values,
            });
        }

        // Packed group member
        if desc.encoding_id == ENC_PACKED_GROUP_MEMBER {
            let gi = self.group_index_for_id(desc.group_id)?;
            let group_bytes = self.decode_group_cow(gi)?;
            return self.extract_packed_member_full(idx, group_bytes.as_ref());
        }

        // Standalone column: decode validity bitmap first (if nullable)
        let validity = if desc.is_nullable() {
            let bm = self.read_validity_bitmap(desc)?;
            Some(unpack_bitmap_to_u8(&bm, num_rows))
        } else {
            None
        };

        let values = if desc.is_framed() {
            self.decode_framed_column_full(desc, &shape, validity.as_deref())?
        } else {
            self.decode_unframed_column_full(idx, desc, &shape, validity.as_deref())?
        };

        Ok(DecodedColumn {
            column_id: desc.column_id,
            name,
            logical_type_id: desc.logical_type_id,
            elem_dtype_id: desc.elem_dtype_id,
            num_rows,
            validity,
            values,
        })
    }

    /// Reads specific row indices from a column, touching only needed frames or byte ranges.
    pub fn take_column_rows(&self, name: &str, row_indices: &[u32]) -> Ldv2Result<DecodedColumn> {
        self.take_column_rows_inner(name, row_indices, true)
    }

    fn take_column_rows_inner(
        &self,
        name: &str,
        row_indices: &[u32],
        advise: bool,
    ) -> Ldv2Result<DecodedColumn> {
        let &idx = self
            .name_to_index
            .get(name)
            .ok_or_else(|| Ldv2Error::InvalidArgument(format!("column '{name}' not found")))?;
        self.take_column_rows_resolved(name, idx, row_indices, advise, true, None)
    }

    fn take_column_rows_resolved(
        &self,
        name: &str,
        idx: usize,
        row_indices: &[u32],
        advise: bool,
        allow_parallel_frames: bool,
        preloaded_frame_table: Option<&[FrameDescriptor]>,
    ) -> Ldv2Result<DecodedColumn> {
        let desc = &self.columns[idx];
        for &r in row_indices {
            if r >= self.header.num_rows {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "row index {r} >= num_rows {}",
                    self.header.num_rows
                )));
            }
        }
        if advise {
            let empty_cols = HashMap::new();
            let empty_groups = HashMap::new();
            self.advise_take_rows_with_tables(&[idx], row_indices, &empty_cols, &empty_groups);
        }
        let shape = self.column_shape(desc);
        if row_indices.is_empty() {
            return Ok(DecodedColumn {
                column_id: desc.column_id,
                name: name.to_string(),
                logical_type_id: desc.logical_type_id,
                elem_dtype_id: desc.elem_dtype_id,
                num_rows: 0,
                validity: if desc.is_nullable() {
                    Some(Vec::new())
                } else {
                    None
                },
                values: empty_decoded_values(desc, shape),
            });
        }

        // Fast direct random-row path for unframed unencrypted packed group members
        if desc.encoding_id == ENC_PACKED_GROUP_MEMBER {
            let gi = self.group_index_for_id(desc.group_id)?;
            let g = self.groups.get(gi).ok_or_else(|| {
                Ldv2Error::InvalidFormat(format!("group index {gi} out of bounds"))
            })?;
            let stride = g.row_stride as usize;
            let field_off = desc.group_field_off as usize;
            let width = desc.data_len as usize;
            let is_bool = desc.logical_type_id == TYPE_BOOL
                || (desc.logical_type_id == TYPE_FIXED_TENSOR && desc.elem_dtype_id == TYPE_BOOL);
            if !g.is_framed() {
                let out = match self.slice_range(g.data_off, g.data_len) {
                    Ok(raw) => gather_unframed_fixed_runs(
                        raw,
                        row_indices,
                        stride,
                        field_off,
                        width,
                        is_bool,
                        "packed group",
                        |base, end| self.verify_group_stripes_for_range(gi, g, raw, base, end),
                    )?,
                    Err(_) if matches!(self.backing, Backing::Sparse(_)) => {
                        // Sparse 1-RTT/2-RTT path: only touched stripes / per-row slices are resident.
                        let out_cap = row_indices.len().checked_mul(width).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("output buffer size overflow".into())
                        })?;
                        let mut out = Vec::with_capacity(out_cap);
                        for &r in row_indices {
                            let rel_off = (r as u64)
                                .checked_mul(stride as u64)
                                .and_then(|v| v.checked_add(field_off as u64))
                                .ok_or_else(|| {
                                    Ldv2Error::InvalidFormat(
                                        "packed group field offset overflow".into(),
                                    )
                                })?;
                            let rel_end = rel_off.checked_add(width as u64).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("packed group row end overflow".into())
                            })?;
                            if rel_end > g.data_len {
                                return Err(Ldv2Error::InvalidFormat(
                                    "packed group row exceeds data_len".into(),
                                ));
                            }
                            self.verify_sparse_group_stripes_for_range(gi, g, rel_off, rel_end)?;
                            let row_off = g.data_off.checked_add(rel_off).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("packed group abs offset overflow".into())
                            })?;
                            let slice = self.slice_range(row_off, width as u64)?;
                            if is_bool {
                                validate_bool_bytes(slice)?;
                            }
                            out.extend_from_slice(slice);
                        }
                        out
                    }
                    Err(err) => return Err(err),
                };
                return Ok(DecodedColumn {
                    column_id: desc.column_id,
                    name: name.to_string(),
                    logical_type_id: desc.logical_type_id,
                    elem_dtype_id: desc.elem_dtype_id,
                    num_rows: row_indices.len(),
                    validity: None,
                    values: DecodedValues::Fixed {
                        row_byte_width: width,
                        shape,
                        data: out,
                    },
                });
            }
            // Framed group: decode only touched frames (in parallel when warranted)!
            let frames = self.read_group_frame_table(g)?;
            let (needed, row_frames) = collect_unique_frames_fast(&frames, row_indices)?;
            let store = decode_frame_store_opt(&frames, &needed, allow_parallel_frames, |fi, fd| {
                self.decode_group_frame(g, fi, fd)
            })?;
            let out = gather_fixed_from_frame_store(
                &store,
                &frames,
                &row_frames,
                row_indices,
                stride,
                field_off,
                width,
                is_bool,
            )?;
            return Ok(DecodedColumn {
                column_id: desc.column_id,
                name: name.to_string(),
                logical_type_id: desc.logical_type_id,
                elem_dtype_id: desc.elem_dtype_id,
                num_rows: row_indices.len(),
                validity: None,
                values: DecodedValues::Fixed {
                    row_byte_width: width,
                    shape,
                    data: out,
                },
            });
        }

        // Fast direct random-row path for unframed standalone FIXED_WIDTH and VARLEN
        let validity = if desc.is_nullable() {
            let bm = self.read_validity_bitmap(desc)?;
            Some(
                row_indices
                    .iter()
                    .map(|&r| (bm[(r as usize) >> 3] >> ((r as usize) & 7)) & 1)
                    .collect::<Vec<u8>>(),
            )
        } else {
            None
        };

        if !desc.is_framed() && desc.encoding_id == ENC_FIXED_WIDTH && desc.codec_id == CODEC_NONE {
            if desc.logical_type_id == TYPE_BOOL {
                let mut out = Vec::with_capacity(row_indices.len());
                match self.slice_range(desc.data_off, desc.data_len) {
                    Ok(raw) => {
                        for &r in row_indices {
                            let byte_idx = (r as usize) >> 3;
                            if byte_idx >= raw.len() {
                                return Err(Ldv2Error::InvalidFormat(
                                    "BOOL row exceeds data_len".into(),
                                ));
                            }
                            self.verify_col_stripes_for_range(
                                idx,
                                desc,
                                raw,
                                byte_idx,
                                byte_idx + 1,
                            )?;
                            out.push((raw[byte_idx] >> ((r as usize) & 7)) & 1);
                        }
                    }
                    Err(_) if matches!(self.backing, Backing::Sparse(_)) => {
                        for &r in row_indices {
                            let byte_rel = (r as u64) >> 3;
                            if byte_rel >= desc.data_len {
                                return Err(Ldv2Error::InvalidFormat(
                                    "BOOL row exceeds data_len".into(),
                                ));
                            }
                            self.verify_sparse_col_stripes_for_range(
                                idx,
                                desc,
                                byte_rel,
                                byte_rel + 1,
                            )?;
                            let byte_off =
                                desc.data_off.checked_add(byte_rel).ok_or_else(|| {
                                    Ldv2Error::InvalidFormat("BOOL row offset overflow".into())
                                })?;
                            let b = self.slice_range(byte_off, 1)?[0];
                            out.push((b >> ((r as usize) & 7)) & 1);
                        }
                    }
                    Err(err) => return Err(err),
                }
                return Ok(DecodedColumn {
                    column_id: desc.column_id,
                    name: name.to_string(),
                    logical_type_id: desc.logical_type_id,
                    elem_dtype_id: desc.elem_dtype_id,
                    num_rows: row_indices.len(),
                    validity,
                    values: DecodedValues::Fixed {
                        row_byte_width: 1,
                        shape,
                        data: out,
                    },
                });
            }
            let width = standalone_fixed_row_bytes(desc, &shape)?;
            let check_bool =
                desc.logical_type_id == TYPE_FIXED_TENSOR && desc.elem_dtype_id == TYPE_BOOL;
            let out = match self.slice_range(desc.data_off, desc.data_len) {
                Ok(raw) => gather_unframed_fixed_runs(
                    raw,
                    row_indices,
                    width,
                    0,
                    width,
                    check_bool,
                    "FIXED_WIDTH",
                    |base, end| self.verify_col_stripes_for_range(idx, desc, raw, base, end),
                )?,
                Err(_) if matches!(self.backing, Backing::Sparse(_)) => {
                    let out_cap = row_indices.len().checked_mul(width).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("output buffer size overflow".into())
                    })?;
                    let mut out = Vec::with_capacity(out_cap);
                    for &r in row_indices {
                        let rel_off = (r as u64).checked_mul(width as u64).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("FIXED_WIDTH row offset overflow".into())
                        })?;
                        let rel_end = rel_off.checked_add(width as u64).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("FIXED_WIDTH row end overflow".into())
                        })?;
                        if rel_end > desc.data_len {
                            return Err(Ldv2Error::InvalidFormat(
                                "FIXED_WIDTH row exceeds data_len".into(),
                            ));
                        }
                        self.verify_sparse_col_stripes_for_range(idx, desc, rel_off, rel_end)?;
                        let row_off = desc.data_off.checked_add(rel_off).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("FIXED_WIDTH row offset overflow".into())
                        })?;
                        let slice = self.slice_range(row_off, width as u64)?;
                        if check_bool {
                            validate_bool_bytes(slice)?;
                        }
                        out.extend_from_slice(slice);
                    }
                    out
                }
                Err(err) => return Err(err),
            };
            return Ok(DecodedColumn {
                column_id: desc.column_id,
                name: name.to_string(),
                logical_type_id: desc.logical_type_id,
                elem_dtype_id: desc.elem_dtype_id,
                num_rows: row_indices.len(),
                validity,
                values: DecodedValues::Fixed {
                    row_byte_width: width,
                    shape,
                    data: out,
                },
            });
        }

        if !desc.is_framed()
            && desc.encoding_id == ENC_FIXED_WIDTH
            && desc.codec_id == CODEC_BITPACK
        {
            let dtype = if desc.logical_type_id == TYPE_FIXED_TENSOR {
                desc.elem_dtype_id
            } else {
                desc.logical_type_id
            };
            let bp = BitpackParam::from_wire(desc.codec_param)?;
            bp.validate_for_dtype(dtype, false)?;
            let row_w = standalone_fixed_row_bytes(desc, &shape)?;
            let elem_w = primitive_byte_width(dtype)
                .ok_or_else(|| Ldv2Error::InvalidFormat("invalid BITPACK dtype".into()))?;
            let elems_per_row = row_w / elem_w;
            if elems_per_row >= 8 {
                let packed_row = checked_bitpack_encoded_len_param(elems_per_row, bp)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("BITPACK row size overflow".into()))?;
                let expected_packed = (self.header.num_rows as u64)
                    .checked_mul(packed_row as u64)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("BITPACK data_len overflow".into()))?;
                if desc.data_len != expected_packed {
                    return Err(Ldv2Error::InvalidFormat(
                        "unframed BITPACK data_len mismatch".into(),
                    ));
                }
                let out_len = row_indices.len().checked_mul(row_w).ok_or_else(|| {
                    Ldv2Error::InvalidFormat("output buffer size overflow".into())
                })?;
                let mut out = vec![0u8; out_len];
                match self.slice_range(desc.data_off, desc.data_len) {
                    Ok(data) => {
                        for (i, &r) in row_indices.iter().enumerate() {
                            let ri = r as usize;
                            let rs = ri * packed_row;
                            let re = (ri + 1) * packed_row;
                            self.verify_col_stripes_for_range(idx, desc, data, rs, re)?;
                            bitpack_decode_into(
                                dtype,
                                bp,
                                &data[rs..re],
                                elems_per_row,
                                &mut out[i * row_w..(i + 1) * row_w],
                            )?;
                        }
                    }
                    Err(_) if matches!(self.backing, Backing::Sparse(_)) => {
                        for (i, &r) in row_indices.iter().enumerate() {
                            let rel_off =
                                (r as u64).checked_mul(packed_row as u64).ok_or_else(|| {
                                    Ldv2Error::InvalidFormat("BITPACK row offset overflow".into())
                                })?;
                            let rel_end =
                                rel_off.checked_add(packed_row as u64).ok_or_else(|| {
                                    Ldv2Error::InvalidFormat("BITPACK row end overflow".into())
                                })?;
                            if rel_end > desc.data_len {
                                return Err(Ldv2Error::InvalidFormat(
                                    "BITPACK row exceeds data_len".into(),
                                ));
                            }
                            self.verify_sparse_col_stripes_for_range(idx, desc, rel_off, rel_end)?;
                            let row_off = desc.data_off.checked_add(rel_off).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("BITPACK row offset overflow".into())
                            })?;
                            let slice = self.slice_range(row_off, packed_row as u64)?;
                            bitpack_decode_into(
                                dtype,
                                bp,
                                slice,
                                elems_per_row,
                                &mut out[i * row_w..(i + 1) * row_w],
                            )?;
                        }
                    }
                    Err(err) => return Err(err),
                }
                return Ok(DecodedColumn {
                    column_id: desc.column_id,
                    name: name.to_string(),
                    logical_type_id: desc.logical_type_id,
                    elem_dtype_id: desc.elem_dtype_id,
                    num_rows: row_indices.len(),
                    validity,
                    values: DecodedValues::Fixed {
                        row_byte_width: row_w,
                        shape,
                        data: out,
                    },
                });
            }
        }

        // Direct random-row path for unframed BLOB_REF (full or Sparse 1-RTT/2-RTT)
        if !desc.is_framed() && desc.encoding_id == ENC_BLOB_REF {
            let expected = (self.header.num_rows as u64)
                .checked_mul(BLOB_REF_ROW_SIZE as u64)
                .ok_or_else(|| Ldv2Error::InvalidFormat("BLOB_REF size overflow".into()))?;
            if desc.data_len != expected {
                return Err(Ldv2Error::InvalidFormat(
                    "BLOB_REF data_len mismatch".into(),
                ));
            }
            let strict = self.header.is_strict_v1_0();
            let mut rows = Vec::with_capacity(row_indices.len());
            match self.slice_range(desc.data_off, desc.data_len) {
                Ok(raw) => {
                    for &r in row_indices {
                        let base = (r as usize) * BLOB_REF_ROW_SIZE;
                        self.verify_col_stripes_for_range(
                            idx,
                            desc,
                            raw,
                            base,
                            base + BLOB_REF_ROW_SIZE,
                        )?;
                        rows.push(BlobRefRow::from_le_bytes_ver(
                            &raw[base..base + BLOB_REF_ROW_SIZE],
                            strict,
                        )?);
                    }
                }
                Err(_) if matches!(self.backing, Backing::Sparse(_)) => {
                    for &r in row_indices {
                        let rel_off = (r as u64) * (BLOB_REF_ROW_SIZE as u64);
                        let rel_end = rel_off + (BLOB_REF_ROW_SIZE as u64);
                        self.verify_sparse_col_stripes_for_range(idx, desc, rel_off, rel_end)?;
                        let row_off = desc.data_off.checked_add(rel_off).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("BLOB_REF row offset overflow".into())
                        })?;
                        let slice = self.slice_range(row_off, BLOB_REF_ROW_SIZE as u64)?;
                        rows.push(BlobRefRow::from_le_bytes_ver(slice, strict)?);
                    }
                }
                Err(err) => return Err(err),
            }
            return Ok(DecodedColumn {
                column_id: desc.column_id,
                name: name.to_string(),
                logical_type_id: desc.logical_type_id,
                elem_dtype_id: desc.elem_dtype_id,
                num_rows: row_indices.len(),
                validity,
                values: DecodedValues::BlobRef(rows),
            });
        }

        // Direct random-row path for unframed VIDEO_SEGMENT (full or Sparse 1-RTT/2-RTT)
        if !desc.is_framed() && desc.encoding_id == ENC_VIDEO_SEGMENT {
            let expected = (self.header.num_rows as u64)
                .checked_mul(VIDEO_SEGMENT_ROW_SIZE as u64)
                .ok_or_else(|| Ldv2Error::InvalidFormat("VIDEO_SEGMENT size overflow".into()))?;
            if desc.data_len != expected {
                return Err(Ldv2Error::InvalidFormat(
                    "VIDEO_SEGMENT data_len mismatch".into(),
                ));
            }
            let strict = self.header.is_strict_v1_0();
            let mut rows = Vec::with_capacity(row_indices.len());
            match self.slice_range(desc.data_off, desc.data_len) {
                Ok(raw) => {
                    for &r in row_indices {
                        let base = (r as usize) * VIDEO_SEGMENT_ROW_SIZE;
                        self.verify_col_stripes_for_range(
                            idx,
                            desc,
                            raw,
                            base,
                            base + VIDEO_SEGMENT_ROW_SIZE,
                        )?;
                        rows.push(VideoSegmentRow::from_le_bytes_ver(
                            &raw[base..base + VIDEO_SEGMENT_ROW_SIZE],
                            strict,
                        )?);
                    }
                }
                Err(_) if matches!(self.backing, Backing::Sparse(_)) => {
                    for &r in row_indices {
                        let rel_off = (r as u64) * (VIDEO_SEGMENT_ROW_SIZE as u64);
                        let rel_end = rel_off + (VIDEO_SEGMENT_ROW_SIZE as u64);
                        self.verify_sparse_col_stripes_for_range(idx, desc, rel_off, rel_end)?;
                        let row_off = desc.data_off.checked_add(rel_off).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("VIDEO_SEGMENT row offset overflow".into())
                        })?;
                        let slice = self.slice_range(row_off, VIDEO_SEGMENT_ROW_SIZE as u64)?;
                        rows.push(VideoSegmentRow::from_le_bytes_ver(slice, strict)?);
                    }
                }
                Err(err) => return Err(err),
            }
            return Ok(DecodedColumn {
                column_id: desc.column_id,
                name: name.to_string(),
                logical_type_id: desc.logical_type_id,
                elem_dtype_id: desc.elem_dtype_id,
                num_rows: row_indices.len(),
                validity,
                values: DecodedValues::VideoSegment(rows),
            });
        }

        // Framed FIXED_WIDTH random-row fast path (decode ONLY touched frames, in parallel!)
        if desc.is_framed() && desc.encoding_id == ENC_FIXED_WIDTH {
            let frames_owned;
            let frames: &[FrameDescriptor] = if let Some(tbl) = preloaded_frame_table {
                tbl
            } else {
                frames_owned = self.read_column_frame_table(desc)?;
                &frames_owned
            };
            let (needed, row_frames) = collect_unique_frames_fast(frames, row_indices)?;
            if desc.logical_type_id == TYPE_BOOL {
                let store = decode_frame_store_opt(frames, &needed, allow_parallel_frames, |fi, fd| {
                    let dec = self.decode_column_frame(desc, fi, fd)?;
                    let rc = fd.row_count;
                    if dec.len() != bitmap_bytes(rc) {
                        return Err(Ldv2Error::InvalidFormat(
                            "framed BOOL bitmap length mismatch".into(),
                        ));
                    }
                    validate_trailing_bitmap_zero_reader(&dec, rc)?;
                    Ok(dec)
                })?;
                let mut out = Vec::with_capacity(row_indices.len());
                let mut cached_fi = usize::MAX;
                let mut cached_slice: &[u8] = &[];
                for (&r, &fi) in row_indices.iter().zip(row_frames.iter()) {
                    if fi != cached_fi {
                        cached_slice = store.get(fi);
                        cached_fi = fi;
                    }
                    let local_r = (r - frames[fi].first_row) as usize;
                    out.push((cached_slice[local_r >> 3] >> (local_r & 7)) & 1);
                }
                return Ok(DecodedColumn {
                    column_id: desc.column_id,
                    name: name.to_string(),
                    logical_type_id: desc.logical_type_id,
                    elem_dtype_id: desc.elem_dtype_id,
                    num_rows: row_indices.len(),
                    validity,
                    values: DecodedValues::Fixed {
                        row_byte_width: 1,
                        shape,
                        data: out,
                    },
                });
            }
            let width = standalone_fixed_row_bytes(desc, &shape)?;
            let check_bool =
                desc.logical_type_id == TYPE_FIXED_TENSOR && desc.elem_dtype_id == TYPE_BOOL;
            let store = decode_frame_store_opt(frames, &needed, allow_parallel_frames, |fi, fd| {
                let dec = self.decode_column_frame(desc, fi, fd)?;
                let expected = (fd.row_count as usize).checked_mul(width).ok_or_else(|| {
                    Ldv2Error::InvalidFormat("framed FIXED_WIDTH size overflow".into())
                })?;
                if dec.len() != expected {
                    return Err(Ldv2Error::InvalidFormat(
                        "framed FIXED_WIDTH length mismatch".into(),
                    ));
                }
                if check_bool {
                    validate_bool_bytes(&dec)?;
                }
                Ok(dec)
            })?;
            let out = gather_fixed_from_frame_store(
                &store,
                frames,
                &row_frames,
                row_indices,
                width,
                0,
                width,
                false,
            )?;
            return Ok(DecodedColumn {
                column_id: desc.column_id,
                name: name.to_string(),
                logical_type_id: desc.logical_type_id,
                elem_dtype_id: desc.elem_dtype_id,
                num_rows: row_indices.len(),
                validity,
                values: DecodedValues::Fixed {
                    row_byte_width: width,
                    shape,
                    data: out,
                },
            });
        }

        if !desc.is_framed() && desc.encoding_id == ENC_VARLEN {
            let offs_raw = self.slice_range(desc.offsets_off, desc.offsets_len)?;
            self.verify_offsets_crc_once(idx, offs_raw, desc.offsets_crc32c, "VARLEN")?;
            let min_offs = (self.header.num_rows as usize)
                .checked_add(1)
                .and_then(|n| n.checked_mul(8))
                .ok_or_else(|| Ldv2Error::InvalidFormat("VARLEN offsets size overflow".into()))?;
            if offs_raw.len() < min_offs {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "VARLEN offsets_len {} < required {min_offs}",
                    offs_raw.len()
                )));
            }
            let is_utf8 = desc.logical_type_id == TYPE_UTF8;
            let mut out_offs = Vec::with_capacity(row_indices.len() + 1);
            out_offs.push(0u64);
            let out_data = match self.slice_range(desc.data_off, desc.data_len) {
                Ok(data_raw) => {
                    // Pre-size output buffer in one fast bounds-checked pass to avoid log2(N) reallocs.
                    let mut total_bytes: usize = 0;
                    for &r in row_indices {
                        let ri = r as usize;
                        let s =
                            u64::from_le_bytes(offs_raw[ri * 8..(ri + 1) * 8].try_into().unwrap());
                        let e = u64::from_le_bytes(
                            offs_raw[(ri + 1) * 8..(ri + 2) * 8].try_into().unwrap(),
                        );
                        if e < s || e > desc.data_len {
                            return Err(Ldv2Error::InvalidFormat(
                                "VARLEN offset out of bounds".into(),
                            ));
                        }
                        total_bytes = total_bytes
                            .checked_add((e - s) as usize)
                            .ok_or_else(|| {
                                Ldv2Error::InvalidFormat("VARLEN total byte count overflow".into())
                            })?;
                    }
                    let mut out_data = Vec::with_capacity(total_bytes);
                    for &r in row_indices {
                        let ri = r as usize;
                        let s =
                            u64::from_le_bytes(offs_raw[ri * 8..(ri + 1) * 8].try_into().unwrap())
                                as usize;
                        let e = u64::from_le_bytes(
                            offs_raw[(ri + 1) * 8..(ri + 2) * 8].try_into().unwrap(),
                        ) as usize;
                        self.verify_col_stripes_for_range(idx, desc, data_raw, s, e)?;
                        let slice = &data_raw[s..e];
                        if is_utf8 && std::str::from_utf8(slice).is_err() {
                            return Err(Ldv2Error::InvalidFormat(
                                "invalid UTF-8 in VARLEN row".into(),
                            ));
                        }
                        out_data.extend_from_slice(slice);
                        out_offs.push(out_data.len() as u64);
                    }
                    out_data
                }
                Err(_) if matches!(self.backing, Backing::Sparse(_)) => {
                    // Sparse 2-RTT path: only the touched stripes / row slices are resident in Backing.
                    let mut out_data = Vec::new();
                    let stripe_ctx = if desc.has_stripe_crcs() {
                        if desc.stripe_shift == STRIPE_SHIFT_INLINE {
                            return Err(Ldv2Error::InvalidFormat(
                                "inline whole-region stripe CRC requires full data span".into(),
                            ));
                        }
                        let stripe_sz =
                            stripe_size_for_shift(desc.stripe_shift).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("invalid stripe_shift".into())
                            })? as u64;
                        let tbl_len =
                            (desc.frame_count as u64).checked_mul(4).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("stripe table byte length overflow".into())
                            })?;
                        let sb = self.slice_range(desc.frame_table_off, tbl_len)?;
                        if crc32c::crc32c(sb) != desc.frame_table_crc32c {
                            return Err(Ldv2Error::Corruption(format!(
                                "column {} stripe table CRC32C mismatch",
                                desc.column_id
                            )));
                        }
                        let crcs: Vec<u32> = sb
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| u32::from_le_bytes(*c))
                            .collect();
                        Some((stripe_sz, crcs))
                    } else {
                        None
                    };
                    let mut verified_stripes = std::collections::HashSet::<u64>::new();
                    for &r in row_indices {
                        let ri = r as usize;
                        let s =
                            u64::from_le_bytes(offs_raw[ri * 8..(ri + 1) * 8].try_into().unwrap());
                        let e = u64::from_le_bytes(
                            offs_raw[(ri + 1) * 8..(ri + 2) * 8].try_into().unwrap(),
                        );
                        if e < s || e > desc.data_len {
                            return Err(Ldv2Error::InvalidFormat(
                                "VARLEN offset out of bounds".into(),
                            ));
                        }
                        if s < e {
                            if let Some((stripe_sz, crcs)) = &stripe_ctx {
                                let first_st = s / *stripe_sz;
                                let last_st = (e - 1) / *stripe_sz;
                                for st in first_st..=last_st {
                                    if verified_stripes.insert(st) {
                                        let st_off =
                                            st.checked_mul(*stripe_sz).ok_or_else(|| {
                                                Ldv2Error::InvalidFormat(
                                                    "VARLEN stripe offset overflow".into(),
                                                )
                                            })?;
                                        let st_end = st_off
                                            .checked_add(*stripe_sz)
                                            .unwrap_or(desc.data_len)
                                            .min(desc.data_len);
                                        let abs_st_off =
                                            desc.data_off.checked_add(st_off).ok_or_else(|| {
                                                Ldv2Error::InvalidFormat(
                                                    "VARLEN stripe abs offset overflow".into(),
                                                )
                                            })?;
                                        let st_bytes =
                                            self.slice_range(abs_st_off, st_end - st_off)?;
                                        let expected = *crcs.get(st as usize).ok_or_else(|| {
                                            Ldv2Error::InvalidFormat(
                                                "stripe index out of bounds".into(),
                                            )
                                        })?;
                                        if crc32c::crc32c(st_bytes) != expected {
                                            return Err(Ldv2Error::Corruption(format!(
                                                "column {} stripe {} CRC32C mismatch",
                                                desc.column_id, st
                                            )));
                                        }
                                    }
                                }
                            }
                            let abs_s = desc.data_off.checked_add(s).ok_or_else(|| {
                                Ldv2Error::InvalidFormat("VARLEN row offset overflow".into())
                            })?;
                            let slice = self.slice_range(abs_s, e - s)?;
                            if is_utf8 && std::str::from_utf8(slice).is_err() {
                                return Err(Ldv2Error::InvalidFormat(
                                    "invalid UTF-8 in VARLEN row".into(),
                                ));
                            }
                            out_data.extend_from_slice(slice);
                        }
                        out_offs.push(out_data.len() as u64);
                    }
                    out_data
                }
                Err(err) => return Err(err),
            };
            return Ok(DecodedColumn {
                column_id: desc.column_id,
                name: name.to_string(),
                logical_type_id: desc.logical_type_id,
                elem_dtype_id: desc.elem_dtype_id,
                num_rows: row_indices.len(),
                validity,
                values: DecodedValues::VarLen {
                    is_utf8,
                    offsets: out_offs,
                    data: out_data,
                },
            });
        }

        // Direct random-row fast path for unframed depth-1 numeric LIST_VARLEN
        if !desc.is_framed()
            && desc.encoding_id == ENC_LIST_VARLEN
            && desc.list_depth == 1
            && !matches!(desc.elem_dtype_id, TYPE_UTF8 | TYPE_BINARY)
        {
            let offs_raw = self.slice_range(desc.offsets_off, desc.offsets_len)?;
            self.verify_offsets_crc_once(idx, offs_raw, desc.offsets_crc32c, "LIST")?;
            let data_raw = self.slice_range(desc.data_off, desc.data_len)?;
            let elem_w = primitive_byte_width(desc.elem_dtype_id).unwrap();
            let total_elems = (data_raw.len() / elem_w) as u64;
            let expected_offs_len = (self.header.num_rows as usize + 1) * 8;
            if offs_raw.len() == expected_offs_len && data_raw.len().is_multiple_of(elem_w) {
                let mut total_out_elems: usize = 0;
                for &r in row_indices {
                    let ri = r as usize;
                    let s = u64::from_le_bytes(offs_raw[ri * 8..(ri + 1) * 8].try_into().unwrap());
                    let e = u64::from_le_bytes(
                        offs_raw[(ri + 1) * 8..(ri + 2) * 8].try_into().unwrap(),
                    );
                    if e < s || e > total_elems {
                        return Err(Ldv2Error::InvalidFormat(
                            "LIST_VARLEN offset out of bounds".into(),
                        ));
                    }
                    total_out_elems = total_out_elems
                        .checked_add((e - s) as usize)
                        .ok_or_else(|| {
                            Ldv2Error::InvalidFormat("LIST_VARLEN element count overflow".into())
                        })?;
                }
                let mut out_offs = Vec::with_capacity(row_indices.len() + 1);
                out_offs.push(0u64);
                let mut out_data = Vec::with_capacity(total_out_elems.saturating_mul(elem_w));
                for &r in row_indices {
                    let ri = r as usize;
                    let s = u64::from_le_bytes(offs_raw[ri * 8..(ri + 1) * 8].try_into().unwrap());
                    let e = u64::from_le_bytes(
                        offs_raw[(ri + 1) * 8..(ri + 2) * 8].try_into().unwrap(),
                    );
                    if e < s || e > total_elems {
                        return Err(Ldv2Error::InvalidFormat(
                            "LIST_VARLEN offset out of bounds".into(),
                        ));
                    }
                    let bs = (s as usize) * elem_w;
                    let be = (e as usize) * elem_w;
                    self.verify_col_stripes_for_range(idx, desc, data_raw, bs, be)?;
                    let slice = &data_raw[bs..be];
                    if desc.elem_dtype_id == TYPE_BOOL {
                        validate_bool_bytes(slice)?;
                    }
                    out_data.extend_from_slice(slice);
                    out_offs.push((out_data.len() / elem_w) as u64);
                }
                return Ok(DecodedColumn {
                    column_id: desc.column_id,
                    name: name.to_string(),
                    logical_type_id: desc.logical_type_id,
                    elem_dtype_id: desc.elem_dtype_id,
                    num_rows: row_indices.len(),
                    validity,
                    values: DecodedValues::ListVarLen {
                        elem_dtype_id: desc.elem_dtype_id,
                        list_depth: 1,
                        offset_levels: vec![out_offs],
                        data: out_data,
                    },
                });
            }
        }

        // Direct random-row fast path for unframed VAR_TENSOR (full or Sparse 2-RTT)
        if !desc.is_framed() && desc.encoding_id == ENC_VAR_TENSOR {
            let offs_raw = self.slice_range(desc.offsets_off, desc.offsets_len)?;
            self.verify_offsets_crc_once(idx, offs_raw, desc.offsets_crc32c, "VAR_TENSOR")?;
            let ndim = shape.len();
            let sub_byte = is_sub_byte_dtype(desc.elem_dtype_id);
            let elem_w = primitive_byte_width(desc.elem_dtype_id).unwrap_or(0);
            let num_rows = self.header.num_rows as usize;
            let off_bytes = num_rows
                .checked_add(1)
                .and_then(|n| n.checked_mul(8))
                .ok_or_else(|| Ldv2Error::InvalidFormat("VAR_TENSOR offsets overflow".into()))?;
            let shapes_start = align_up_usize(off_bytes, 64).ok_or_else(|| {
                Ldv2Error::InvalidFormat("VAR_TENSOR shapes align overflow".into())
            })?;
            let shapes_bytes = num_rows
                .checked_mul(ndim)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| Ldv2Error::InvalidFormat("VAR_TENSOR shapes overflow".into()))?;
            let total_offs = shapes_start
                .checked_add(shapes_bytes)
                .ok_or_else(|| Ldv2Error::InvalidFormat("VAR_TENSOR total offs overflow".into()))?;
            if total_offs != offs_raw.len() {
                return Err(Ldv2Error::InvalidFormat(
                    "VAR_TENSOR offsets_len mismatch".into(),
                ));
            }
            if u64::from_le_bytes(offs_raw[0..8].try_into().unwrap()) != 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "VAR_TENSOR offsets[0] must be 0".into(),
                ));
            }
            if offs_raw[off_bytes..shapes_start].iter().any(|&b| b != 0) {
                return Err(Ldv2Error::InvalidFormat(
                    "non-zero padding between VAR_TENSOR offsets and shapes".into(),
                ));
            }
            let payload_aligned =
                sub_byte || (elem_w > 0 && desc.data_len.is_multiple_of(elem_w as u64));
            if !payload_aligned {
                return Err(Ldv2Error::InvalidFormat(
                    "VAR_TENSOR payload not multiple of elem width".into(),
                ));
            }
            let full_data = match self.slice_range(desc.data_off, desc.data_len) {
                Ok(raw) => Some(raw),
                Err(_) if matches!(self.backing, Backing::Sparse(_)) && !desc.has_stripe_crcs() => {
                    None
                }
                Err(err) => return Err(err),
            };
            let total_elems: u64 = if sub_byte {
                desc.data_len.checked_mul(2).ok_or_else(|| {
                    Ldv2Error::InvalidFormat("VAR_TENSOR sub-byte elem count overflow".into())
                })?
            } else {
                desc.data_len / (elem_w as u64)
            };
            let shapes_cap = row_indices
                .len()
                .checked_mul(ndim)
                .ok_or_else(|| Ldv2Error::InvalidFormat("VAR_TENSOR shapes cap overflow".into()))?;
            let mut out_offs = Vec::with_capacity(row_indices.len() + 1);
            out_offs.push(0u64);
            let mut out_shapes = Vec::with_capacity(shapes_cap);
            let mut out_data = Vec::new();
            for (out_i, &r) in row_indices.iter().enumerate() {
                let ri = r as usize;
                let s = u64::from_le_bytes(offs_raw[ri * 8..(ri + 1) * 8].try_into().unwrap());
                let e =
                    u64::from_le_bytes(offs_raw[(ri + 1) * 8..(ri + 2) * 8].try_into().unwrap());
                if e < s || e > total_elems || (sub_byte && ((s & 1) != 0 || (e & 1) != 0)) {
                    return Err(Ldv2Error::InvalidFormat(
                        "VAR_TENSOR offset out of bounds".into(),
                    ));
                }
                let is_valid = validity.as_ref().is_none_or(|v| v[out_i] != 0);
                let sh_base = shapes_start + ri * ndim * 4;
                if !is_valid {
                    if e != s {
                        return Err(Ldv2Error::InvalidFormat(
                            "null VAR_TENSOR row must have empty element span".into(),
                        ));
                    }
                    for d in 0..ndim {
                        let dim = u32::from_le_bytes(
                            offs_raw[sh_base + d * 4..sh_base + (d + 1) * 4]
                                .try_into()
                                .unwrap(),
                        );
                        if dim != 0 {
                            return Err(Ldv2Error::InvalidFormat(
                                "null VAR_TENSOR row must have zeroed shape dims".into(),
                            ));
                        }
                        out_shapes.push(0);
                    }
                    let cur_elems = if sub_byte {
                        (out_data.len() * 2) as u64
                    } else {
                        (out_data.len() / elem_w) as u64
                    };
                    out_offs.push(cur_elems);
                    continue;
                }
                let mut prod = 1u64;
                for d in 0..ndim {
                    let dim = u32::from_le_bytes(
                        offs_raw[sh_base + d * 4..sh_base + (d + 1) * 4]
                            .try_into()
                            .unwrap(),
                    );
                    if shape[d] != 0 && dim != shape[d] {
                        return Err(Ldv2Error::InvalidFormat(
                            "VAR_TENSOR fixed dimension mismatch".into(),
                        ));
                    }
                    prod = prod.checked_mul(dim as u64).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("VAR_TENSOR row shape overflow".into())
                    })?;
                    out_shapes.push(dim);
                }
                if prod != e - s {
                    return Err(Ldv2Error::InvalidFormat(
                        "VAR_TENSOR row shape product mismatch".into(),
                    ));
                }
                let (b_off_u64, b_end_u64) = if sub_byte {
                    (s / 2, e / 2)
                } else {
                    (
                        s.checked_mul(elem_w as u64).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("VAR_TENSOR byte start overflow".into())
                        })?,
                        e.checked_mul(elem_w as u64).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("VAR_TENSOR byte end overflow".into())
                        })?,
                    )
                };
                if b_off_u64 < b_end_u64 {
                    let slice = if let Some(data_raw) = full_data {
                        let bs = usize::try_from(b_off_u64).map_err(|_| {
                            Ldv2Error::InvalidFormat("VAR_TENSOR byte start overflow".into())
                        })?;
                        let be = usize::try_from(b_end_u64).map_err(|_| {
                            Ldv2Error::InvalidFormat("VAR_TENSOR byte end overflow".into())
                        })?;
                        self.verify_col_stripes_for_range(idx, desc, data_raw, bs, be)?;
                        &data_raw[bs..be]
                    } else {
                        let abs_off = desc.data_off.checked_add(b_off_u64).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("VAR_TENSOR data_off overflow".into())
                        })?;
                        self.slice_range(abs_off, b_end_u64 - b_off_u64)?
                    };
                    if desc.elem_dtype_id == TYPE_BOOL {
                        validate_bool_bytes(slice)?;
                    }
                    out_data.extend_from_slice(slice);
                }
                let cur_elems = if sub_byte {
                    (out_data.len() * 2) as u64
                } else {
                    (out_data.len() / elem_w) as u64
                };
                out_offs.push(cur_elems);
            }
            return Ok(DecodedColumn {
                column_id: desc.column_id,
                name: name.to_string(),
                logical_type_id: desc.logical_type_id,
                elem_dtype_id: desc.elem_dtype_id,
                num_rows: row_indices.len(),
                validity,
                values: DecodedValues::VarTensor {
                    elem_dtype_id: desc.elem_dtype_id,
                    shape_dims: shape,
                    row_offsets: out_offs,
                    row_shapes: out_shapes,
                    data: out_data,
                },
            });
        }

        // Direct random-row fast path for unframed TEMPORAL_ARRAY
        if !desc.is_framed() && desc.encoding_id == ENC_TEMPORAL_ARRAY {
            let offs_raw = self.slice_range(desc.offsets_off, desc.offsets_len)?;
            self.verify_offsets_crc_once(idx, offs_raw, desc.offsets_crc32c, "TEMPORAL_ARRAY")?;
            let data_raw = self.slice_range(desc.data_off, desc.data_len)?;
            self.verify_col_stripes_once(idx, desc, data_raw)?;
            let num_rows = self.header.num_rows as usize;
            let clip_bytes = num_rows
                .checked_add(1)
                .and_then(|n| n.checked_mul(8))
                .ok_or_else(|| {
                    Ldv2Error::InvalidFormat("TEMPORAL_ARRAY clip_offsets overflow".into())
                })?;
            if clip_bytes > offs_raw.len() {
                return Err(Ldv2Error::InvalidFormat(
                    "TEMPORAL_ARRAY clip_offsets truncated".into(),
                ));
            }
            if u64::from_le_bytes(offs_raw[0..8].try_into().unwrap()) != 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "TEMPORAL_ARRAY clip_offsets[0] must be 0".into(),
                ));
            }
            let total_frames = usize::try_from(u64::from_le_bytes(
                offs_raw[num_rows * 8..(num_rows + 1) * 8]
                    .try_into()
                    .unwrap(),
            ))
            .map_err(|_| Ldv2Error::InvalidFormat("TEMPORAL_ARRAY total_frames overflow".into()))?;
            let frame_start = align_up_usize(clip_bytes, 64).ok_or_else(|| {
                Ldv2Error::InvalidFormat("TEMPORAL_ARRAY frame_offsets align overflow".into())
            })?;
            if frame_start > offs_raw.len()
                || offs_raw[clip_bytes..frame_start].iter().any(|&b| b != 0)
            {
                return Err(Ldv2Error::InvalidFormat(
                    "non-zero padding between TEMPORAL_ARRAY clip_offsets and frame_offsets".into(),
                ));
            }
            let frame_bytes = total_frames
                .checked_add(1)
                .and_then(|n| n.checked_mul(8))
                .ok_or_else(|| {
                    Ldv2Error::InvalidFormat("TEMPORAL_ARRAY frame_offsets overflow".into())
                })?;
            let expected_offs = frame_start.checked_add(frame_bytes).ok_or_else(|| {
                Ldv2Error::InvalidFormat("TEMPORAL_ARRAY offsets total overflow".into())
            })?;
            if expected_offs != offs_raw.len() {
                return Err(Ldv2Error::InvalidFormat(
                    "TEMPORAL_ARRAY offsets_len mismatch".into(),
                ));
            }
            if u64::from_le_bytes(offs_raw[frame_start..frame_start + 8].try_into().unwrap()) != 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "TEMPORAL_ARRAY frame_offsets[0] must be 0".into(),
                ));
            }
            let mut out_clip_offs = Vec::with_capacity(row_indices.len() + 1);
            out_clip_offs.push(0u64);
            let mut out_frame_offs = Vec::new();
            out_frame_offs.push(0u64);
            let mut out_data = Vec::new();
            for &r in row_indices {
                let ri = r as usize;
                let cs = usize::try_from(u64::from_le_bytes(
                    offs_raw[ri * 8..(ri + 1) * 8].try_into().unwrap(),
                ))
                .map_err(|_| {
                    Ldv2Error::InvalidFormat("TEMPORAL_ARRAY clip start overflow".into())
                })?;
                let ce = usize::try_from(u64::from_le_bytes(
                    offs_raw[(ri + 1) * 8..(ri + 2) * 8].try_into().unwrap(),
                ))
                .map_err(|_| Ldv2Error::InvalidFormat("TEMPORAL_ARRAY clip end overflow".into()))?;
                if ce < cs || ce > total_frames {
                    return Err(Ldv2Error::InvalidFormat(
                        "TEMPORAL_ARRAY clip offset out of bounds".into(),
                    ));
                }
                for f in cs..ce {
                    let fs_off = frame_start + f * 8;
                    let fs = u64::from_le_bytes(offs_raw[fs_off..fs_off + 8].try_into().unwrap());
                    let fe =
                        u64::from_le_bytes(offs_raw[fs_off + 8..fs_off + 16].try_into().unwrap());
                    if fe < fs || fe > desc.data_len {
                        return Err(Ldv2Error::InvalidFormat(
                            "TEMPORAL_ARRAY frame offset out of bounds".into(),
                        ));
                    }
                    let fs_usize = usize::try_from(fs).map_err(|_| {
                        Ldv2Error::InvalidFormat("TEMPORAL_ARRAY frame start overflow".into())
                    })?;
                    let fe_usize = usize::try_from(fe).map_err(|_| {
                        Ldv2Error::InvalidFormat("TEMPORAL_ARRAY frame end overflow".into())
                    })?;
                    out_data.extend_from_slice(&data_raw[fs_usize..fe_usize]);
                    out_frame_offs.push(out_data.len() as u64);
                }
                out_clip_offs.push((out_frame_offs.len() - 1) as u64);
            }
            return Ok(DecodedColumn {
                column_id: desc.column_id,
                name: name.to_string(),
                logical_type_id: desc.logical_type_id,
                elem_dtype_id: desc.elem_dtype_id,
                num_rows: row_indices.len(),
                validity,
                values: DecodedValues::TemporalArray {
                    clip_offsets: out_clip_offs,
                    frame_offsets: out_frame_offs,
                    data: out_data,
                },
            });
        }

        // Framed VARLEN random-row fast path (decode only touched frames, in parallel!)
        if desc.is_framed() && desc.encoding_id == ENC_VARLEN {
            let frames_owned;
            let frames: &[FrameDescriptor] = if let Some(tbl) = preloaded_frame_table {
                tbl
            } else {
                frames_owned = self.read_column_frame_table(desc)?;
                &frames_owned
            };
            let (needed, row_frames) = collect_unique_frames_fast(frames, row_indices)?;
            let store = decode_frame_store_opt(frames, &needed, allow_parallel_frames, |fi, fd| {
                let dec = self.decode_column_frame(desc, fi, fd)?;
                let rc = fd.row_count as usize;
                let hdr_bytes = (rc + 1) * 4;
                if dec.len() < hdr_bytes {
                    return Err(Ldv2Error::InvalidFormat(
                        "truncated framed VARLEN header".into(),
                    ));
                }
                Ok(dec)
            })?;
            // Pre-size output buffer across all requested rows to avoid repeated reallocations.
            let mut total_bytes: usize = 0;
            let mut cached_fi = usize::MAX;
            let mut cached_frame: &[u8] = &[];
            for (&r, &fi) in row_indices.iter().zip(row_frames.iter()) {
                if fi != cached_fi {
                    cached_frame = store.get(fi);
                    cached_fi = fi;
                }
                let rc = frames[fi].row_count as usize;
                let local_r = (r - frames[fi].first_row) as usize;
                let hdr_bytes = (rc + 1) * 4;
                let s = u32::from_le_bytes(
                    cached_frame[local_r * 4..(local_r + 1) * 4]
                        .try_into()
                        .unwrap(),
                ) as usize;
                let e = u32::from_le_bytes(
                    cached_frame[(local_r + 1) * 4..(local_r + 2) * 4]
                        .try_into()
                        .unwrap(),
                ) as usize;
                let pay = &cached_frame[hdr_bytes..];
                if e < s || e > pay.len() {
                    return Err(Ldv2Error::InvalidFormat(
                        "framed VARLEN offset out of bounds".into(),
                    ));
                }
                total_bytes = total_bytes.checked_add(e - s).ok_or_else(|| {
                    Ldv2Error::InvalidFormat("framed VARLEN total byte count overflow".into())
                })?;
            }
            let mut out_offs = Vec::with_capacity(row_indices.len() + 1);
            out_offs.push(0u64);
            let mut out_data = Vec::with_capacity(total_bytes);
            let is_utf8 = desc.logical_type_id == TYPE_UTF8;
            cached_fi = usize::MAX;
            cached_frame = &[];
            for (&r, &fi) in row_indices.iter().zip(row_frames.iter()) {
                if fi != cached_fi {
                    cached_frame = store.get(fi);
                    cached_fi = fi;
                }
                let rc = frames[fi].row_count as usize;
                let local_r = (r - frames[fi].first_row) as usize;
                let hdr_bytes = (rc + 1) * 4;
                let s = u32::from_le_bytes(
                    cached_frame[local_r * 4..(local_r + 1) * 4]
                        .try_into()
                        .unwrap(),
                ) as usize;
                let e = u32::from_le_bytes(
                    cached_frame[(local_r + 1) * 4..(local_r + 2) * 4]
                        .try_into()
                        .unwrap(),
                ) as usize;
                let pay = &cached_frame[hdr_bytes..];
                let slice = &pay[s..e];
                if is_utf8 && std::str::from_utf8(slice).is_err() {
                    return Err(Ldv2Error::InvalidFormat(
                        "invalid UTF-8 in framed VARLEN".into(),
                    ));
                }
                out_data.extend_from_slice(slice);
                out_offs.push(out_data.len() as u64);
            }
            return Ok(DecodedColumn {
                column_id: desc.column_id,
                name: name.to_string(),
                logical_type_id: desc.logical_type_id,
                elem_dtype_id: desc.elem_dtype_id,
                num_rows: row_indices.len(),
                validity,
                values: DecodedValues::VarLen {
                    is_utf8,
                    offsets: out_offs,
                    data: out_data,
                },
            });
        }

        // General fallback: decode column and slice requested rows.
        let full = self.read_column_by_index(idx)?;
        slice_decoded_column(&full, row_indices)
    }

    // =========================================================================
    // Internal Decode Primitives
    // =========================================================================

    fn slice_range(&self, off: u64, len: u64) -> Ldv2Result<&[u8]> {
        self.backing.slice_range(off, len)
    }

    pub fn column_shape_slice(&self, desc: &ColumnDescriptor) -> &[u32] {
        if desc.shape_ndim == 0 {
            &[]
        } else {
            let s = (desc.shape_off as usize) / 4;
            let e = s.saturating_add(desc.shape_ndim as usize);
            self.shape_table.get(s..e).unwrap_or(&[])
        }
    }

    fn column_shape(&self, desc: &ColumnDescriptor) -> Vec<u32> {
        self.column_shape_slice(desc).to_vec()
    }

    fn read_validity_bitmap(&self, desc: &ColumnDescriptor) -> Ldv2Result<Vec<u8>> {
        let raw = self.slice_range(desc.validity_off, desc.validity_len)?;
        let crc = crc32c::crc32c(raw);
        if crc != desc.validity_crc32c {
            return Err(Ldv2Error::Corruption(format!(
                "column {} validity CRC32C mismatch",
                desc.column_id
            )));
        }
        let expected_plain = bitmap_bytes(self.header.num_rows);
        let plain = if desc.is_encrypted() {
            let keys = self.chunk_keys.as_ref().unwrap();
            keys.decrypt_stream(
                self.header.format_major,
                STREAM_KIND_COLUMN_VALIDITY,
                desc.column_id,
                0,
                0,
                self.header.num_rows,
                0,
                0,
                expected_plain as u32,
                raw,
            )?
        } else {
            raw.to_vec()
        };
        if plain.len() != expected_plain {
            return Err(Ldv2Error::InvalidFormat(
                "decoded validity bitmap length mismatch".into(),
            ));
        }
        validate_trailing_bitmap_zero_reader(&plain, self.header.num_rows)?;
        Ok(plain)
    }

    fn read_group_frame_table(
        &self,
        g: &ColumnGroupDescriptor,
    ) -> Ldv2Result<Vec<FrameDescriptor>> {
        let count = g.frame_count;
        if count == 0 || count > MAX_FRAME_COUNT {
            return Err(Ldv2Error::InvalidFormat("invalid group frame_count".into()));
        }
        let plain_len = (count as u64) * (FRAME_DESC_SIZE as u64);
        let stored_len = if g.is_encrypted() {
            plain_len + (GCM_TAG_SIZE as u64)
        } else {
            plain_len
        };
        let raw = self.slice_range(g.frame_table_off, stored_len)?;
        if crc32c::crc32c(raw) != g.frame_table_crc32c {
            return Err(Ldv2Error::Corruption(format!(
                "group {} frame_table CRC32C mismatch",
                g.group_id
            )));
        }
        let plain = if g.is_encrypted() {
            self.chunk_keys.as_ref().unwrap().decrypt_stream(
                self.header.format_major,
                STREAM_KIND_GROUP_FRAME_TABLE,
                g.group_id,
                0,
                0,
                self.header.num_rows,
                0,
                0,
                plain_len as u32,
                raw,
            )?
        } else {
            raw.to_vec()
        };
        parse_and_validate_frame_table(
            &plain,
            self.header.num_rows,
            g.data_len,
            g.is_encrypted(),
            g.codec_id,
            g.codec_param,
            None,
        )
    }

    fn read_column_frame_table(&self, desc: &ColumnDescriptor) -> Ldv2Result<Vec<FrameDescriptor>> {
        let count = desc.frame_count;
        if count == 0 || count > MAX_FRAME_COUNT {
            return Err(Ldv2Error::InvalidFormat(
                "invalid column frame_count".into(),
            ));
        }
        let plain_len = (count as u64) * (FRAME_DESC_SIZE as u64);
        let stored_len = if desc.is_encrypted() {
            plain_len + (GCM_TAG_SIZE as u64)
        } else {
            plain_len
        };
        let raw = self.slice_range(desc.frame_table_off, stored_len)?;
        if crc32c::crc32c(raw) != desc.frame_table_crc32c {
            return Err(Ldv2Error::Corruption(format!(
                "column {} frame_table CRC32C mismatch",
                desc.column_id
            )));
        }
        let plain = if desc.is_encrypted() {
            self.chunk_keys.as_ref().unwrap().decrypt_stream(
                self.header.format_major,
                STREAM_KIND_COLUMN_FRAME_TABLE,
                desc.column_id,
                0,
                0,
                self.header.num_rows,
                0,
                0,
                plain_len as u32,
                raw,
            )?
        } else {
            raw.to_vec()
        };
        let bp_dtype = if desc.codec_id == CODEC_BITPACK || desc.codec_id == CODEC_ADAPTIVE {
            let d = if desc.logical_type_id == TYPE_FIXED_TENSOR {
                desc.elem_dtype_id
            } else {
                desc.logical_type_id
            };
            if is_integer_or_timestamp(d) {
                Some(d)
            } else {
                None
            }
        } else {
            None
        };
        parse_and_validate_frame_table(
            &plain,
            self.header.num_rows,
            desc.data_len,
            desc.is_encrypted(),
            desc.codec_id,
            desc.codec_param,
            bp_dtype,
        )
    }

    fn decode_group_frame(
        &self,
        g: &ColumnGroupDescriptor,
        frame_idx: usize,
        fd: &FrameDescriptor,
    ) -> Ldv2Result<Vec<u8>> {
        let raw = self.slice_range(g.data_off + fd.comp_off, fd.comp_len as u64)?;
        if crc32c::crc32c(raw) != fd.crc32c_stored {
            return Err(Ldv2Error::Corruption(format!(
                "group {} frame {frame_idx} CRC32C mismatch",
                g.group_id
            )));
        }
        let fc = fd.frame_codec_id();
        let fp = fd.frame_codec_param();
        let after_decrypt: Cow<'_, [u8]> = if g.is_encrypted() {
            Cow::Owned(self.chunk_keys.as_ref().unwrap().decrypt_stream(
                self.header.format_major,
                STREAM_KIND_GROUP_DATA,
                g.group_id,
                frame_idx as u32,
                fd.first_row,
                fd.row_count,
                fc,
                fp,
                fd.uncomp_len,
                raw,
            )?)
        } else {
            Cow::Borrowed(raw)
        };
        let out = decompress_frame(
            fc,
            fp,
            None,
            &after_decrypt,
            fd.uncomp_len as usize,
            self.max_frame_alloc,
        )?;
        let expected = (fd.row_count as usize) * (g.row_stride as usize);
        if out.len() != expected {
            return Err(Ldv2Error::InvalidFormat(format!(
                "group {} frame {frame_idx} decoded bytes {} != expected {expected}",
                g.group_id,
                out.len()
            )));
        }
        Ok(out)
    }

    fn decode_column_frame(
        &self,
        desc: &ColumnDescriptor,
        frame_idx: usize,
        fd: &FrameDescriptor,
    ) -> Ldv2Result<Vec<u8>> {
        let raw = self.slice_range(desc.data_off + fd.comp_off, fd.comp_len as u64)?;
        if crc32c::crc32c(raw) != fd.crc32c_stored {
            return Err(Ldv2Error::Corruption(format!(
                "column {} frame {frame_idx} CRC32C mismatch",
                desc.column_id
            )));
        }
        let fc = fd.frame_codec_id();
        let fp = fd.frame_codec_param();
        let after_decrypt: Cow<'_, [u8]> = if desc.is_encrypted() {
            Cow::Owned(self.chunk_keys.as_ref().unwrap().decrypt_stream(
                self.header.format_major,
                STREAM_KIND_COLUMN_DATA,
                desc.column_id,
                frame_idx as u32,
                fd.first_row,
                fd.row_count,
                fc,
                fp,
                fd.uncomp_len,
                raw,
            )?)
        } else {
            Cow::Borrowed(raw)
        };
        let bp_dtype = if fc == CODEC_BITPACK {
            Some(if desc.logical_type_id == TYPE_FIXED_TENSOR {
                desc.elem_dtype_id
            } else {
                desc.logical_type_id
            })
        } else {
            None
        };
        decompress_frame(
            fc,
            fp,
            bp_dtype,
            &after_decrypt,
            fd.uncomp_len as usize,
            self.max_frame_alloc,
        )
    }

    fn decode_group_frame_into(
        &self,
        g: &ColumnGroupDescriptor,
        frame_idx: usize,
        fd: &FrameDescriptor,
        dst: &mut [u8],
    ) -> Ldv2Result<()> {
        let raw = self.slice_range(g.data_off + fd.comp_off, fd.comp_len as u64)?;
        if crc32c::crc32c(raw) != fd.crc32c_stored {
            return Err(Ldv2Error::Corruption(format!(
                "group {} frame {frame_idx} CRC32C mismatch",
                g.group_id
            )));
        }
        let expected = (fd.row_count as usize) * (g.row_stride as usize);
        if dst.len() != expected || (fd.uncomp_len as usize) != expected {
            return Err(Ldv2Error::InvalidFormat(format!(
                "group {} frame {frame_idx} decoded bytes {} != expected {expected}",
                g.group_id, fd.uncomp_len
            )));
        }
        let fc = fd.frame_codec_id();
        let fp = fd.frame_codec_param();
        if g.is_encrypted() {
            let keys = self.chunk_keys.as_ref().unwrap();
            if fc == CODEC_NONE {
                if fp != 0 {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "CODEC_NONE frame must have codec_param == 0, got {fp}"
                    )));
                }
                if raw.len() != expected + GCM_TAG_SIZE {
                    return Err(Ldv2Error::Corruption(format!(
                        "NONE encrypted frame len mismatch: stored={}, expected={}",
                        raw.len(),
                        expected + GCM_TAG_SIZE
                    )));
                }
                return keys.decrypt_stream_into(
                    self.header.format_major,
                    STREAM_KIND_GROUP_DATA,
                    g.group_id,
                    frame_idx as u32,
                    fd.first_row,
                    fd.row_count,
                    fc,
                    fp,
                    fd.uncomp_len,
                    raw,
                    dst,
                );
            }
            let dec = keys.decrypt_stream(
                self.header.format_major,
                STREAM_KIND_GROUP_DATA,
                g.group_id,
                frame_idx as u32,
                fd.first_row,
                fd.row_count,
                fc,
                fp,
                fd.uncomp_len,
                raw,
            )?;
            decompress_frame_into(fc, fp, None, &dec, dst, self.max_frame_alloc)
        } else {
            decompress_frame_into(fc, fp, None, raw, dst, self.max_frame_alloc)
        }
    }

    fn decode_column_frame_into(
        &self,
        desc: &ColumnDescriptor,
        frame_idx: usize,
        fd: &FrameDescriptor,
        dst: &mut [u8],
    ) -> Ldv2Result<()> {
        let raw = self.slice_range(desc.data_off + fd.comp_off, fd.comp_len as u64)?;
        if crc32c::crc32c(raw) != fd.crc32c_stored {
            return Err(Ldv2Error::Corruption(format!(
                "column {} frame {frame_idx} CRC32C mismatch",
                desc.column_id
            )));
        }
        let expected = fd.uncomp_len as usize;
        if dst.len() != expected {
            return Err(Ldv2Error::InvalidFormat(format!(
                "column {} frame {frame_idx} dst len {} != expected {expected}",
                desc.column_id,
                dst.len()
            )));
        }
        let fc = fd.frame_codec_id();
        let fp = fd.frame_codec_param();
        let bp_dtype = if fc == CODEC_BITPACK {
            Some(if desc.logical_type_id == TYPE_FIXED_TENSOR {
                desc.elem_dtype_id
            } else {
                desc.logical_type_id
            })
        } else {
            None
        };
        if desc.is_encrypted() {
            let keys = self.chunk_keys.as_ref().unwrap();
            if fc == CODEC_NONE {
                if fp != 0 {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "CODEC_NONE frame must have codec_param == 0, got {fp}"
                    )));
                }
                if raw.len() != expected + GCM_TAG_SIZE {
                    return Err(Ldv2Error::Corruption(format!(
                        "NONE encrypted frame len mismatch: stored={}, expected={}",
                        raw.len(),
                        expected + GCM_TAG_SIZE
                    )));
                }
                return keys.decrypt_stream_into(
                    self.header.format_major,
                    STREAM_KIND_COLUMN_DATA,
                    desc.column_id,
                    frame_idx as u32,
                    fd.first_row,
                    fd.row_count,
                    fc,
                    fp,
                    fd.uncomp_len,
                    raw,
                    dst,
                );
            }
            let dec = keys.decrypt_stream(
                self.header.format_major,
                STREAM_KIND_COLUMN_DATA,
                desc.column_id,
                frame_idx as u32,
                fd.first_row,
                fd.row_count,
                fc,
                fp,
                fd.uncomp_len,
                raw,
            )?;
            decompress_frame_into(fc, fp, bp_dtype, &dec, dst, self.max_frame_alloc)
        } else {
            decompress_frame_into(fc, fp, bp_dtype, raw, dst, self.max_frame_alloc)
        }
    }

    fn decode_group_full(&self, gi: usize) -> Ldv2Result<Vec<u8>> {
        Ok(self.decode_group_cow(gi)?.into_owned())
    }

    fn decode_group_cow(&self, gi: usize) -> Ldv2Result<Cow<'_, [u8]>> {
        let g = self
            .groups
            .get(gi)
            .ok_or_else(|| Ldv2Error::InvalidFormat(format!("group index {gi} out of bounds")))?;
        let num_rows = self.header.num_rows as usize;
        if num_rows == 0 {
            return Ok(Cow::Borrowed(&[]));
        }
        if !g.is_framed() {
            let raw = self.slice_range(g.data_off, g.data_len)?;
            let expected = num_rows
                .checked_mul(g.row_stride as usize)
                .ok_or_else(|| Ldv2Error::InvalidFormat("group decoded size overflow".into()))?;
            if raw.len() != expected {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "group {gi} data_len {} != expected {expected}",
                    raw.len()
                )));
            }
            self.verify_group_stripes_once(gi, g, raw)?;
            return Ok(Cow::Borrowed(raw));
        }

        let frames = self.read_group_frame_table(g)?;
        let stride = g.row_stride as usize;
        let total_bytes = num_rows
            .checked_mul(stride)
            .ok_or_else(|| Ldv2Error::InvalidFormat("group decoded size overflow".into()))?;
        if (g.uncompressed_bytes > 0 && (total_bytes as u64) > g.uncompressed_bytes)
            || total_bytes > MAX_FRAMED_DECODE_BYTES
        {
            return Err(Ldv2Error::InvalidFormat(format!(
                "group {gi} decoded size {total_bytes} exceeds limit (uncompressed_bytes={}, max={MAX_FRAMED_DECODE_BYTES})",
                g.uncompressed_bytes
            )));
        }
        let max_safe_alloc = frames
            .len()
            .saturating_mul(self.max_frame_alloc)
            .min(MAX_FRAMED_DECODE_BYTES);
        let can_direct_write = total_bytes <= max_safe_alloc
            && frames.iter().try_fold(0usize, |acc, fd| {
                let b = (fd.row_count as usize).checked_mul(stride)?;
                if b == (fd.uncomp_len as usize) && b <= self.max_frame_alloc {
                    acc.checked_add(b)
                } else {
                    None
                }
            }) == Some(total_bytes);

        if can_direct_write {
            let mut out = vec![0u8; total_bytes];
            let mut slices: Vec<&mut [u8]> = Vec::with_capacity(frames.len());
            let mut rest = out.as_mut_slice();
            for fd in &frames {
                let len = (fd.row_count as usize) * stride;
                let (head, tail) = rest.split_at_mut(len);
                slices.push(head);
                rest = tail;
            }
            if frames.len() >= 2 && total_bytes >= 64 * 1024 {
                install_or_run_in_ldv2_pool(|| {
                    frames
                        .par_iter()
                        .enumerate()
                        .zip(slices.into_par_iter())
                        .try_for_each(|((fi, fd), dst)| {
                            self.decode_group_frame_into(g, fi, fd, dst)
                        })
                })?;
            } else {
                for ((fi, fd), dst) in frames.iter().enumerate().zip(slices) {
                    self.decode_group_frame_into(g, fi, fd, dst)?;
                }
            }
            return Ok(Cow::Owned(out));
        }

        let mut out = Vec::with_capacity(total_bytes.min(max_safe_alloc));
        if frames.len() >= 2 && total_bytes >= 64 * 1024 {
            let decoded: Ldv2Result<Vec<Vec<u8>>> = install_or_run_in_ldv2_pool(|| {
                frames
                    .par_iter()
                    .enumerate()
                    .map(|(fi, fd)| self.decode_group_frame(g, fi, fd))
                    .collect()
            });
            for chunk in decoded? {
                out.extend_from_slice(&chunk);
            }
        } else {
            for (fi, fd) in frames.iter().enumerate() {
                out.extend_from_slice(&self.decode_group_frame(g, fi, fd)?);
            }
        }
        Ok(Cow::Owned(out))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn verify_stripes_all(
        &self,
        state: &StripeVerifyState,
        has_stripe_crcs: bool,
        stripe_shift: u8,
        frame_table_off: u64,
        frame_count: u32,
        frame_table_crc32c: u32,
        data: &[u8],
        label: &str,
    ) -> Ldv2Result<()> {
        if !has_stripe_crcs || state.all_verified.load(Ordering::Acquire) {
            return Ok(());
        }
        if stripe_shift == STRIPE_SHIFT_INLINE {
            verify_stripe_crcs_with_shift(data, STRIPE_SHIFT_INLINE, &[], frame_table_crc32c)?;
            state.all_verified.store(true, Ordering::Release);
            return Ok(());
        }
        let stripe_size = stripe_size_for_shift(stripe_shift).ok_or_else(|| {
            Ldv2Error::InvalidFormat(format!("invalid stripe_shift {stripe_shift}"))
        })?;
        let sb = self.slice_range(frame_table_off, (frame_count as u64) * 4)?;
        if !state.table_verified.load(Ordering::Acquire) {
            if crc32c::crc32c(sb) != frame_table_crc32c {
                return Err(Ldv2Error::Corruption(format!(
                    "{label} stripe table CRC32C mismatch"
                )));
            }
            state.table_verified.store(true, Ordering::Release);
        }
        let expected_count = data.len().div_ceil(stripe_size);
        if (frame_count as usize) != expected_count {
            return Err(Ldv2Error::InvalidFormat(format!(
                "stripe CRC count {frame_count} != expected {expected_count} (shift={stripe_shift})"
            )));
        }
        if data.len() >= 2 * 1024 * 1024 && expected_count >= 4 {
            install_or_run_in_ldv2_pool(|| {
                data.par_chunks(stripe_size)
                    .enumerate()
                    .try_for_each(|(i, stripe)| {
                        if state.is_stripe_verified(i) {
                            return Ok(());
                        }
                        let stored = u32::from_le_bytes(sb[i * 4..i * 4 + 4].try_into().unwrap());
                        let computed = crc32c::crc32c(stripe);
                        if computed != stored {
                            return Err(Ldv2Error::Corruption(format!(
                                "stripe {i} CRC32C mismatch: stored={stored:#010x}, computed={computed:#010x}"
                            )));
                        }
                        state.mark_stripe_verified(i);
                        Ok(())
                    })
            })?;
        } else {
            for (i, stripe) in data.chunks(stripe_size).enumerate() {
                if state.is_stripe_verified(i) {
                    continue;
                }
                let stored = u32::from_le_bytes(sb[i * 4..i * 4 + 4].try_into().unwrap());
                let computed = crc32c::crc32c(stripe);
                if computed != stored {
                    return Err(Ldv2Error::Corruption(format!(
                        "stripe {i} CRC32C mismatch: stored={stored:#010x}, computed={computed:#010x}"
                    )));
                }
                state.mark_stripe_verified(i);
            }
        }
        state.all_verified.store(true, Ordering::Release);
        Ok(())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn verify_stripes_for_byte_range(
        &self,
        state: &StripeVerifyState,
        has_stripe_crcs: bool,
        stripe_shift: u8,
        frame_table_off: u64,
        frame_count: u32,
        frame_table_crc32c: u32,
        data: &[u8],
        byte_start: usize,
        byte_end: usize,
        label: &str,
    ) -> Ldv2Result<()> {
        if !has_stripe_crcs || byte_start >= byte_end || state.all_verified.load(Ordering::Acquire)
        {
            return Ok(());
        }
        if stripe_shift == STRIPE_SHIFT_INLINE {
            verify_stripe_crcs_with_shift(data, STRIPE_SHIFT_INLINE, &[], frame_table_crc32c)?;
            state.all_verified.store(true, Ordering::Release);
            return Ok(());
        }
        let stripe_size = stripe_size_for_shift(stripe_shift).ok_or_else(|| {
            Ldv2Error::InvalidFormat(format!("invalid stripe_shift {stripe_shift}"))
        })?;
        let sb = self.slice_range(frame_table_off, (frame_count as u64) * 4)?;
        if !state.table_verified.load(Ordering::Acquire) {
            if crc32c::crc32c(sb) != frame_table_crc32c {
                return Err(Ldv2Error::Corruption(format!(
                    "{label} stripe table CRC32C mismatch"
                )));
            }
            state.table_verified.store(true, Ordering::Release);
        }
        let expected_count = data.len().div_ceil(stripe_size);
        if (frame_count as usize) != expected_count {
            return Err(Ldv2Error::InvalidFormat(format!(
                "stripe CRC count {frame_count} != expected {expected_count} (shift={stripe_shift})"
            )));
        }
        let clamped_end = byte_end.min(data.len());
        if byte_start >= clamped_end {
            return Ok(());
        }
        let first_st = byte_start >> stripe_shift;
        let last_st = (clamped_end - 1) >> stripe_shift;
        for st in first_st..=last_st {
            if state.is_stripe_verified(st) {
                continue;
            }
            let s_off = st << stripe_shift;
            let s_end = (s_off + stripe_size).min(data.len());
            let stored = u32::from_le_bytes(sb[st * 4..st * 4 + 4].try_into().unwrap());
            let computed = crc32c::crc32c(&data[s_off..s_end]);
            if computed != stored {
                return Err(Ldv2Error::Corruption(format!(
                    "{label} stripe {st} CRC32C mismatch: stored={stored:#010x}, computed={computed:#010x}"
                )));
            }
            state.mark_stripe_verified(st);
        }
        Ok(())
    }

    #[inline]
    fn verify_group_stripes_once(
        &self,
        gi: usize,
        g: &ColumnGroupDescriptor,
        raw: &[u8],
    ) -> Ldv2Result<()> {
        self.verify_stripes_all(
            &self.verified_group_stripes[gi],
            g.has_stripe_crcs(),
            g.stripe_shift,
            g.frame_table_off,
            g.frame_count,
            g.frame_table_crc32c,
            raw,
            "group",
        )
    }

    #[inline]
    fn verify_group_stripes_for_range(
        &self,
        gi: usize,
        g: &ColumnGroupDescriptor,
        raw: &[u8],
        byte_start: usize,
        byte_end: usize,
    ) -> Ldv2Result<()> {
        self.verify_stripes_for_byte_range(
            &self.verified_group_stripes[gi],
            g.has_stripe_crcs(),
            g.stripe_shift,
            g.frame_table_off,
            g.frame_count,
            g.frame_table_crc32c,
            raw,
            byte_start,
            byte_end,
            "group",
        )
    }

    #[inline]
    fn verify_col_stripes_once(
        &self,
        col_idx: usize,
        desc: &ColumnDescriptor,
        data: &[u8],
    ) -> Ldv2Result<()> {
        self.verify_stripes_all(
            &self.verified_col_stripes[col_idx],
            desc.has_stripe_crcs(),
            desc.stripe_shift,
            desc.frame_table_off,
            desc.frame_count,
            desc.frame_table_crc32c,
            data,
            "column",
        )
    }

    #[inline]
    fn verify_col_stripes_for_range(
        &self,
        col_idx: usize,
        desc: &ColumnDescriptor,
        data: &[u8],
        byte_start: usize,
        byte_end: usize,
    ) -> Ldv2Result<()> {
        self.verify_stripes_for_byte_range(
            &self.verified_col_stripes[col_idx],
            desc.has_stripe_crcs(),
            desc.stripe_shift,
            desc.frame_table_off,
            desc.frame_count,
            desc.frame_table_crc32c,
            data,
            byte_start,
            byte_end,
            "column",
        )
    }

    /// Sparse-backing counterpart of `verify_stripes_for_byte_range`: verifies only the
    /// `2^stripe_shift` stripes covering `[byte_start..byte_end)` using `Backing::Sparse`
    /// stripe slices + the stripe CRC32C table at `frame_table_off`, caching verified stripes
    /// in `StripeVerifyState` so each stripe is hashed at most once.
    #[allow(clippy::too_many_arguments)]
    fn verify_sparse_stripes_for_byte_range(
        &self,
        state: &StripeVerifyState,
        has_stripe_crcs: bool,
        stripe_shift: u8,
        data_off: u64,
        data_len: u64,
        frame_table_off: u64,
        frame_count: u32,
        frame_table_crc32c: u32,
        byte_start: u64,
        byte_end: u64,
        label: &str,
    ) -> Ldv2Result<()> {
        if !has_stripe_crcs
            || data_len == 0
            || byte_end <= byte_start
            || state.all_verified.load(Ordering::Acquire)
        {
            return Ok(());
        }
        if stripe_shift == STRIPE_SHIFT_INLINE {
            return Err(Ldv2Error::InvalidFormat(format!(
                "{label} inline whole-region stripe CRC requires full data span"
            )));
        }
        let stripe_size = stripe_size_for_shift(stripe_shift).ok_or_else(|| {
            Ldv2Error::InvalidFormat(format!("invalid stripe_shift {stripe_shift}"))
        })? as u64;
        let expected_count = data_len.div_ceil(stripe_size);
        if (frame_count as u64) != expected_count {
            return Err(Ldv2Error::InvalidFormat(format!(
                "{label} stripe CRC count {frame_count} != expected {expected_count} (shift={stripe_shift})"
            )));
        }
        let clamped_end = byte_end.min(data_len);
        if byte_start >= clamped_end {
            return Ok(());
        }
        let first_st = (byte_start >> stripe_shift) as usize;
        let last_st = ((clamped_end - 1) >> stripe_shift) as usize;
        if (first_st..=last_st).all(|st| state.is_stripe_verified(st)) {
            return Ok(());
        }
        let tbl_len = (frame_count as u64)
            .checked_mul(4)
            .ok_or_else(|| Ldv2Error::InvalidFormat("stripe table byte length overflow".into()))?;
        let sb = self.slice_range(frame_table_off, tbl_len)?;
        if crc32c::crc32c(sb) != frame_table_crc32c {
            return Err(Ldv2Error::Corruption(format!(
                "{label} stripe table CRC32C mismatch"
            )));
        }
        for st in first_st..=last_st {
            if state.is_stripe_verified(st) {
                continue;
            }
            let st_off = (st as u64) << stripe_shift;
            let st_end = st_off.saturating_add(stripe_size).min(data_len);
            let abs_st_off = data_off
                .checked_add(st_off)
                .ok_or_else(|| Ldv2Error::InvalidFormat("stripe abs offset overflow".into()))?;
            let st_bytes = self.slice_range(abs_st_off, st_end - st_off)?;
            let stored = u32::from_le_bytes(sb[st * 4..(st + 1) * 4].try_into().unwrap());
            let computed = crc32c::crc32c(st_bytes);
            if computed != stored {
                return Err(Ldv2Error::Corruption(format!(
                    "{label} stripe {st} CRC32C mismatch: stored={stored:#010x}, computed={computed:#010x}"
                )));
            }
            state.mark_stripe_verified(st);
        }
        Ok(())
    }

    #[inline]
    fn verify_sparse_group_stripes_for_range(
        &self,
        gi: usize,
        g: &ColumnGroupDescriptor,
        byte_start: u64,
        byte_end: u64,
    ) -> Ldv2Result<()> {
        self.verify_sparse_stripes_for_byte_range(
            &self.verified_group_stripes[gi],
            g.has_stripe_crcs(),
            g.stripe_shift,
            g.data_off,
            g.data_len,
            g.frame_table_off,
            g.frame_count,
            g.frame_table_crc32c,
            byte_start,
            byte_end,
            "group",
        )
    }

    #[inline]
    fn verify_sparse_col_stripes_for_range(
        &self,
        col_idx: usize,
        desc: &ColumnDescriptor,
        byte_start: u64,
        byte_end: u64,
    ) -> Ldv2Result<()> {
        self.verify_sparse_stripes_for_byte_range(
            &self.verified_col_stripes[col_idx],
            desc.has_stripe_crcs(),
            desc.stripe_shift,
            desc.data_off,
            desc.data_len,
            desc.frame_table_off,
            desc.frame_count,
            desc.frame_table_crc32c,
            byte_start,
            byte_end,
            "column",
        )
    }

    #[inline]
    fn verify_offsets_crc_once(
        &self,
        col_idx: usize,
        offs_raw: &[u8],
        expected_crc: u32,
        label: &str,
    ) -> Ldv2Result<()> {
        if self.verified_offsets_crc[col_idx].load(Ordering::Acquire) {
            return Ok(());
        }
        if crc32c::crc32c(offs_raw) != expected_crc {
            return Err(Ldv2Error::Corruption(format!(
                "{label} offsets CRC32C mismatch"
            )));
        }
        self.verified_offsets_crc[col_idx].store(true, Ordering::Release);
        Ok(())
    }

    fn decode_unframed_column_full(
        &self,
        col_idx: usize,
        desc: &ColumnDescriptor,
        shape: &[u32],
        validity: Option<&[u8]>,
    ) -> Ldv2Result<DecodedValues> {
        let num_rows = self.header.num_rows as usize;
        let data = self.slice_range(desc.data_off, desc.data_len)?;
        self.verify_col_stripes_once(col_idx, desc, data)?;

        match desc.encoding_id {
            ENC_FIXED_WIDTH => {
                if desc.logical_type_id == TYPE_BOOL {
                    let expected = bitmap_bytes(self.header.num_rows);
                    if data.len() != expected {
                        return Err(Ldv2Error::InvalidFormat("BOOL data_len mismatch".into()));
                    }
                    validate_trailing_bitmap_zero_reader(data, self.header.num_rows)?;
                    return Ok(DecodedValues::Fixed {
                        row_byte_width: 1,
                        shape: shape.to_vec(),
                        data: unpack_bitmap_to_u8(data, num_rows),
                    });
                }
                let row_w = standalone_fixed_row_bytes(desc, shape)?;
                if desc.codec_id == CODEC_BITPACK {
                    let dtype = if desc.logical_type_id == TYPE_FIXED_TENSOR {
                        desc.elem_dtype_id
                    } else {
                        desc.logical_type_id
                    };
                    let bp = BitpackParam::from_wire(desc.codec_param)?;
                    bp.validate_for_dtype(dtype, false)?;
                    let elems_per_row = row_w / primitive_byte_width(dtype).unwrap();
                    if elems_per_row < 8 {
                        return Err(Ldv2Error::InvalidFormat(
                            "unframed BITPACK requires elems_per_row >= 8".into(),
                        ));
                    }
                    let packed_row = checked_bitpack_encoded_len_param(elems_per_row, bp)
                        .ok_or_else(|| {
                            Ldv2Error::InvalidFormat("BITPACK row size overflow".into())
                        })?;
                    let expected_packed = num_rows.checked_mul(packed_row).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("BITPACK data_len overflow".into())
                    })?;
                    if data.len() != expected_packed {
                        return Err(Ldv2Error::InvalidFormat(
                            "unframed BITPACK data_len mismatch".into(),
                        ));
                    }
                    let total_out = num_rows.checked_mul(row_w).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("BITPACK output overflow".into())
                    })?;
                    let mut out = vec![0u8; total_out];
                    if total_out >= 256 * 1024 && num_rows >= 4 {
                        install_or_run_in_ldv2_pool(|| {
                            out.par_chunks_exact_mut(row_w).enumerate().try_for_each(
                                |(r, dst_row)| {
                                    bitpack_decode_into(
                                        dtype,
                                        bp,
                                        &data[r * packed_row..(r + 1) * packed_row],
                                        elems_per_row,
                                        dst_row,
                                    )
                                },
                            )
                        })?;
                    } else {
                        for r in 0..num_rows {
                            bitpack_decode_into(
                                dtype,
                                bp,
                                &data[r * packed_row..(r + 1) * packed_row],
                                elems_per_row,
                                &mut out[r * row_w..(r + 1) * row_w],
                            )?;
                        }
                    }
                    Ok(DecodedValues::Fixed {
                        row_byte_width: row_w,
                        shape: shape.to_vec(),
                        data: out,
                    })
                } else {
                    let expected_len = num_rows.checked_mul(row_w).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("FIXED_WIDTH size overflow".into())
                    })?;
                    if data.len() != expected_len {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "FIXED_WIDTH data_len {} != {expected_len}",
                            data.len(),
                        )));
                    }
                    if desc.logical_type_id == TYPE_FIXED_TENSOR && desc.elem_dtype_id == TYPE_BOOL
                    {
                        validate_bool_bytes(data)?;
                    }
                    Ok(DecodedValues::Fixed {
                        row_byte_width: row_w,
                        shape: shape.to_vec(),
                        data: data.to_vec(),
                    })
                }
            }
            ENC_VARLEN => {
                let offs_raw = self.slice_range(desc.offsets_off, desc.offsets_len)?;
                self.verify_offsets_crc_once(col_idx, offs_raw, desc.offsets_crc32c, "VARLEN")?;
                let offsets = parse_u64_offsets(offs_raw, num_rows, Some(data.len() as u64))?;
                let is_utf8 = desc.logical_type_id == TYPE_UTF8;
                if is_utf8 {
                    for w in offsets.windows(2) {
                        if std::str::from_utf8(&data[w[0] as usize..w[1] as usize]).is_err() {
                            return Err(Ldv2Error::InvalidFormat("invalid UTF-8 row".into()));
                        }
                    }
                }
                Ok(DecodedValues::VarLen {
                    is_utf8,
                    offsets,
                    data: data.to_vec(),
                })
            }
            ENC_LIST_VARLEN | ENC_TEMPORAL_ARRAY => {
                let offs_raw = self.slice_range(desc.offsets_off, desc.offsets_len)?;
                let label = if desc.encoding_id == ENC_TEMPORAL_ARRAY {
                    "TEMPORAL_ARRAY"
                } else {
                    "LIST"
                };
                self.verify_offsets_crc_once(col_idx, offs_raw, desc.offsets_crc32c, label)?;
                let is_var_elem = matches!(desc.elem_dtype_id, TYPE_UTF8 | TYPE_BINARY);
                let k = if desc.encoding_id == ENC_TEMPORAL_ARRAY {
                    2usize
                } else if is_var_elem {
                    (desc.list_depth as usize) + 1
                } else {
                    desc.list_depth as usize
                };
                let mut pos = 0usize;
                let mut prev_count = num_rows;
                let mut levels = Vec::with_capacity(k);
                for li in 0..k {
                    if li > 0 {
                        let aligned = align_up_usize(pos, 64).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("LIST offset align overflow".into())
                        })?;
                        if aligned > offs_raw.len()
                            || offs_raw[pos..aligned].iter().any(|&b| b != 0)
                        {
                            return Err(Ldv2Error::InvalidFormat(
                                "non-zero/truncated LIST offset level padding".into(),
                            ));
                        }
                        pos = aligned;
                    }
                    let byte_len = prev_count
                        .checked_add(1)
                        .and_then(|n| n.checked_mul(8))
                        .ok_or_else(|| Ldv2Error::InvalidFormat("LIST offset overflow".into()))?;
                    let level_end = pos.checked_add(byte_len).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("LIST offset end overflow".into())
                    })?;
                    if level_end > offs_raw.len() {
                        return Err(Ldv2Error::InvalidFormat(
                            "truncated LIST offset level".into(),
                        ));
                    }
                    let expected_end = if li + 1 == k {
                        if is_var_elem {
                            Some(data.len() as u64)
                        } else {
                            let ew = primitive_byte_width(desc.elem_dtype_id).unwrap() as u64;
                            if !(data.len() as u64).is_multiple_of(ew) {
                                return Err(Ldv2Error::InvalidFormat(
                                    "LIST fixed payload length mismatch".into(),
                                ));
                            }
                            Some((data.len() as u64) / ew)
                        }
                    } else {
                        None
                    };
                    let lvl =
                        parse_u64_offsets(&offs_raw[pos..level_end], prev_count, expected_end)?;
                    let last = *lvl.last().unwrap();
                    prev_count = usize::try_from(last).map_err(|_| {
                        Ldv2Error::InvalidFormat("LIST offset exceeds platform usize".into())
                    })?;
                    levels.push(lvl);
                    pos = level_end;
                }
                if pos != offs_raw.len() {
                    return Err(Ldv2Error::InvalidFormat(
                        "trailing bytes in LIST offsets".into(),
                    ));
                }
                if desc.elem_dtype_id == TYPE_BOOL {
                    validate_bool_bytes(data)?;
                } else if desc.elem_dtype_id == TYPE_UTF8 {
                    for w in levels.last().unwrap().windows(2) {
                        if std::str::from_utf8(&data[w[0] as usize..w[1] as usize]).is_err() {
                            return Err(Ldv2Error::InvalidFormat("invalid UTF-8 in LIST".into()));
                        }
                    }
                }
                if desc.encoding_id == ENC_TEMPORAL_ARRAY {
                    let frame_offsets = levels.pop().unwrap();
                    let clip_offsets = levels.pop().unwrap();
                    Ok(DecodedValues::TemporalArray {
                        clip_offsets,
                        frame_offsets,
                        data: data.to_vec(),
                    })
                } else {
                    Ok(DecodedValues::ListVarLen {
                        elem_dtype_id: desc.elem_dtype_id,
                        list_depth: desc.list_depth,
                        offset_levels: levels,
                        data: data.to_vec(),
                    })
                }
            }
            ENC_VAR_TENSOR => {
                let offs_raw = self.slice_range(desc.offsets_off, desc.offsets_len)?;
                self.verify_offsets_crc_once(col_idx, offs_raw, desc.offsets_crc32c, "VAR_TENSOR")?;
                let ndim = shape.len();
                let sub_byte = is_sub_byte_dtype(desc.elem_dtype_id);
                let total_elems: u64 = if sub_byte {
                    (data.len() as u64) * 2
                } else {
                    let elem_w = primitive_byte_width(desc.elem_dtype_id).unwrap();
                    if !data.len().is_multiple_of(elem_w) {
                        return Err(Ldv2Error::InvalidFormat(
                            "VAR_TENSOR payload not multiple of elem width".into(),
                        ));
                    }
                    (data.len() / elem_w) as u64
                };
                let off_bytes = num_rows
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(8))
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat("VAR_TENSOR offsets overflow".into())
                    })?;
                let shapes_start = align_up_usize(off_bytes, 64).ok_or_else(|| {
                    Ldv2Error::InvalidFormat("VAR_TENSOR shapes align overflow".into())
                })?;
                let shapes_bytes = num_rows
                    .checked_mul(ndim)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| Ldv2Error::InvalidFormat("VAR_TENSOR shapes overflow".into()))?;
                let total_offs = shapes_start.checked_add(shapes_bytes).ok_or_else(|| {
                    Ldv2Error::InvalidFormat("VAR_TENSOR total offs overflow".into())
                })?;
                if total_offs != offs_raw.len() {
                    return Err(Ldv2Error::InvalidFormat(
                        "VAR_TENSOR offsets_len mismatch".into(),
                    ));
                }
                if offs_raw[off_bytes..shapes_start].iter().any(|&b| b != 0) {
                    return Err(Ldv2Error::InvalidFormat(
                        "non-zero padding between VAR_TENSOR offsets and shapes".into(),
                    ));
                }
                let row_offsets =
                    parse_u64_offsets(&offs_raw[0..off_bytes], num_rows, Some(total_elems))?;
                let row_shapes: Vec<u32> = offs_raw[shapes_start..shapes_start + shapes_bytes]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                validate_var_tensor_rows(
                    desc.elem_dtype_id,
                    shape,
                    &row_offsets,
                    &row_shapes,
                    validity,
                )?;
                if desc.elem_dtype_id == TYPE_BOOL {
                    validate_bool_bytes(data)?;
                }
                Ok(DecodedValues::VarTensor {
                    elem_dtype_id: desc.elem_dtype_id,
                    shape_dims: shape.to_vec(),
                    row_offsets,
                    row_shapes,
                    data: data.to_vec(),
                })
            }
            ENC_BLOB_REF => {
                let expected = num_rows
                    .checked_mul(BLOB_REF_ROW_SIZE)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("BLOB_REF size overflow".into()))?;
                if data.len() != expected {
                    return Err(Ldv2Error::InvalidFormat(
                        "BLOB_REF data_len mismatch".into(),
                    ));
                }
                let strict = self.header.is_strict_v1_0();
                let mut rows = Vec::with_capacity(num_rows.min(64 * 1024));
                for chunk in data.as_chunks::<BLOB_REF_ROW_SIZE>().0 {
                    rows.push(BlobRefRow::from_le_bytes_ver(chunk, strict)?);
                }
                Ok(DecodedValues::BlobRef(rows))
            }
            ENC_VIDEO_SEGMENT => {
                let expected = num_rows
                    .checked_mul(VIDEO_SEGMENT_ROW_SIZE)
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat("VIDEO_SEGMENT size overflow".into())
                    })?;
                if data.len() != expected {
                    return Err(Ldv2Error::InvalidFormat(
                        "VIDEO_SEGMENT data_len mismatch".into(),
                    ));
                }
                let strict = self.header.is_strict_v1_0();
                let mut rows = Vec::with_capacity(num_rows.min(64 * 1024));
                for chunk in data.as_chunks::<VIDEO_SEGMENT_ROW_SIZE>().0 {
                    rows.push(VideoSegmentRow::from_le_bytes_ver(chunk, strict)?);
                }
                Ok(DecodedValues::VideoSegment(rows))
            }
            _ => Err(Ldv2Error::InvalidFormat(format!(
                "encoding_id {} cannot be unframed",
                desc.encoding_id
            ))),
        }
    }

    fn decode_framed_column_full(
        &self,
        desc: &ColumnDescriptor,
        shape: &[u32],
        validity: Option<&[u8]>,
    ) -> Ldv2Result<DecodedValues> {
        let frames = self.read_column_frame_table(desc)?;
        let num_rows = self.header.num_rows as usize;
        let max_safe_alloc = frames
            .len()
            .saturating_mul(self.max_frame_alloc)
            .min(MAX_FRAMED_DECODE_BYTES);
        let total_uncomp_est = frames.iter().try_fold(0usize, |acc, fd| {
            acc.checked_add(fd.uncomp_len as usize).ok_or_else(|| {
                Ldv2Error::InvalidFormat("framed column total uncomp_len overflow".into())
            })
        })?;
        if total_uncomp_est > MAX_FRAMED_DECODE_BYTES {
            return Err(Ldv2Error::InvalidFormat(format!(
                "column {} framed uncomp_len {total_uncomp_est} exceeds cap ({MAX_FRAMED_DECODE_BYTES})",
                desc.column_id
            )));
        }
        let decode_all_frames = || -> Ldv2Result<Vec<Vec<u8>>> {
            if frames.len() >= 2 && total_uncomp_est >= 64 * 1024 {
                install_or_run_in_ldv2_pool(|| {
                    frames
                        .par_iter()
                        .enumerate()
                        .map(|(fi, fd)| self.decode_column_frame(desc, fi, fd))
                        .collect()
                })
            } else {
                frames
                    .iter()
                    .enumerate()
                    .map(|(fi, fd)| self.decode_column_frame(desc, fi, fd))
                    .collect()
            }
        };

        match desc.encoding_id {
            ENC_FIXED_WIDTH => {
                if desc.logical_type_id == TYPE_BOOL {
                    let decoded_frames = decode_all_frames()?;
                    let mut out =
                        Vec::with_capacity(num_rows.min(max_safe_alloc.saturating_mul(8)));
                    for (fd, fbytes) in frames.iter().zip(decoded_frames) {
                        let expected = bitmap_bytes(fd.row_count);
                        if fbytes.len() != expected {
                            return Err(Ldv2Error::InvalidFormat(
                                "framed BOOL bitmap length mismatch".into(),
                            ));
                        }
                        validate_trailing_bitmap_zero_reader(&fbytes, fd.row_count)?;
                        out.extend_from_slice(&unpack_bitmap_to_u8(&fbytes, fd.row_count as usize));
                    }
                    return Ok(DecodedValues::Fixed {
                        row_byte_width: 1,
                        shape: shape.to_vec(),
                        data: out,
                    });
                }
                let row_w = standalone_fixed_row_bytes(desc, shape)?;
                let total_bytes = num_rows.checked_mul(row_w).ok_or_else(|| {
                    Ldv2Error::InvalidFormat("framed FIXED_WIDTH size overflow".into())
                })?;
                if (desc.uncompressed_bytes > 0 && (total_bytes as u64) > desc.uncompressed_bytes)
                    || total_bytes > MAX_FRAMED_DECODE_BYTES
                {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "column {} framed FIXED_WIDTH decoded size {total_bytes} exceeds limit (uncompressed_bytes={}, max={MAX_FRAMED_DECODE_BYTES})",
                        desc.column_id, desc.uncompressed_bytes
                    )));
                }
                let check_bool_tensor =
                    desc.logical_type_id == TYPE_FIXED_TENSOR && desc.elem_dtype_id == TYPE_BOOL;
                let can_direct_write = total_bytes <= max_safe_alloc
                    && frames.iter().try_fold(0usize, |acc, fd| {
                        let b = (fd.row_count as usize).checked_mul(row_w)?;
                        if b == (fd.uncomp_len as usize) && b <= self.max_frame_alloc {
                            acc.checked_add(b)
                        } else {
                            None
                        }
                    }) == Some(total_bytes);

                if can_direct_write {
                    let mut out = vec![0u8; total_bytes];
                    let mut slices: Vec<&mut [u8]> = Vec::with_capacity(frames.len());
                    let mut rest = out.as_mut_slice();
                    for fd in &frames {
                        let len = (fd.row_count as usize) * row_w;
                        let (head, tail) = rest.split_at_mut(len);
                        slices.push(head);
                        rest = tail;
                    }
                    if frames.len() >= 2 && total_uncomp_est >= 64 * 1024 {
                        install_or_run_in_ldv2_pool(|| {
                            frames
                                .par_iter()
                                .enumerate()
                                .zip(slices.into_par_iter())
                                .try_for_each(|((fi, fd), dst)| {
                                    self.decode_column_frame_into(desc, fi, fd, dst)?;
                                    if check_bool_tensor {
                                        validate_bool_bytes(dst)?;
                                    }
                                    Ok::<(), Ldv2Error>(())
                                })
                        })?;
                    } else {
                        for ((fi, fd), dst) in frames.iter().enumerate().zip(slices) {
                            self.decode_column_frame_into(desc, fi, fd, dst)?;
                            if check_bool_tensor {
                                validate_bool_bytes(dst)?;
                            }
                        }
                    }
                    return Ok(DecodedValues::Fixed {
                        row_byte_width: row_w,
                        shape: shape.to_vec(),
                        data: out,
                    });
                }

                let decoded_frames = decode_all_frames()?;
                let mut out = Vec::with_capacity(total_bytes.min(max_safe_alloc));
                for (fd, fbytes) in frames.iter().zip(decoded_frames) {
                    let expected = (fd.row_count as usize).checked_mul(row_w).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("framed FIXED_WIDTH frame overflow".into())
                    })?;
                    if fbytes.len() != expected {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "framed FIXED_WIDTH len {} != expected {expected}",
                            fbytes.len()
                        )));
                    }
                    if check_bool_tensor {
                        validate_bool_bytes(&fbytes)?;
                    }
                    out.extend_from_slice(&fbytes);
                }
                Ok(DecodedValues::Fixed {
                    row_byte_width: row_w,
                    shape: shape.to_vec(),
                    data: out,
                })
            }
            ENC_VARLEN => {
                let is_utf8 = desc.logical_type_id == TYPE_UTF8;
                let est_payload: usize = frames
                    .iter()
                    .map(|fd| {
                        (fd.uncomp_len as usize)
                            .saturating_sub((fd.row_count as usize + 1).saturating_mul(4))
                    })
                    .fold(0usize, |a, b| a.saturating_add(b))
                    .min(max_safe_alloc);
                let decoded_frames = decode_all_frames()?;
                let mut out_offs =
                    Vec::with_capacity(num_rows.saturating_add(1).min(max_safe_alloc / 4 + 1));
                out_offs.push(0u64);
                let mut out_data = Vec::with_capacity(est_payload);
                for (fd, fbytes) in frames.iter().zip(decoded_frames) {
                    let rc = fd.row_count as usize;
                    let hdr_len = rc
                        .checked_add(1)
                        .and_then(|n| n.checked_mul(4))
                        .ok_or_else(|| {
                            Ldv2Error::InvalidFormat("framed VARLEN header overflow".into())
                        })?;
                    if fbytes.len() < hdr_len {
                        return Err(Ldv2Error::InvalidFormat("truncated framed VARLEN".into()));
                    }
                    let pay = &fbytes[hdr_len..];
                    let rel_offs =
                        parse_u32_offsets(&fbytes[..hdr_len], rc, Some(pay.len() as u32))?;
                    let base = out_data.len() as u64;
                    if is_utf8 {
                        for w in rel_offs.windows(2) {
                            if std::str::from_utf8(&pay[w[0] as usize..w[1] as usize]).is_err() {
                                return Err(Ldv2Error::InvalidFormat(
                                    "invalid UTF-8 in framed VARLEN".into(),
                                ));
                            }
                        }
                    }
                    out_data.extend_from_slice(pay);
                    for &o in &rel_offs[1..] {
                        out_offs.push(base + (o as u64));
                    }
                }
                Ok(DecodedValues::VarLen {
                    is_utf8,
                    offsets: out_offs,
                    data: out_data,
                })
            }
            ENC_LIST_VARLEN | ENC_TEMPORAL_ARRAY => {
                let is_var_elem = matches!(desc.elem_dtype_id, TYPE_UTF8 | TYPE_BINARY);
                let k = if desc.encoding_id == ENC_TEMPORAL_ARRAY {
                    2usize
                } else if is_var_elem {
                    (desc.list_depth as usize) + 1
                } else {
                    desc.list_depth as usize
                };
                let elem_w = if is_var_elem {
                    1usize
                } else {
                    primitive_byte_width(desc.elem_dtype_id).unwrap()
                };
                let mut merged_levels: Vec<Vec<u64>> = (0..k).map(|_| vec![0u64]).collect();
                let mut out_data = Vec::new();
                let decoded_frames = decode_all_frames()?;
                for (fd, fbytes) in frames.iter().zip(decoded_frames) {
                    let mut pos = 0usize;
                    let mut prev_count = fd.row_count as usize;
                    let mut frame_levels = Vec::with_capacity(k);
                    for _ in 0..k {
                        let byte_len = prev_count
                            .checked_add(1)
                            .and_then(|n| n.checked_mul(4))
                            .ok_or_else(|| {
                                Ldv2Error::InvalidFormat("framed LIST offset overflow".into())
                            })?;
                        let level_end = pos.checked_add(byte_len).ok_or_else(|| {
                            Ldv2Error::InvalidFormat("framed LIST offset end overflow".into())
                        })?;
                        if level_end > fbytes.len() {
                            return Err(Ldv2Error::InvalidFormat(
                                "truncated framed LIST offsets".into(),
                            ));
                        }
                        let lvl = parse_u32_offsets(&fbytes[pos..level_end], prev_count, None)?;
                        prev_count = *lvl.last().unwrap() as usize;
                        frame_levels.push(lvl);
                        pos = level_end;
                    }
                    let pay_start = align_up_usize(pos, 8).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("framed LIST align overflow".into())
                    })?;
                    if pay_start > fbytes.len() || fbytes[pos..pay_start].iter().any(|&b| b != 0) {
                        return Err(Ldv2Error::InvalidFormat(
                            "non-zero/truncated framed LIST 8B alignment padding".into(),
                        ));
                    }
                    let pay = &fbytes[pay_start..];
                    let expected_pay = prev_count.checked_mul(elem_w).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("framed LIST payload overflow".into())
                    })?;
                    if pay.len() != expected_pay {
                        return Err(Ldv2Error::InvalidFormat(
                            "framed LIST payload byte length mismatch".into(),
                        ));
                    }
                    if desc.elem_dtype_id == TYPE_BOOL {
                        validate_bool_bytes(pay)?;
                    } else if desc.elem_dtype_id == TYPE_UTF8 {
                        for w in frame_levels.last().unwrap().windows(2) {
                            if std::str::from_utf8(&pay[w[0] as usize..w[1] as usize]).is_err() {
                                return Err(Ldv2Error::InvalidFormat(
                                    "invalid UTF-8 in framed LIST".into(),
                                ));
                            }
                        }
                    }
                    for li in 0..k {
                        let base = *merged_levels[li].last().unwrap();
                        for &o in &frame_levels[li][1..] {
                            merged_levels[li].push(base + (o as u64));
                        }
                    }
                    out_data.extend_from_slice(pay);
                }
                if desc.encoding_id == ENC_TEMPORAL_ARRAY {
                    let frame_offsets = merged_levels.pop().unwrap();
                    let clip_offsets = merged_levels.pop().unwrap();
                    Ok(DecodedValues::TemporalArray {
                        clip_offsets,
                        frame_offsets,
                        data: out_data,
                    })
                } else {
                    Ok(DecodedValues::ListVarLen {
                        elem_dtype_id: desc.elem_dtype_id,
                        list_depth: desc.list_depth,
                        offset_levels: merged_levels,
                        data: out_data,
                    })
                }
            }
            ENC_VAR_TENSOR => {
                let ndim = shape.len();
                let sub_byte = is_sub_byte_dtype(desc.elem_dtype_id);
                let elem_w = primitive_byte_width(desc.elem_dtype_id).unwrap_or(0);
                let est_payload: usize = frames
                    .iter()
                    .map(|fd| {
                        let rc = fd.row_count as usize;
                        (fd.uncomp_len as usize)
                            .saturating_sub((rc + 1).saturating_mul(4))
                            .saturating_sub(rc.saturating_mul(ndim).saturating_mul(4))
                    })
                    .fold(0usize, |a, b| a.saturating_add(b))
                    .min(max_safe_alloc);
                let decoded_frames = decode_all_frames()?;
                let mut row_offsets =
                    Vec::with_capacity(num_rows.saturating_add(1).min(max_safe_alloc / 4 + 1));
                row_offsets.push(0u64);
                let mut row_shapes =
                    Vec::with_capacity(num_rows.saturating_mul(ndim).min(max_safe_alloc / 4 + 1));
                let mut out_data = Vec::with_capacity(est_payload);
                for (fd, fbytes) in frames.iter().zip(decoded_frames) {
                    let rc = fd.row_count as usize;
                    let off_bytes = rc
                        .checked_add(1)
                        .and_then(|n| n.checked_mul(4))
                        .ok_or_else(|| {
                            Ldv2Error::InvalidFormat("framed VAR_TENSOR offsets overflow".into())
                        })?;
                    let shape_bytes = rc
                        .checked_mul(ndim)
                        .and_then(|n| n.checked_mul(4))
                        .ok_or_else(|| {
                            Ldv2Error::InvalidFormat("framed VAR_TENSOR shapes overflow".into())
                        })?;
                    let hdr_end = off_bytes.checked_add(shape_bytes).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("framed VAR_TENSOR header overflow".into())
                    })?;
                    let pay_start = align_up_usize(hdr_end, 8).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("framed VAR_TENSOR align overflow".into())
                    })?;
                    if pay_start > fbytes.len()
                        || fbytes[hdr_end..pay_start].iter().any(|&b| b != 0)
                    {
                        return Err(Ldv2Error::InvalidFormat(
                            "truncated/non-zero padding in framed VAR_TENSOR".into(),
                        ));
                    }
                    let pay = &fbytes[pay_start..];
                    let frame_elems: u32 = if sub_byte {
                        u32::try_from(pay.len().saturating_mul(2)).map_err(|_| {
                            Ldv2Error::InvalidFormat(
                                "framed 4-bit VAR_TENSOR elem count overflow".into(),
                            )
                        })?
                    } else {
                        if !pay.len().is_multiple_of(elem_w) {
                            return Err(Ldv2Error::InvalidFormat(
                                "framed VAR_TENSOR payload not multiple of elem width".into(),
                            ));
                        }
                        (pay.len() / elem_w) as u32
                    };
                    let rel_offs = parse_u32_offsets(&fbytes[..off_bytes], rc, Some(frame_elems))?;
                    let base = *row_offsets.last().unwrap();
                    for &o in &rel_offs[1..] {
                        row_offsets.push(base + (o as u64));
                    }
                    for c in fbytes[off_bytes..hdr_end].as_chunks::<4>().0 {
                        row_shapes.push(u32::from_le_bytes(*c));
                    }
                    if desc.elem_dtype_id == TYPE_BOOL {
                        validate_bool_bytes(pay)?;
                    }
                    out_data.extend_from_slice(pay);
                }
                validate_var_tensor_rows(
                    desc.elem_dtype_id,
                    shape,
                    &row_offsets,
                    &row_shapes,
                    validity,
                )?;
                Ok(DecodedValues::VarTensor {
                    elem_dtype_id: desc.elem_dtype_id,
                    shape_dims: shape.to_vec(),
                    row_offsets,
                    row_shapes,
                    data: out_data,
                })
            }
            ENC_BLOB_REF => {
                let strict = self.header.is_strict_v1_0();
                let mut rows = Vec::with_capacity(num_rows.min(64 * 1024));
                for (fi, fd) in frames.iter().enumerate() {
                    let fbytes = self.decode_column_frame(desc, fi, fd)?;
                    let expected = (fd.row_count as usize)
                        .checked_mul(BLOB_REF_ROW_SIZE)
                        .ok_or_else(|| {
                            Ldv2Error::InvalidFormat("framed BLOB_REF overflow".into())
                        })?;
                    if fbytes.len() != expected {
                        return Err(Ldv2Error::InvalidFormat(
                            "framed BLOB_REF byte len mismatch".into(),
                        ));
                    }
                    for c in fbytes.as_chunks::<BLOB_REF_ROW_SIZE>().0 {
                        rows.push(BlobRefRow::from_le_bytes_ver(c, strict)?);
                    }
                }
                Ok(DecodedValues::BlobRef(rows))
            }
            ENC_VIDEO_SEGMENT => {
                let strict = self.header.is_strict_v1_0();
                let mut rows = Vec::with_capacity(num_rows.min(64 * 1024));
                for (fi, fd) in frames.iter().enumerate() {
                    let fbytes = self.decode_column_frame(desc, fi, fd)?;
                    let expected = (fd.row_count as usize)
                        .checked_mul(VIDEO_SEGMENT_ROW_SIZE)
                        .ok_or_else(|| {
                            Ldv2Error::InvalidFormat("framed VIDEO_SEGMENT overflow".into())
                        })?;
                    if fbytes.len() != expected {
                        return Err(Ldv2Error::InvalidFormat(
                            "framed VIDEO_SEGMENT byte len mismatch".into(),
                        ));
                    }
                    for c in fbytes.as_chunks::<VIDEO_SEGMENT_ROW_SIZE>().0 {
                        rows.push(VideoSegmentRow::from_le_bytes_ver(c, strict)?);
                    }
                }
                Ok(DecodedValues::VideoSegment(rows))
            }
            ENC_ARROW_PASSTHROUGH => {
                let mut out = Vec::with_capacity(frames.len());
                for (fi, fd) in frames.iter().enumerate() {
                    let fbytes = self.decode_column_frame(desc, fi, fd)?;
                    out.push((fd.row_count, fbytes));
                }
                Ok(DecodedValues::ArrowPassthrough(out))
            }
            _ => Err(Ldv2Error::InvalidFormat(format!(
                "unsupported framed encoding_id {}",
                desc.encoding_id
            ))),
        }
    }

    // =========================================================================
    // Zero-Copy Fast-Path Layout & Batch Accessors (Unencrypted CODEC_NONE)
    // =========================================================================

    /// Returns O(1) mmap layout for an unencrypted, non-nullable, unframed `CODEC_NONE`
    /// fixed-width column (standalone `ENC_FIXED_WIDTH` or packed `ENC_PACKED_GROUP_MEMBER`).
    pub fn fast_fixed_layout(&self, col_name: &str) -> Ldv2Result<Option<FastFixedLayout>> {
        if matches!(self.backing, Backing::Sparse(_)) {
            return Ok(None);
        }
        let Some(&idx) = self.name_to_index.get(col_name) else {
            return Err(Ldv2Error::InvalidArgument(format!(
                "unknown column '{col_name}'"
            )));
        };
        if let Some(&cached) = self.fast_fixed_cache[idx].get() {
            return Ok(cached);
        }
        let desc = &self.columns[idx];
        let num_rows = self.header.num_rows as usize;
        if num_rows == 0
            || desc.is_encrypted()
            || desc.is_nullable()
            || desc.logical_type_id == TYPE_BOOL
            || (desc.logical_type_id == TYPE_FIXED_TENSOR && desc.elem_dtype_id == TYPE_BOOL)
        {
            let _ = self.fast_fixed_cache[idx].set(None);
            return Ok(None);
        }
        let file_len = self.backing.as_slice().len();
        let (base_off, row_stride, elem_width, span_end, group_idx) = match desc.encoding_id {
            ENC_FIXED_WIDTH => {
                if desc.codec_id != CODEC_NONE || desc.is_framed() {
                    let _ = self.fast_fixed_cache[idx].set(None);
                    return Ok(None);
                }
                let shape = self.column_shape(desc);
                let w = if desc.logical_type_id == TYPE_FIXED_TENSOR {
                    let mut n = 1usize;
                    for &d in &shape {
                        n = n.saturating_mul(d as usize);
                    }
                    tensor_row_byte_width(desc.elem_dtype_id, n).unwrap_or(0)
                } else {
                    primitive_byte_width(desc.logical_type_id).unwrap_or(0)
                };
                if w == 0 {
                    let _ = self.fast_fixed_cache[idx].set(None);
                    return Ok(None);
                }
                let d_end = (desc.data_off as usize)
                    .checked_add(desc.data_len as usize)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("column data span overflow".into()))?;
                (desc.data_off as usize, w, w, d_end, None)
            }
            ENC_PACKED_GROUP_MEMBER => {
                let Ok(gi) = self.group_index_for_id(desc.group_id) else {
                    let _ = self.fast_fixed_cache[idx].set(None);
                    return Ok(None);
                };
                let Some(g) = self.groups.get(gi) else {
                    let _ = self.fast_fixed_cache[idx].set(None);
                    return Ok(None);
                };
                if g.is_encrypted() || g.codec_id != CODEC_NONE || g.is_framed() {
                    let _ = self.fast_fixed_cache[idx].set(None);
                    return Ok(None);
                }
                let shape = self.column_shape(desc);
                let w = if desc.logical_type_id == TYPE_FIXED_TENSOR {
                    let mut n = 1usize;
                    for &d in &shape {
                        n = n.saturating_mul(d as usize);
                    }
                    tensor_row_byte_width(desc.elem_dtype_id, n).unwrap_or(0)
                } else {
                    primitive_byte_width(desc.logical_type_id).unwrap_or(0)
                };
                if w == 0 {
                    let _ = self.fast_fixed_cache[idx].set(None);
                    return Ok(None);
                }
                let base = (g.data_off as usize)
                    .checked_add(desc.group_field_off as usize)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("group offset overflow".into()))?;
                let g_end = (g.data_off as usize)
                    .checked_add(g.data_len as usize)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("group data span overflow".into()))?;
                (base, g.row_stride as usize, w, g_end, Some(gi))
            }
            _ => {
                let _ = self.fast_fixed_cache[idx].set(None);
                return Ok(None);
            }
        };
        let last_end = base_off
            .checked_add(
                (num_rows - 1)
                    .checked_mul(row_stride)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("stride overflow".into()))?,
            )
            .and_then(|v| v.checked_add(elem_width))
            .ok_or_else(|| Ldv2Error::InvalidFormat("fixed layout overflow".into()))?;
        if last_end > span_end || span_end > file_len {
            return Err(Ldv2Error::InvalidFormat(
                "fixed column extends past descriptor span or EOF".into(),
            ));
        }
        let layout = FastFixedLayout {
            base_off,
            row_stride,
            elem_width,
            logical_type_id: desc.logical_type_id,
            col_idx: idx,
            group_idx,
        };
        let _ = self.fast_fixed_cache[idx].set(Some(layout));
        Ok(Some(layout))
    }

    /// Verifies the stripe CRC32C(s) covering `row_idx` for a pre-resolved `FastFixedLayout`.
    #[inline]
    pub fn verify_fast_fixed_row(
        &self,
        layout: &FastFixedLayout,
        row_idx: usize,
    ) -> Ldv2Result<()> {
        let num_rows = self.header.num_rows as usize;
        if row_idx >= num_rows {
            return Err(Ldv2Error::InvalidArgument(format!(
                "row index {row_idx} out of range (num_rows={num_rows})"
            )));
        }
        let rel_off = row_idx
            .checked_mul(layout.row_stride)
            .ok_or_else(|| Ldv2Error::InvalidFormat("fixed row offset overflow".into()))?;
        let rel_end = rel_off
            .checked_add(layout.row_stride)
            .ok_or_else(|| Ldv2Error::InvalidFormat("fixed row end overflow".into()))?;
        if let Some(gi) = layout.group_idx {
            let g = self.groups.get(gi).ok_or_else(|| {
                Ldv2Error::InvalidFormat(format!("group index {gi} out of bounds"))
            })?;
            if g.has_stripe_crcs() {
                let g_data = self.slice_range(g.data_off, g.data_len)?;
                self.verify_group_stripes_for_range(gi, g, g_data, rel_off, rel_end)?;
            }
        } else {
            let desc = self.columns.get(layout.col_idx).ok_or_else(|| {
                Ldv2Error::InvalidFormat(format!("column index {} out of bounds", layout.col_idx))
            })?;
            if desc.has_stripe_crcs() {
                let c_data = self.slice_range(desc.data_off, desc.data_len)?;
                self.verify_col_stripes_for_range(layout.col_idx, desc, c_data, rel_off, rel_end)?;
            }
        }
        Ok(())
    }

    /// Copies `row_indices` using a pre-resolved `FastFixedLayout` directly into `dst` (GIL-free),
    /// avoiding duplicate column lookup + layout validation.
    pub fn take_fixed_bytes_into_layout(
        &self,
        layout: &FastFixedLayout,
        row_indices: &[usize],
        dst: &mut [u8],
    ) -> Ldv2Result<()> {
        let num_rows = self.header.num_rows as usize;
        let needed = row_indices
            .len()
            .checked_mul(layout.elem_width)
            .ok_or_else(|| Ldv2Error::InvalidArgument("batch byte size overflow".into()))?;
        if dst.len() < needed {
            return Err(Ldv2Error::InvalidArgument(format!(
                "destination buffer too small: {} < {needed}",
                dst.len()
            )));
        }
        let src = self.backing.as_slice();
        let w = layout.elem_width;
        let stride = layout.row_stride;
        let base = layout.base_off;
        for &r in row_indices {
            if r >= num_rows {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "row index {r} out of range (num_rows={num_rows})"
                )));
            }
        }
        let verify_range = |src_off: usize, len: usize| -> Ldv2Result<()> {
            if len == 0 {
                return Ok(());
            }
            if let Some(gi) = layout.group_idx {
                let g = self.groups.get(gi).ok_or_else(|| {
                    Ldv2Error::InvalidFormat(format!("group index {gi} out of bounds"))
                })?;
                if g.has_stripe_crcs() {
                    let g_off = g.data_off as usize;
                    let g_data = self.slice_range(g.data_off, g.data_len)?;
                    let rel_s = src_off.checked_sub(g_off).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("fixed group range underflow".into())
                    })?;
                    self.verify_group_stripes_for_range(gi, g, g_data, rel_s, rel_s + len)?;
                }
            } else {
                let desc = self.columns.get(layout.col_idx).ok_or_else(|| {
                    Ldv2Error::InvalidFormat(format!(
                        "column index {} out of bounds",
                        layout.col_idx
                    ))
                })?;
                if desc.has_stripe_crcs() {
                    let c_off = desc.data_off as usize;
                    let c_data = self.slice_range(desc.data_off, desc.data_len)?;
                    let rel_s = src_off.checked_sub(c_off).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("fixed column range underflow".into())
                    })?;
                    self.verify_col_stripes_for_range(
                        layout.col_idx,
                        desc,
                        c_data,
                        rel_s,
                        rel_s + len,
                    )?;
                }
            }
            Ok(())
        };
        if stride == w && !row_indices.is_empty() {
            // Coalesce contiguous runs into a single memcpy!
            let mut i = 0usize;
            while i < row_indices.len() {
                let start_r = row_indices[i];
                let mut run = 1usize;
                while i + run < row_indices.len() && row_indices[i + run] == start_r + run {
                    run += 1;
                }
                let src_off = base + start_r * w;
                let dst_off = i * w;
                let bytes = run * w;
                verify_range(src_off, bytes)?;
                dst[dst_off..dst_off + bytes].copy_from_slice(&src[src_off..src_off + bytes]);
                i += run;
            }
        } else {
            for (i, &r) in row_indices.iter().enumerate() {
                let src_off = base + r * stride;
                let dst_off = i * w;
                verify_range(src_off, w)?;
                dst[dst_off..dst_off + w].copy_from_slice(&src[src_off..src_off + w]);
            }
        }
        Ok(())
    }

    /// Copies `row_indices` of a fast fixed-width column directly into `dst` (GIL-free).
    /// Returns `Ok(false)` if the column requires general frame/codec/crypto decoding.
    pub fn take_fixed_bytes_into(
        &self,
        col_name: &str,
        row_indices: &[usize],
        dst: &mut [u8],
    ) -> Ldv2Result<bool> {
        let Some(layout) = self.fast_fixed_layout(col_name)? else {
            return Ok(false);
        };
        self.take_fixed_bytes_into_layout(&layout, row_indices, dst)?;
        Ok(true)
    }

    /// Returns O(1) mmap layout for an unencrypted, non-nullable, unframed `CODEC_NONE` `VARLEN` column.
    pub fn fast_varlen_layout(&self, col_name: &str) -> Ldv2Result<Option<FastVarLenLayout>> {
        if matches!(self.backing, Backing::Sparse(_)) {
            return Ok(None);
        }
        let Some(&idx) = self.name_to_index.get(col_name) else {
            return Err(Ldv2Error::InvalidArgument(format!(
                "unknown column '{col_name}'"
            )));
        };
        if let Some(&cached) = self.fast_varlen_cache[idx].get() {
            return Ok(cached);
        }
        let desc = &self.columns[idx];
        let num_rows = self.header.num_rows as usize;
        if num_rows == 0
            || desc.encoding_id != ENC_VARLEN
            || desc.codec_id != CODEC_NONE
            || desc.is_encrypted()
            || desc.is_nullable()
            || desc.is_framed()
        {
            let _ = self.fast_varlen_cache[idx].set(None);
            return Ok(None);
        }
        let file_len = self.backing.as_slice().len();
        let offs_off = desc.offsets_off as usize;
        let offs_len = (num_rows + 1)
            .checked_mul(8)
            .ok_or_else(|| Ldv2Error::InvalidFormat("varlen offs overflow".into()))?;
        let desc_offs_len = desc.offsets_len as usize;
        let data_off = desc.data_off as usize;
        let data_len = desc.data_len as usize;
        if offs_len > desc_offs_len
            || offs_off
                .checked_add(desc_offs_len)
                .is_none_or(|e| e > file_len)
            || data_off.checked_add(data_len).is_none_or(|e| e > file_len)
        {
            return Err(Ldv2Error::InvalidFormat(
                "varlen column extends past descriptor span or EOF".into(),
            ));
        }
        let offs_raw = &self.backing.as_slice()[offs_off..offs_off + desc_offs_len];
        self.verify_offsets_crc_once(idx, offs_raw, desc.offsets_crc32c, "VARLEN")?;
        let layout = FastVarLenLayout {
            offs_off,
            data_off,
            data_len,
            is_utf8: desc.logical_type_id == TYPE_UTF8,
            col_idx: idx,
        };
        let _ = self.fast_varlen_cache[idx].set(Some(layout));
        Ok(Some(layout))
    }

    #[inline]
    pub fn fast_varlen_span(
        &self,
        layout: &FastVarLenLayout,
        row_idx: usize,
    ) -> Ldv2Result<(usize, usize)> {
        let num_rows = self.header.num_rows as usize;
        if row_idx >= num_rows {
            return Err(Ldv2Error::InvalidArgument(format!(
                "row index {row_idx} out of range (num_rows={num_rows})"
            )));
        }
        let raw = self.backing.as_slice();
        let o = layout.offs_off + row_idx * 8;
        let s = u64::from_le_bytes(raw[o..o + 8].try_into().unwrap()) as usize;
        let e = u64::from_le_bytes(raw[o + 8..o + 16].try_into().unwrap()) as usize;
        if e < s || e > layout.data_len {
            return Err(Ldv2Error::InvalidFormat(format!(
                "invalid varlen offset span [{s}, {e}) > {}",
                layout.data_len
            )));
        }
        if s < e {
            let desc = self.columns.get(layout.col_idx).ok_or_else(|| {
                Ldv2Error::InvalidFormat(format!("column index {} out of bounds", layout.col_idx))
            })?;
            if desc.has_stripe_crcs() {
                let data_raw = &raw[layout.data_off..layout.data_off + layout.data_len];
                self.verify_col_stripes_for_range(layout.col_idx, desc, data_raw, s, e)?;
            }
        }
        Ok((layout.data_off + s, e - s))
    }

    /// Returns O(1) mmap layout for an unencrypted, non-nullable, unframed `CODEC_NONE` `LIST<BINARY>` column.
    pub fn fast_list_binary_layout(
        &self,
        col_name: &str,
    ) -> Ldv2Result<Option<FastListBinaryLayout>> {
        if matches!(self.backing, Backing::Sparse(_)) {
            return Ok(None);
        }
        let Some(&idx) = self.name_to_index.get(col_name) else {
            return Err(Ldv2Error::InvalidArgument(format!(
                "unknown column '{col_name}'"
            )));
        };
        if let Some(&cached) = self.fast_list_binary_cache[idx].get() {
            return Ok(cached);
        }
        let desc = &self.columns[idx];
        let num_rows = self.header.num_rows as usize;
        if num_rows == 0
            || desc.encoding_id != ENC_LIST_VARLEN
            || desc.list_depth != 1
            || desc.elem_dtype_id != TYPE_BINARY
            || desc.codec_id != CODEC_NONE
            || desc.is_encrypted()
            || desc.is_nullable()
            || desc.is_framed()
        {
            let _ = self.fast_list_binary_cache[idx].set(None);
            return Ok(None);
        }
        let raw = self.backing.as_slice();
        let file_len = raw.len();
        let lvl0_off = desc.offsets_off as usize;
        let desc_offs_end = lvl0_off
            .checked_add(desc.offsets_len as usize)
            .ok_or_else(|| Ldv2Error::InvalidFormat("list offsets span overflow".into()))?;
        let lvl0_bytes = (num_rows + 1)
            .checked_mul(8)
            .ok_or_else(|| Ldv2Error::InvalidFormat("list lvl0 overflow".into()))?;
        if lvl0_off
            .checked_add(lvl0_bytes)
            .is_none_or(|e| e > desc_offs_end)
            || desc_offs_end > file_len
        {
            return Err(Ldv2Error::InvalidFormat(
                "list lvl0 extends past descriptor span or EOF".into(),
            ));
        }
        self.verify_offsets_crc_once(
            idx,
            &raw[lvl0_off..desc_offs_end],
            desc.offsets_crc32c,
            "LIST",
        )?;
        let total_elems = u64::from_le_bytes(
            raw[lvl0_off + num_rows * 8..lvl0_off + (num_rows + 1) * 8]
                .try_into()
                .unwrap(),
        ) as usize;
        let lvl1_rel = align_up_usize(lvl0_bytes, 64)
            .ok_or_else(|| Ldv2Error::InvalidFormat("list lvl1 align overflow".into()))?;
        let lvl1_off = lvl0_off
            .checked_add(lvl1_rel)
            .ok_or_else(|| Ldv2Error::InvalidFormat("list lvl1 off overflow".into()))?;
        let lvl1_bytes = total_elems
            .checked_add(1)
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(|| Ldv2Error::InvalidFormat("list lvl1 bytes overflow".into()))?;
        let data_off = desc.data_off as usize;
        let data_len = desc.data_len as usize;
        if lvl1_off
            .checked_add(lvl1_bytes)
            .is_none_or(|e| e > desc_offs_end)
            || data_off.checked_add(data_len).is_none_or(|e| e > file_len)
        {
            return Err(Ldv2Error::InvalidFormat(
                "list lvl1/data extends past descriptor span or EOF".into(),
            ));
        }
        let layout = FastListBinaryLayout {
            lvl0_off,
            lvl1_off,
            total_elems,
            data_off,
            data_len,
            col_idx: idx,
        };
        let _ = self.fast_list_binary_cache[idx].set(Some(layout));
        Ok(Some(layout))
    }

    #[inline]
    pub fn fast_list_binary_spans(
        &self,
        layout: &FastListBinaryLayout,
        row_idx: usize,
        out: &mut Vec<(usize, usize)>,
    ) -> Ldv2Result<()> {
        let num_rows = self.header.num_rows as usize;
        if row_idx >= num_rows {
            return Err(Ldv2Error::InvalidArgument(format!(
                "row index {row_idx} out of range (num_rows={num_rows})"
            )));
        }
        let raw = self.backing.as_slice();
        let o0 = layout.lvl0_off + row_idx * 8;
        let e0 = u64::from_le_bytes(raw[o0..o0 + 8].try_into().unwrap()) as usize;
        let e1 = u64::from_le_bytes(raw[o0 + 8..o0 + 16].try_into().unwrap()) as usize;
        if e1 < e0 || e1 > layout.total_elems {
            return Err(Ldv2Error::InvalidFormat("invalid list lvl0 span".into()));
        }
        let desc = self.columns.get(layout.col_idx).ok_or_else(|| {
            Ldv2Error::InvalidFormat(format!("column index {} out of bounds", layout.col_idx))
        })?;
        let verify_stripes = desc.has_stripe_crcs();
        let data_raw = if verify_stripes {
            &raw[layout.data_off..layout.data_off + layout.data_len]
        } else {
            &[]
        };
        out.clear();
        for e in e0..e1 {
            let o1 = layout.lvl1_off + e * 8;
            let b0 = u64::from_le_bytes(raw[o1..o1 + 8].try_into().unwrap()) as usize;
            let b1 = u64::from_le_bytes(raw[o1 + 8..o1 + 16].try_into().unwrap()) as usize;
            if b1 < b0 || b1 > layout.data_len {
                return Err(Ldv2Error::InvalidFormat(
                    "invalid list lvl1 byte span".into(),
                ));
            }
            if verify_stripes && b0 < b1 {
                self.verify_col_stripes_for_range(layout.col_idx, desc, data_raw, b0, b1)?;
            }
            out.push((layout.data_off + b0, b1 - b0));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FastFixedLayout {
    pub base_off: usize,
    pub row_stride: usize,
    pub elem_width: usize,
    pub logical_type_id: u16,
    pub(crate) col_idx: usize,
    pub(crate) group_idx: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
pub struct FastVarLenLayout {
    pub offs_off: usize,
    pub data_off: usize,
    pub data_len: usize,
    pub is_utf8: bool,
    pub(crate) col_idx: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct FastListBinaryLayout {
    pub lvl0_off: usize,
    pub lvl1_off: usize,
    pub total_elems: usize,
    pub data_off: usize,
    pub data_len: usize,
    pub(crate) col_idx: usize,
}

// =============================================================================
// Validation & Utility Helpers
// =============================================================================

fn parse_user_metadata(payload: &[u8]) -> Ldv2Result<Vec<(String, String)>> {
    if payload.len() < 4 {
        return Err(Ldv2Error::InvalidFormat("truncated USER_METADATA".into()));
    }
    let count = u32::from_le_bytes(payload[0..4].try_into().unwrap());
    if count > MAX_USER_METADATA_COUNT {
        return Err(Ldv2Error::InvalidFormat(format!(
            "USER_METADATA count {count} exceeds {MAX_USER_METADATA_COUNT}"
        )));
    }
    let mut pos = 4usize;
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        if pos + 8 > payload.len() {
            return Err(Ldv2Error::InvalidFormat(
                "truncated USER_METADATA entry header".into(),
            ));
        }
        let klen = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
        let vlen = u32::from_le_bytes(payload[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let kend = pos
            .checked_add(klen)
            .ok_or_else(|| Ldv2Error::InvalidFormat("USER_METADATA key overflow".into()))?;
        let vend = kend
            .checked_add(vlen)
            .ok_or_else(|| Ldv2Error::InvalidFormat("USER_METADATA val overflow".into()))?;
        if vend > payload.len() {
            return Err(Ldv2Error::InvalidFormat(
                "truncated USER_METADATA key/val".into(),
            ));
        }
        let k = std::str::from_utf8(&payload[pos..kend])
            .map_err(|_| Ldv2Error::InvalidFormat("invalid UTF-8 key in USER_METADATA".into()))?
            .to_string();
        let v = std::str::from_utf8(&payload[kend..vend])
            .map_err(|_| Ldv2Error::InvalidFormat("invalid UTF-8 val in USER_METADATA".into()))?
            .to_string();
        out.push((k, v));
        pos = vend;
    }
    if pos != payload.len() {
        return Err(Ldv2Error::InvalidFormat(
            "trailing bytes in USER_METADATA".into(),
        ));
    }
    Ok(out)
}

fn expected_packed_member_width(c: &ColumnDescriptor, shape_table: &[u32]) -> Ldv2Result<usize> {
    if is_primitive_scalar(c.logical_type_id) {
        Ok(primitive_byte_width(c.logical_type_id).unwrap())
    } else if c.logical_type_id == TYPE_FIXED_TENSOR {
        let s = (c.shape_off as usize) / 4;
        let shape = &shape_table[s..s + c.shape_ndim as usize];
        let mut prod = 1usize;
        for &d in shape {
            prod = prod
                .checked_mul(d as usize)
                .ok_or_else(|| Ldv2Error::InvalidFormat("tensor shape overflow".into()))?;
        }
        tensor_row_byte_width(c.elem_dtype_id, prod).ok_or_else(|| {
            Ldv2Error::InvalidFormat("bad tensor elem_dtype_id or byte width overflow".into())
        })
    } else {
        Err(Ldv2Error::InvalidFormat(
            "unsupported logical_type_id in PACKED_GROUP_MEMBER".into(),
        ))
    }
}

fn standalone_fixed_row_bytes(desc: &ColumnDescriptor, shape: &[u32]) -> Ldv2Result<usize> {
    if is_primitive_scalar(desc.logical_type_id) {
        Ok(primitive_byte_width(desc.logical_type_id).unwrap())
    } else if desc.logical_type_id == TYPE_FIXED_TENSOR {
        let mut prod = 1usize;
        for &d in shape {
            prod = prod
                .checked_mul(d as usize)
                .ok_or_else(|| Ldv2Error::InvalidFormat("tensor shape overflow".into()))?;
        }
        tensor_row_byte_width(desc.elem_dtype_id, prod).ok_or_else(|| {
            Ldv2Error::InvalidFormat("bad tensor elem_dtype_id or byte width overflow".into())
        })
    } else {
        Err(Ldv2Error::InvalidFormat(
            "unsupported FIXED_WIDTH logical_type_id".into(),
        ))
    }
}

fn validate_all_regions(
    header: &FileHeader,
    footer_off: u64,
    groups: &[ColumnGroupDescriptor],
    columns: &[ColumnDescriptor],
    shape_table: &[u32],
) -> Ldv2Result<()> {
    let align = header.align();
    let num_rows = header.num_rows;

    if num_rows == 0 {
        for g in groups {
            if g.region_off != 0
                || g.region_len != 0
                || g.data_off != 0
                || g.data_len != 0
                || g.frame_table_off != 0
                || g.frame_count != 0
                || g.has_stripe_crcs()
            {
                return Err(Ldv2Error::InvalidFormat(
                    "num_rows == 0 ColumnGroup must zero all offsets/lens/frames".into(),
                ));
            }
        }
        for c in columns {
            if c.encoding_id == ENC_PACKED_GROUP_MEMBER {
                continue;
            }
            if c.region_off != 0
                || c.region_len != 0
                || c.data_off != 0
                || c.data_len != 0
                || c.validity_off != 0
                || c.validity_len != 0
                || c.offsets_off != 0
                || c.offsets_len != 0
                || c.frame_table_off != 0
                || c.frame_count != 0
                || c.has_zone_map()
                || c.has_stripe_crcs()
            {
                return Err(Ldv2Error::InvalidFormat(
                    "num_rows == 0 standalone column must zero all offsets/lens/zone_map/stripes"
                        .into(),
                ));
            }
        }
        return Ok(());
    }

    let mut regions: Vec<(u64, u64)> = Vec::new();

    for g in groups {
        let g_align = if g.align_4k() { 4096u64 } else { align };
        let region_end = g
            .region_off
            .checked_add(g.region_len)
            .ok_or_else(|| Ldv2Error::InvalidFormat("group region overflow".into()))?;
        if g.region_off < FILE_HEADER_SIZE as u64 || region_end > footer_off {
            return Err(Ldv2Error::InvalidFormat(
                "group region outside [64..footer_off)".into(),
            ));
        }
        if g.region_off % g_align != 0 || g.data_off != g.region_off {
            return Err(Ldv2Error::InvalidFormat(
                "group region_off/data_off alignment mismatch".into(),
            ));
        }
        if g.has_stripe_crcs() {
            if g.stripe_shift == STRIPE_SHIFT_INLINE {
                if g.frame_table_off != 0 || g.frame_count != 0 {
                    return Err(Ldv2Error::InvalidFormat(
                        "inline stripe CRC group must have frame_table_off == 0 and frame_count == 0"
                            .into(),
                    ));
                }
            } else if g.frame_table_off == 0 || g.frame_count == 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "striped group with stripe_shift > 0 must have non-empty stripe table".into(),
                ));
            }
        } else if g.stripe_shift != 0 {
            return Err(Ldv2Error::InvalidFormat(
                "non-striped group must have stripe_shift == 0".into(),
            ));
        }
        if (g.is_encrypted() || g.codec_id != CODEC_NONE) && !g.is_framed() {
            return Err(Ldv2Error::InvalidFormat(
                "encrypted or compressed ColumnGroup MUST be framed".into(),
            ));
        }
        if !g.is_framed() {
            let min_group_bytes = (num_rows as u64)
                .checked_mul(g.row_stride as u64)
                .ok_or_else(|| Ldv2Error::InvalidFormat("group byte size overflow".into()))?;
            if g.data_len < min_group_bytes {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "unframed ColumnGroup {} data_len {} < num_rows*row_stride {}",
                    g.group_id, g.data_len, min_group_bytes
                )));
            }
        }
        let data_end = g
            .data_off
            .checked_add(g.data_len)
            .ok_or_else(|| Ldv2Error::InvalidFormat("group data overflow".into()))?;
        let expected_end = if g.frame_table_off != 0 {
            let expected_ft_off = align_up_u64(data_end, 64)
                .ok_or_else(|| Ldv2Error::InvalidFormat("group ft align overflow".into()))?;
            if g.frame_table_off != expected_ft_off {
                return Err(Ldv2Error::InvalidFormat(
                    "group frame_table_off not canonically tightly packed".into(),
                ));
            }
            let ft_len = if g.has_stripe_crcs() {
                (g.frame_count as u64) * 4
            } else {
                (g.frame_count as u64) * (FRAME_DESC_SIZE as u64)
                    + if g.is_encrypted() {
                        GCM_TAG_SIZE as u64
                    } else {
                        0
                    }
            };
            g.frame_table_off
                .checked_add(ft_len)
                .ok_or_else(|| Ldv2Error::InvalidFormat("group ft end overflow".into()))?
        } else {
            data_end
        };
        if expected_end != region_end {
            return Err(Ldv2Error::InvalidFormat(
                "group region_len does not equal exact end of last sub-component".into(),
            ));
        }
        regions.push((g.region_off, region_end));
    }

    for c in columns {
        if c.encoding_id == ENC_PACKED_GROUP_MEMBER {
            continue;
        }
        let c_align = if c.align_4k() { 4096u64 } else { align };
        let region_end = c
            .region_off
            .checked_add(c.region_len)
            .ok_or_else(|| Ldv2Error::InvalidFormat("column region overflow".into()))?;
        if c.region_off < FILE_HEADER_SIZE as u64 || region_end > footer_off {
            return Err(Ldv2Error::InvalidFormat(format!(
                "column {} region outside [64..footer_off)",
                c.column_id
            )));
        }
        if c.region_off % c_align != 0 {
            return Err(Ldv2Error::InvalidFormat(format!(
                "column {} region_off not {c_align}-byte aligned",
                c.column_id
            )));
        }
        if c.has_stripe_crcs() {
            if c.stripe_shift == STRIPE_SHIFT_INLINE {
                if c.frame_table_off != 0 || c.frame_count != 0 {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "inline stripe CRC column {} must have frame_table_off == 0 and frame_count == 0",
                        c.column_id
                    )));
                }
            } else if c.frame_table_off == 0 || c.frame_count == 0 {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "striped column {} with stripe_shift > 0 must have non-empty stripe table",
                    c.column_id
                )));
            }
        } else if c.stripe_shift != 0 {
            return Err(Ldv2Error::InvalidFormat(format!(
                "non-striped column {} must have stripe_shift == 0",
                c.column_id
            )));
        }

        // Canonical tight packing check: validity -> offsets -> data -> frame_table
        let mut cursor = c.region_off;
        let mut has_prev = false;

        if c.is_nullable() {
            if c.validity_off != c.region_off || c.validity_len == 0 {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "column {} nullable validity must start at region_off",
                    c.column_id
                )));
            }
            let min_bm = bitmap_bytes(num_rows) as u64
                + if c.is_encrypted() {
                    GCM_TAG_SIZE as u64
                } else {
                    0
                };
            if c.validity_len < min_bm {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "column {} validity_len {} < required {}",
                    c.column_id, c.validity_len, min_bm
                )));
            }
            cursor = c
                .validity_off
                .checked_add(c.validity_len)
                .ok_or_else(|| Ldv2Error::InvalidFormat("validity end overflow".into()))?;
            has_prev = true;
        } else if c.validity_off != 0 || c.validity_len != 0 {
            return Err(Ldv2Error::InvalidFormat(format!(
                "non-nullable column {} has non-zero validity",
                c.column_id
            )));
        }

        let is_unframed_bitpack = !c.is_encrypted()
            && !c.is_framed()
            && c.encoding_id == ENC_FIXED_WIDTH
            && c.codec_id == CODEC_BITPACK
            && c.logical_type_id != TYPE_BOOL;
        if (c.is_encrypted()
            || (c.codec_id != CODEC_NONE && !is_unframed_bitpack)
            || c.encoding_id == ENC_ARROW_PASSTHROUGH)
            && !c.is_framed()
        {
            return Err(Ldv2Error::InvalidFormat(format!(
                "column {} (encrypted/compressed/arrow) MUST be framed",
                c.column_id
            )));
        }

        if c.offsets_off != 0 {
            if c.is_encrypted() || c.is_framed() {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "framed/encrypted column {} must have offsets_off == 0",
                    c.column_id
                )));
            }
            let expected_offs = if has_prev {
                align_up_u64(cursor, 64)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("offsets_off align overflow".into()))?
            } else {
                c.region_off
            };
            if c.offsets_off != expected_offs || c.offsets_len == 0 {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "column {} offsets_off not canonically tightly packed",
                    c.column_id
                )));
            }
            if matches!(
                c.encoding_id,
                ENC_VARLEN | ENC_LIST_VARLEN | ENC_VAR_TENSOR | ENC_TEMPORAL_ARRAY
            ) {
                let min_offs = ((num_rows as u64) + 1)
                    .checked_mul(8)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("min offsets overflow".into()))?;
                if c.offsets_len < min_offs {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "column {} offsets_len {} < required {}",
                        c.column_id, c.offsets_len, min_offs
                    )));
                }
            }
            cursor = c
                .offsets_off
                .checked_add(c.offsets_len)
                .ok_or_else(|| Ldv2Error::InvalidFormat("offsets end overflow".into()))?;
            has_prev = true;
        } else if c.offsets_len != 0 {
            return Err(Ldv2Error::InvalidFormat(
                "offsets_off == 0 with offsets_len != 0".into(),
            ));
        } else if !c.is_framed()
            && matches!(
                c.encoding_id,
                ENC_VARLEN | ENC_LIST_VARLEN | ENC_VAR_TENSOR | ENC_TEMPORAL_ARRAY
            )
        {
            return Err(Ldv2Error::InvalidFormat(format!(
                "unframed variable-offset column {} missing offsets",
                c.column_id
            )));
        }

        if !c.is_framed() && c.encoding_id == ENC_FIXED_WIDTH {
            let min_data = if c.logical_type_id == TYPE_BOOL {
                bitmap_bytes(num_rows) as u64
            } else {
                let shape_slice = if c.shape_ndim == 0 {
                    &[][..]
                } else {
                    if !c.shape_off.is_multiple_of(4) {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "column {} unaligned shape_off {}",
                            c.column_id, c.shape_off
                        )));
                    }
                    let s0 = (c.shape_off / 4) as usize;
                    let s1 = s0
                        .checked_add(c.shape_ndim as usize)
                        .ok_or_else(|| Ldv2Error::InvalidFormat("shape_off overflow".into()))?;
                    shape_table.get(s0..s1).ok_or_else(|| {
                        Ldv2Error::InvalidFormat(format!(
                            "column {} shape_off out of bounds",
                            c.column_id
                        ))
                    })?
                };
                let row_w = standalone_fixed_row_bytes(c, shape_slice)?;
                if is_unframed_bitpack {
                    let dtype = if c.logical_type_id == TYPE_FIXED_TENSOR {
                        c.elem_dtype_id
                    } else {
                        c.logical_type_id
                    };
                    let bp = BitpackParam::from_wire(c.codec_param)?;
                    bp.validate_for_dtype(dtype, false)?;
                    let elem_w = primitive_byte_width(dtype)
                        .ok_or_else(|| Ldv2Error::InvalidFormat("invalid BITPACK dtype".into()))?;
                    let elems_per_row = row_w / elem_w;
                    if elems_per_row < 8 {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "unframed BITPACK column {} requires elems_per_row >= 8",
                            c.column_id
                        )));
                    }
                    let packed_row = checked_bitpack_encoded_len_param(elems_per_row, bp)
                        .ok_or_else(|| {
                            Ldv2Error::InvalidFormat("BITPACK row size overflow".into())
                        })? as u64;
                    (num_rows as u64).checked_mul(packed_row).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("BITPACK data size overflow".into())
                    })?
                } else {
                    (num_rows as u64).checked_mul(row_w as u64).ok_or_else(|| {
                        Ldv2Error::InvalidFormat("fixed data size overflow".into())
                    })?
                }
            };
            if c.data_len < min_data {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "unframed FIXED_WIDTH column {} data_len {} < required {}",
                    c.column_id, c.data_len, min_data
                )));
            }
        }

        let expected_data_off = if has_prev {
            align_up_u64(cursor, c_align)
                .ok_or_else(|| Ldv2Error::InvalidFormat("data_off align overflow".into()))?
        } else {
            c.region_off
        };
        if c.data_off != expected_data_off {
            return Err(Ldv2Error::InvalidFormat(format!(
                "column {} data_off {} != canonical {}",
                c.column_id, c.data_off, expected_data_off
            )));
        }
        cursor = c
            .data_off
            .checked_add(c.data_len)
            .ok_or_else(|| Ldv2Error::InvalidFormat("data end overflow".into()))?;

        if c.frame_table_off != 0 {
            let expected_ft_off = align_up_u64(cursor, 64)
                .ok_or_else(|| Ldv2Error::InvalidFormat("ft align overflow".into()))?;
            if c.frame_table_off != expected_ft_off {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "column {} frame_table_off not canonically tightly packed",
                    c.column_id
                )));
            }
            let ft_len = if c.has_stripe_crcs() {
                (c.frame_count as u64) * 4
            } else {
                (c.frame_count as u64) * (FRAME_DESC_SIZE as u64)
                    + if c.is_encrypted() {
                        GCM_TAG_SIZE as u64
                    } else {
                        0
                    }
            };
            cursor = c
                .frame_table_off
                .checked_add(ft_len)
                .ok_or_else(|| Ldv2Error::InvalidFormat("ft end overflow".into()))?;
        }

        if cursor != region_end {
            return Err(Ldv2Error::InvalidFormat(format!(
                "column {} region_len {} != canonical {}",
                c.column_id,
                c.region_len,
                cursor - c.region_off
            )));
        }
        regions.push((c.region_off, region_end));
    }

    regions.sort_unstable();
    for w in regions.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(Ldv2Error::InvalidFormat(format!(
                "overlapping regions [{}, {}) and [{}, {})",
                w[0].0, w[0].1, w[1].0, w[1].1
            )));
        }
    }

    Ok(())
}

fn parse_and_validate_frame_table(
    plain: &[u8],
    num_rows: u32,
    data_len: u64,
    parent_encrypted: bool,
    parent_codec_id: u8,
    parent_codec_param: u8,
    bitpack_dtype_id: Option<u16>,
) -> Ldv2Result<Vec<FrameDescriptor>> {
    if !plain.len().is_multiple_of(FRAME_DESC_SIZE) {
        return Err(Ldv2Error::InvalidFormat(
            "frame table byte len not divisible by 32".into(),
        ));
    }
    let count = plain.len() / FRAME_DESC_SIZE;
    if count == 0 {
        return Err(Ldv2Error::InvalidFormat(
            "empty frame table for num_rows > 0".into(),
        ));
    }
    let mut frames = Vec::with_capacity(count);
    let mut expected_row = 0u32;
    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(count);

    for chunk in plain.as_chunks::<FRAME_DESC_SIZE>().0 {
        let fd = FrameDescriptor::from_le_bytes(chunk)?;
        if fd.row_count == 0 {
            return Err(Ldv2Error::InvalidFormat("frame row_count == 0".into()));
        }
        if fd.first_row != expected_row {
            return Err(Ldv2Error::InvalidFormat(format!(
                "frame partition gap/overlap: expected first_row {expected_row}, got {}",
                fd.first_row
            )));
        }
        expected_row = expected_row
            .checked_add(fd.row_count)
            .ok_or_else(|| Ldv2Error::InvalidFormat("frame row sum overflow".into()))?;

        if fd.is_encrypted() != parent_encrypted {
            return Err(Ldv2Error::InvalidFormat(
                "FrameDescriptor encrypted flag disagrees with parent descriptor".into(),
            ));
        }

        let fc = fd.frame_codec_id();
        let fp = fd.frame_codec_param();
        if fc == CODEC_NONE {
            if fp != 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "CODEC_NONE frame must have frame_codec_param == 0".into(),
                ));
            }
            let expected_comp = (fd.uncomp_len as u64)
                + if parent_encrypted {
                    GCM_TAG_SIZE as u64
                } else {
                    0
                };
            if fd.comp_len as u64 != expected_comp {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "CODEC_NONE frame comp_len {} != expected {expected_comp}",
                    fd.comp_len
                )));
            }
        } else {
            if parent_codec_id == CODEC_ADAPTIVE {
                if !is_known_column_codec(fc) || fc == CODEC_ADAPTIVE {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "invalid adaptive frame codec_id {fc}"
                    )));
                }
            } else if fc != parent_codec_id {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "frame codec_id {fc} disagrees with parent codec_id {parent_codec_id}"
                )));
            }
            if fc == CODEC_BITPACK {
                let dtype = bitpack_dtype_id.ok_or_else(|| {
                    Ldv2Error::InvalidFormat("BITPACK frame on non-integer column".into())
                })?;
                let frame_bp = BitpackParam::from_wire(fp)?;
                frame_bp.validate_for_dtype(dtype, false)?;
                if parent_codec_id == CODEC_BITPACK {
                    let parent_bp = BitpackParam::from_wire(parent_codec_param)?;
                    let parent_is_adaptive = parent_bp.bit_width == 0 && !parent_bp.for_mode;
                    if !parent_is_adaptive && fp != parent_codec_param {
                        return Err(Ldv2Error::InvalidFormat(
                            "BITPACK frame codec_param must match non-adaptive parent codec_param"
                                .into(),
                        ));
                    }
                }
            }
        }

        let comp_end = fd
            .comp_off
            .checked_add(fd.comp_len as u64)
            .ok_or_else(|| Ldv2Error::InvalidFormat("frame comp_off overflow".into()))?;
        if comp_end > data_len {
            return Err(Ldv2Error::InvalidFormat(
                "frame span extends past data_len".into(),
            ));
        }
        spans.push((fd.comp_off, comp_end));
        frames.push(fd);
    }

    if expected_row != num_rows {
        return Err(Ldv2Error::InvalidFormat(format!(
            "frames cover {expected_row} rows != num_rows {num_rows}"
        )));
    }

    // Verify compressed spans are pairwise disjoint (blocks overlapping compression bombs)
    spans.sort_unstable();
    for w in spans.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(Ldv2Error::InvalidFormat(
                "overlapping FrameDescriptor compressed spans detected".into(),
            ));
        }
    }

    Ok(frames)
}

/// Single-pass row -> frame mapping + O(1) bitvec deduplication of touched frames.
fn collect_unique_frames_fast(
    frames: &[FrameDescriptor],
    row_indices: &[u32],
) -> Ldv2Result<(Vec<usize>, Vec<usize>)> {
    let mut row_frames = Vec::with_capacity(row_indices.len());
    let mut seen = vec![false; frames.len()];
    let mut needed = Vec::new();
    let mut last_fi = 0usize;
    let mut last_first = frames.first().map_or(0, |f| f.first_row);
    let mut last_end = frames
        .first()
        .map_or(0, |f| last_first.saturating_add(f.row_count));

    for &r in row_indices {
        let fi = if !frames.is_empty() && r >= last_first && r < last_end {
            last_fi
        } else {
            let idx = find_frame_for_row(frames, r)?;
            let f = &frames[idx];
            last_fi = idx;
            last_first = f.first_row;
            last_end = last_first.saturating_add(f.row_count);
            idx
        };
        if !seen[fi] {
            seen[fi] = true;
            needed.push(fi);
        }
        row_frames.push(fi);
    }
    Ok((needed, row_frames))
}

struct PackedMemberSpec {
    stride: usize,
    field_off: usize,
    width: usize,
    is_bool: bool,
}

type PreGroupFrameTables = HashMap<usize, (Vec<FrameDescriptor>, Vec<usize>, Vec<usize>)>;

/// Lookup-optimized store for decoded frames in a single batch take.
/// Uses O(1) direct indexing when `frames.len() <= 512` (zero SipHash overhead) and a
/// sparse `HashMap` for very high frame counts so memory stays O(needed.len()).
enum DecodedFrameStore {
    Dense(Vec<Option<Vec<u8>>>),
    Sparse(HashMap<usize, Vec<u8>>),
}

impl DecodedFrameStore {
    fn with_capacity(total_frames: usize, needed_len: usize) -> Self {
        if total_frames <= 512 {
            let mut slots = Vec::with_capacity(total_frames);
            slots.resize_with(total_frames, || None);
            Self::Dense(slots)
        } else {
            Self::Sparse(HashMap::with_capacity(needed_len))
        }
    }

    #[inline]
    fn insert(&mut self, fi: usize, buf: Vec<u8>) {
        match self {
            Self::Dense(slots) => slots[fi] = Some(buf),
            Self::Sparse(map) => {
                map.insert(fi, buf);
            }
        }
    }

    #[inline]
    fn get(&self, fi: usize) -> &[u8] {
        match self {
            Self::Dense(slots) => slots[fi].as_deref().unwrap_or(&[]),
            Self::Sparse(map) => map[&fi].as_slice(),
        }
    }
}

fn decode_frame_store_opt<F>(
    frames: &[FrameDescriptor],
    needed: &[usize],
    allow_parallel: bool,
    decode_fn: F,
) -> Ldv2Result<DecodedFrameStore>
where
    F: Fn(usize, &FrameDescriptor) -> Ldv2Result<Vec<u8>> + Sync,
{
    let mut store = DecodedFrameStore::with_capacity(frames.len(), needed.len());
    if needed.is_empty() {
        return Ok(store);
    }
    let total_comp_bytes: u64 = needed.iter().map(|&fi| frames[fi].comp_len as u64).sum();
    let use_parallel = allow_parallel && needed.len() >= 2 && total_comp_bytes >= 32 * 1024;
    if use_parallel {
        let decoded: Ldv2Result<Vec<(usize, Vec<u8>)>> = install_or_run_in_ldv2_pool(|| {
            needed
                .par_iter()
                .map(|&fi| Ok((fi, decode_fn(fi, &frames[fi])?)))
                .collect()
        });
        for (fi, buf) in decoded? {
            store.insert(fi, buf);
        }
    } else {
        for &fi in needed {
            store.insert(fi, decode_fn(fi, &frames[fi])?);
        }
    }
    Ok(store)
}

/// Gather fixed-width rows from pre-decoded frame buffers, coalescing consecutive rows within a frame.
#[allow(clippy::too_many_arguments)]
fn gather_fixed_from_frame_store(
    frame_store: &DecodedFrameStore,
    frames: &[FrameDescriptor],
    row_frames: &[usize],
    row_indices: &[u32],
    stride: usize,
    field_off: usize,
    width: usize,
    is_bool: bool,
) -> Ldv2Result<Vec<u8>> {
    let out_cap = row_indices
        .len()
        .checked_mul(width)
        .ok_or_else(|| Ldv2Error::InvalidFormat("output buffer size overflow".into()))?;
    let mut out = Vec::with_capacity(out_cap);
    let mut cached_fi = usize::MAX;
    let mut cached_frame: &[u8] = &[];

    let mut i = 0;
    let n = row_indices.len();
    while i < n {
        let fi = row_frames[i];
        if fi != cached_fi {
            cached_frame = frame_store.get(fi);
            cached_fi = fi;
        }
        let frame_first = frames[fi].first_row;
        let start_r = row_indices[i];
        let mut prev_r = start_r;
        let mut j = i + 1;
        // Coalesce consecutive ascending rows within the same frame ONLY when rows are
        // contiguous (`stride == width && field_off == 0`); strided packed-group members
        // must copy one `width`-byte field slice per row so sibling fields are never included.
        while stride == width
            && field_off == 0
            && j < n
            && row_frames[j] == fi
            && row_indices[j] == prev_r + 1
        {
            prev_r = row_indices[j];
            j += 1;
        }
        let local_start = (start_r - frame_first) as usize;
        let base = local_start * stride + field_off;
        if stride == width && field_off == 0 {
            let run_bytes = (j - i) * width;
            let slice = &cached_frame[base..base + run_bytes];
            if is_bool {
                validate_bool_bytes(slice)?;
            }
            out.extend_from_slice(slice);
        } else {
            for k in i..j {
                let src = base + (k - i) * stride;
                let slice = &cached_frame[src..src + width];
                if is_bool {
                    validate_bool_bytes(slice)?;
                }
                out.extend_from_slice(slice);
            }
        }
        i = j;
    }
    Ok(out)
}

/// Gather unframed fixed-width rows from `raw`, coalescing consecutive ascending row indices
/// into single stripe-verified `extend_from_slice` runs.
#[allow(clippy::too_many_arguments)]
fn gather_unframed_fixed_runs<F>(
    raw: &[u8],
    row_indices: &[u32],
    stride: usize,
    field_off: usize,
    width: usize,
    is_bool: bool,
    label: &str,
    mut verify_range: F,
) -> Ldv2Result<Vec<u8>>
where
    F: FnMut(usize, usize) -> Ldv2Result<()>,
{
    let out_cap = row_indices
        .len()
        .checked_mul(width)
        .ok_or_else(|| Ldv2Error::InvalidFormat("output buffer size overflow".into()))?;
    let mut out = Vec::with_capacity(out_cap);
    let mut i = 0;
    let n = row_indices.len();
    while i < n {
        let start_r = row_indices[i];
        let mut prev_r = start_r;
        let mut j = i + 1;
        // Coalesce consecutive ascending rows ONLY when rows are contiguous in `raw`
        // (`stride == width && field_off == 0`); packed-group members with `stride > width`
        // are strided across sibling fields and must copy one field slice per row.
        while stride == width && field_off == 0 && j < n && row_indices[j] == prev_r + 1 {
            prev_r = row_indices[j];
            j += 1;
        }
        let base = (start_r as usize)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(field_off))
            .ok_or_else(|| Ldv2Error::InvalidFormat(format!("{label} row offset overflow")))?;
        let run_bytes = (j - i - 1) * stride + width;
        let end = base
            .checked_add(run_bytes)
            .ok_or_else(|| Ldv2Error::InvalidFormat(format!("{label} row end overflow")))?;
        if end > raw.len() {
            return Err(Ldv2Error::InvalidFormat(format!(
                "{label} row exceeds data_len"
            )));
        }
        verify_range(base, end)?;
        let slice = &raw[base..end];
        if is_bool {
            validate_bool_bytes(slice)?;
        }
        out.extend_from_slice(slice);
        i = j;
    }
    Ok(out)
}

fn find_frame_for_row(frames: &[FrameDescriptor], row: u32) -> Ldv2Result<usize> {
    match frames.binary_search_by(|fd| {
        if row < fd.first_row {
            std::cmp::Ordering::Greater
        } else if row >= fd.first_row + fd.row_count {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Equal
        }
    }) {
        Ok(i) => Ok(i),
        Err(_) => Err(Ldv2Error::InvalidFormat(format!(
            "row {row} not covered by any frame"
        ))),
    }
}

fn validate_bool_bytes(bytes: &[u8]) -> Ldv2Result<()> {
    if bytes.iter().any(|&b| b > 1) {
        return Err(Ldv2Error::InvalidFormat(
            "invalid BOOL byte > 1 (UB guard)".into(),
        ));
    }
    Ok(())
}

fn validate_trailing_bitmap_zero_reader(bm: &[u8], num_rows: u32) -> Ldv2Result<()> {
    let rem = (num_rows as usize) & 7;
    if rem != 0 && !bm.is_empty() {
        let mask = !((1u8 << rem) - 1);
        if (bm[bm.len() - 1] & mask) != 0 {
            return Err(Ldv2Error::InvalidFormat(
                "non-zero trailing bits in bitmap".into(),
            ));
        }
    }
    Ok(())
}

fn unpack_bitmap_to_u8(bm: &[u8], num_rows: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(num_rows);
    for r in 0..num_rows {
        out.push((bm[r >> 3] >> (r & 7)) & 1);
    }
    out
}

fn parse_u64_offsets(
    raw: &[u8],
    count: usize,
    expected_total: Option<u64>,
) -> Ldv2Result<Vec<u64>> {
    let expected_len = count
        .checked_add(1)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(|| Ldv2Error::InvalidFormat("u64 offsets length overflow".into()))?;
    if raw.len() != expected_len {
        return Err(Ldv2Error::InvalidFormat(format!(
            "u64 offsets byte len {} != {expected_len}",
            raw.len(),
        )));
    }
    let offs: Vec<u64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect();
    if offs[0] != 0 {
        return Err(Ldv2Error::InvalidFormat("offsets[0] != 0".into()));
    }
    for w in offs.windows(2) {
        if w[1] < w[0] {
            return Err(Ldv2Error::InvalidFormat("non-monotonic u64 offsets".into()));
        }
    }
    if let Some(exp) = expected_total {
        if *offs.last().unwrap() != exp {
            return Err(Ldv2Error::InvalidFormat(format!(
                "offsets last {} != expected {exp}",
                offs.last().unwrap()
            )));
        }
    }
    Ok(offs)
}

fn parse_u32_offsets(
    raw: &[u8],
    count: usize,
    expected_total: Option<u32>,
) -> Ldv2Result<Vec<u32>> {
    let expected_len = count
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Ldv2Error::InvalidFormat("u32 offsets length overflow".into()))?;
    if raw.len() != expected_len {
        return Err(Ldv2Error::InvalidFormat(format!(
            "u32 offsets byte len {} != {expected_len}",
            raw.len(),
        )));
    }
    let offs: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if offs[0] != 0 {
        return Err(Ldv2Error::InvalidFormat("u32 offsets[0] != 0".into()));
    }
    for w in offs.windows(2) {
        if w[1] < w[0] {
            return Err(Ldv2Error::InvalidFormat("non-monotonic u32 offsets".into()));
        }
    }
    if let Some(exp) = expected_total {
        if *offs.last().unwrap() != exp {
            return Err(Ldv2Error::InvalidFormat(format!(
                "u32 offsets last {} != expected {exp}",
                offs.last().unwrap()
            )));
        }
    }
    Ok(offs)
}

fn validate_var_tensor_rows(
    elem_dtype_id: u16,
    shape_dims: &[u32],
    row_offsets: &[u64],
    row_shapes: &[u32],
    validity: Option<&[u8]>,
) -> Ldv2Result<()> {
    let ndim = shape_dims.len();
    let num_rows = row_offsets.len() - 1;
    let sub_byte = is_sub_byte_dtype(elem_dtype_id);
    if row_shapes.len() != num_rows * ndim {
        return Err(Ldv2Error::InvalidFormat(
            "VAR_TENSOR row_shapes len mismatch".into(),
        ));
    }
    for r in 0..num_rows {
        let is_valid = validity.map(|v| v[r] == 1).unwrap_or(true);
        let rs = &row_shapes[r * ndim..(r + 1) * ndim];
        let span = row_offsets[r + 1] - row_offsets[r];
        if sub_byte && !span.is_multiple_of(2) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "4-bit VAR_TENSOR row {r} elem span {span} must be even"
            )));
        }
        if !is_valid {
            if rs.iter().any(|&x| x != 0) || span != 0 {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "VAR_TENSOR NULL row {r} must have shape [0..] and 0 elems"
                )));
            }
        } else {
            for (di, &constraint) in shape_dims.iter().enumerate() {
                if constraint > 0 && rs[di] != constraint {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "VAR_TENSOR row {r} dim {di}={} violates static constraint {constraint}",
                        rs[di]
                    )));
                }
            }
            let mut prod: u64 = 1;
            for &d in rs {
                prod = prod
                    .checked_mul(d as u64)
                    .ok_or_else(|| Ldv2Error::InvalidFormat("VAR_TENSOR shape overflow".into()))?;
            }
            if prod != span {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "VAR_TENSOR row {r} shape product {prod} != span {span}"
                )));
            }
        }
    }
    Ok(())
}

fn empty_decoded_values(desc: &ColumnDescriptor, shape: Vec<u32>) -> DecodedValues {
    match desc.encoding_id {
        ENC_PACKED_GROUP_MEMBER => DecodedValues::Fixed {
            row_byte_width: desc.data_len as usize,
            shape,
            data: Vec::new(),
        },
        ENC_FIXED_WIDTH => {
            let row_byte_width = if desc.logical_type_id == TYPE_BOOL {
                1
            } else {
                standalone_fixed_row_bytes(desc, &shape).unwrap_or(0)
            };
            DecodedValues::Fixed {
                row_byte_width,
                shape,
                data: Vec::new(),
            }
        }
        ENC_VARLEN => DecodedValues::VarLen {
            is_utf8: desc.logical_type_id == TYPE_UTF8,
            offsets: vec![0],
            data: Vec::new(),
        },
        ENC_LIST_VARLEN => {
            let is_var = matches!(desc.elem_dtype_id, TYPE_UTF8 | TYPE_BINARY);
            let k = if is_var {
                (desc.list_depth as usize) + 1
            } else {
                desc.list_depth as usize
            };
            DecodedValues::ListVarLen {
                elem_dtype_id: desc.elem_dtype_id,
                list_depth: desc.list_depth,
                offset_levels: (0..k).map(|_| vec![0]).collect(),
                data: Vec::new(),
            }
        }
        ENC_VAR_TENSOR => DecodedValues::VarTensor {
            elem_dtype_id: desc.elem_dtype_id,
            shape_dims: shape,
            row_offsets: vec![0],
            row_shapes: Vec::new(),
            data: Vec::new(),
        },
        ENC_BLOB_REF => DecodedValues::BlobRef(Vec::new()),
        ENC_VIDEO_SEGMENT => DecodedValues::VideoSegment(Vec::new()),
        ENC_TEMPORAL_ARRAY => DecodedValues::TemporalArray {
            clip_offsets: vec![0],
            frame_offsets: vec![0],
            data: Vec::new(),
        },
        ENC_ARROW_PASSTHROUGH => DecodedValues::ArrowPassthrough(Vec::new()),
        _ => unreachable!(),
    }
}

pub(crate) fn slice_decoded_column(
    full: &DecodedColumn,
    row_indices: &[u32],
) -> Ldv2Result<DecodedColumn> {
    for &r in row_indices {
        if (r as usize) >= full.num_rows {
            return Err(Ldv2Error::InvalidArgument(format!(
                "slice_decoded_column row index {r} >= num_rows {}",
                full.num_rows
            )));
        }
    }
    if row_indices.len() == full.num_rows
        && row_indices
            .iter()
            .enumerate()
            .all(|(i, &r)| (r as usize) == i)
    {
        return Ok(full.clone());
    }
    let is_contiguous = !row_indices.is_empty()
        && row_indices
            .windows(2)
            .all(|w| w[0].checked_add(1) == Some(w[1]));

    let validity = full.validity.as_ref().map(|v| {
        if is_contiguous {
            let s = row_indices[0] as usize;
            v[s..s + row_indices.len()].to_vec()
        } else {
            row_indices
                .iter()
                .map(|&r| v[r as usize])
                .collect::<Vec<u8>>()
        }
    });
    let values = match &full.values {
        DecodedValues::Fixed {
            row_byte_width,
            shape,
            data,
        } => {
            let out = if is_contiguous {
                let s = (row_indices[0] as usize)
                    .checked_mul(*row_byte_width)
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat("sliced column start offset overflow".into())
                    })?;
                let len = row_indices
                    .len()
                    .checked_mul(*row_byte_width)
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat("sliced column length overflow".into())
                    })?;
                let end = s.checked_add(len).ok_or_else(|| {
                    Ldv2Error::InvalidFormat("sliced column end offset overflow".into())
                })?;
                data[s..end].to_vec()
            } else {
                let out_cap = row_indices
                    .len()
                    .checked_mul(*row_byte_width)
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat("sliced column buffer size overflow".into())
                    })?;
                let mut out = Vec::with_capacity(out_cap);
                for &r in row_indices {
                    let s = (r as usize) * row_byte_width;
                    out.extend_from_slice(&data[s..s + row_byte_width]);
                }
                out
            };
            DecodedValues::Fixed {
                row_byte_width: *row_byte_width,
                shape: shape.clone(),
                data: out,
            }
        }
        DecodedValues::VarLen {
            is_utf8,
            offsets,
            data,
        } => {
            if is_contiguous {
                let s = row_indices[0] as usize;
                let e = s + row_indices.len();
                let base_off = offsets[s];
                let end_off = offsets[e];
                let mut out_offs = Vec::with_capacity(row_indices.len() + 1);
                for &o in &offsets[s..=e] {
                    out_offs.push(o - base_off);
                }
                let out_data = data[base_off as usize..end_off as usize].to_vec();
                DecodedValues::VarLen {
                    is_utf8: *is_utf8,
                    offsets: out_offs,
                    data: out_data,
                }
            } else {
                let total_bytes: usize = row_indices
                    .iter()
                    .try_fold(0usize, |acc, &r| {
                        let ri = r as usize;
                        let span = (offsets[ri + 1] - offsets[ri]) as usize;
                        acc.checked_add(span)
                    })
                    .ok_or_else(|| {
                        Ldv2Error::InvalidFormat("sliced varlen column size overflow".into())
                    })?;
                let mut out_offs = Vec::with_capacity(row_indices.len() + 1);
                out_offs.push(0u64);
                let mut out_data = Vec::new();
                out_data.try_reserve_exact(total_bytes).map_err(|_| {
                    Ldv2Error::InvalidFormat("sliced varlen column allocation overflow".into())
                })?;
                for &r in row_indices {
                    let ri = r as usize;
                    out_data
                        .extend_from_slice(&data[offsets[ri] as usize..offsets[ri + 1] as usize]);
                    out_offs.push(out_data.len() as u64);
                }
                DecodedValues::VarLen {
                    is_utf8: *is_utf8,
                    offsets: out_offs,
                    data: out_data,
                }
            }
        }
        DecodedValues::BlobRef(rows) => {
            DecodedValues::BlobRef(row_indices.iter().map(|&r| rows[r as usize]).collect())
        }
        DecodedValues::VideoSegment(rows) => {
            DecodedValues::VideoSegment(row_indices.iter().map(|&r| rows[r as usize]).collect())
        }
        DecodedValues::VarTensor {
            elem_dtype_id,
            shape_dims,
            row_offsets,
            row_shapes,
            data,
        } => {
            let ndim = shape_dims.len();
            let sub_byte = is_sub_byte_dtype(*elem_dtype_id);
            let elem_w = primitive_byte_width(*elem_dtype_id).unwrap_or(0);
            let mut out_offs = Vec::with_capacity(row_indices.len() + 1);
            out_offs.push(0u64);
            let mut out_shapes = Vec::with_capacity(row_indices.len() * ndim);
            let mut out_data = Vec::new();
            for &r in row_indices {
                let ri = r as usize;
                let s = row_offsets[ri] as usize;
                let e = row_offsets[ri + 1] as usize;
                out_shapes.extend_from_slice(&row_shapes[ri * ndim..(ri + 1) * ndim]);
                if sub_byte {
                    out_data.extend_from_slice(&data[s / 2..e / 2]);
                    out_offs.push((out_data.len() * 2) as u64);
                } else {
                    out_data.extend_from_slice(&data[s * elem_w..e * elem_w]);
                    out_offs.push((out_data.len() / elem_w) as u64);
                }
            }
            DecodedValues::VarTensor {
                elem_dtype_id: *elem_dtype_id,
                shape_dims: shape_dims.clone(),
                row_offsets: out_offs,
                row_shapes: out_shapes,
                data: out_data,
            }
        }
        DecodedValues::ListVarLen {
            elem_dtype_id,
            list_depth,
            offset_levels,
            data,
        } => {
            let is_var = matches!(*elem_dtype_id, TYPE_UTF8 | TYPE_BINARY);
            let elem_w = if is_var {
                1usize
            } else {
                primitive_byte_width(*elem_dtype_id).unwrap()
            };
            let k = offset_levels.len();
            let mut out_levels: Vec<Vec<u64>> = (0..k).map(|_| vec![0u64]).collect();
            let mut out_data = Vec::new();
            for &r in row_indices {
                let mut lo = r as usize;
                let mut hi = (r as usize) + 1;
                for li in 0..k {
                    let lvl = &offset_levels[li];
                    let base = *out_levels[li].last().unwrap();
                    let start_val = lvl[lo];
                    for &v in &lvl[(lo + 1)..=hi] {
                        out_levels[li].push(base + (v - start_val));
                    }
                    lo = lvl[lo] as usize;
                    hi = lvl[hi] as usize;
                }
                out_data.extend_from_slice(&data[lo * elem_w..hi * elem_w]);
            }
            DecodedValues::ListVarLen {
                elem_dtype_id: *elem_dtype_id,
                list_depth: *list_depth,
                offset_levels: out_levels,
                data: out_data,
            }
        }
        DecodedValues::TemporalArray {
            clip_offsets,
            frame_offsets,
            data,
        } => {
            let mut out_clips = vec![0u64];
            let mut out_frames = vec![0u64];
            let mut out_data = Vec::new();
            for &r in row_indices {
                let ri = r as usize;
                let c0 = clip_offsets[ri] as usize;
                let c1 = clip_offsets[ri + 1] as usize;
                let fbase = *out_frames.last().unwrap();
                let fstart = frame_offsets[c0];
                for &fv in &frame_offsets[(c0 + 1)..=c1] {
                    out_frames.push(fbase + (fv - fstart));
                }
                let b0 = frame_offsets[c0] as usize;
                let b1 = frame_offsets[c1] as usize;
                out_data.extend_from_slice(&data[b0..b1]);
                out_clips.push((out_frames.len() - 1) as u64);
            }
            DecodedValues::TemporalArray {
                clip_offsets: out_clips,
                frame_offsets: out_frames,
                data: out_data,
            }
        }
        DecodedValues::ArrowPassthrough(frames) => {
            let is_identity = row_indices.len() == full.num_rows
                && row_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &r)| (r as usize) == i);
            if !is_identity {
                return Err(Ldv2Error::InvalidArgument(
                    "row-level slicing of ENC_ARROW_PASSTHROUGH columns is not supported; read the full column".into(),
                ));
            }
            DecodedValues::ArrowPassthrough(frames.clone())
        }
    };

    Ok(DecodedColumn {
        column_id: full.column_id,
        name: full.name.clone(),
        logical_type_id: full.logical_type_id,
        elem_dtype_id: full.elem_dtype_id,
        num_rows: row_indices.len(),
        validity,
        values,
    })
}
