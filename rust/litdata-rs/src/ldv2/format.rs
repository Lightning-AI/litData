//! Contract 1: LDV2 Binary File Format Wire Structures, Constants, and Invariants.
//!
//! Every `#[repr(C)]` struct matches Contract 1 Rev 10 (Pre-Freeze) byte-for-byte with zero
//! implicit compiler padding (enforced at compile time via `const` assertions) and explicit
//! little-endian encode/decode routines so wire serialization is endian-safe.

use std::fmt;
use std::mem::{offset_of, size_of};

pub const FILE_HEADER_MAGIC: [u8; 4] = *b"LDV2";
pub const FILE_TRAILER_MAGIC: [u8; 4] = *b"2VDL";

pub const FORMAT_MAJOR: u16 = 1;
pub const FORMAT_MINOR: u16 = 0;
/// Encoded version `((major << 8) | minor)` for `min_reader_ver` fields (M4).
pub const FORMAT_VERSION_U16: u16 = (FORMAT_MAJOR << 8) | FORMAT_MINOR; // 0x0100
pub const FOOTER_VERSION: u16 = 1;

pub const FILE_HEADER_SIZE: usize = 64;
pub const FILE_TRAILER_SIZE: usize = 16;
pub const FOOTER_AUTH_TAG_SIZE: usize = 32;
pub const FOOTER_HEADER_SIZE: usize = 16;
pub const TLV_RECORD_HEADER_SIZE: usize = 8;
pub const COLUMN_GROUP_DESC_SIZE: usize = 80;
pub const COLUMN_DESC_SIZE: usize = 176;
pub const FRAME_DESC_SIZE: usize = 32;
pub const BLOB_REF_ROW_SIZE: usize = 48;
pub const VIDEO_SEGMENT_ROW_SIZE: usize = 64;
pub const SIDECAR_PROVENANCE_SIZE: usize = 48;

pub const MAX_FOOTER_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB
pub const MAX_FRAME_COUNT: u32 = 1 << 25; // 2^25 -> frame_table plaintext <= 1 GiB
pub const DEFAULT_MAX_FRAME_UNCOMPRESSED_BYTES: u32 = 64 * 1024 * 1024; // 64 MiB
pub const HARD_MAX_FRAME_UNCOMPRESSED_BYTES: u32 = 256 * 1024 * 1024; // 256 MiB
pub const MAX_USER_METADATA_COUNT: u32 = 4_096;

/// Configurable unframed CRC32C stripe granularity (`2^stripe_shift`, M6).
/// - `0`: inline 4-byte `data_crc32c` stored in `frame_table_crc32c` (no separate stripe table).
/// - `16..=22`: `64 KiB..=4 MiB` stripe table; default `18` (`256 KiB`) matches `NodeCache` blocks.
pub const STRIPE_SHIFT_INLINE: u8 = 0;
pub const STRIPE_SHIFT_MIN: u8 = 16; // 64 KiB
pub const STRIPE_SHIFT_DEFAULT: u8 = 18; // 256 KiB
pub const STRIPE_SHIFT_MAX: u8 = 22; // 4 MiB
pub const STRIPE_SIZE_BYTES: usize = 1usize << STRIPE_SHIFT_DEFAULT; // 256 KiB

#[inline]
pub const fn is_valid_stripe_shift(shift: u8) -> bool {
    shift == STRIPE_SHIFT_INLINE || (shift >= STRIPE_SHIFT_MIN && shift <= STRIPE_SHIFT_MAX)
}

#[inline]
pub const fn stripe_size_for_shift(shift: u8) -> Option<usize> {
    if shift >= STRIPE_SHIFT_MIN && shift <= STRIPE_SHIFT_MAX {
        Some(1usize << shift)
    } else {
        None
    }
}

// FileHeader.flags (M4: bits 0..8 = incompat, bits 8..16 = compat/ignored if unknown)
pub const FLAG_ALIGN_4K: u16 = 1 << 0;
pub const FLAG_ENCRYPTED_AES_256_GCM: u16 = 1 << 1;
pub const FLAG_HAS_STRIPE_CRCS: u16 = 1 << 2;
/// Sidecar `.col.ld2` carries `TLV_SPARSE_ROW_MAP` (RoaringBitmap of patched base row indices)
/// and stores only those `K = sparse_row_map.len()` patched values (Xet-style sub-column dedup).
pub const FLAG_SPARSE_PATCH: u16 = 1 << 3;
pub const FILE_HEADER_INCOMPAT_MASK: u16 = 0x00FF;
pub const FILE_HEADER_COMPAT_MASK: u16 = 0xFF00;
pub const FILE_HEADER_KNOWN_FLAGS: u16 =
    FLAG_ALIGN_4K | FLAG_ENCRYPTED_AES_256_GCM | FLAG_HAS_STRIPE_CRCS | FLAG_SPARSE_PATCH;

// FileHeader.file_kind
pub const FILE_KIND_BASE_CHUNK: u32 = 0;
pub const FILE_KIND_SIDECAR_CHUNK: u32 = 1;

// FileTrailer.trailer_flags (M4: bits 0..16 = incompat, bits 16..32 = compat)
pub const TRAILER_FLAG_HAS_FOOTER_AUTH_TAG: u32 = 1 << 0;
pub const TRAILER_INCOMPAT_MASK: u32 = 0x0000_FFFF;
pub const TRAILER_COMPAT_MASK: u32 = 0xFFFF_0000;

// ColumnGroupDescriptor.flags (M4: bits 0..8 = incompat, bits 8..16 = compat)
pub const GROUP_FLAG_ENCRYPTED: u16 = 1 << 0;
pub const GROUP_FLAG_HAS_STRIPE_CRCS: u16 = 1 << 1;
pub const GROUP_FLAG_ALIGN_4K: u16 = 1 << 2; // M5: per-group 4 KiB alignment
pub const GROUP_INCOMPAT_MASK: u16 = 0x00FF;
pub const GROUP_COMPAT_MASK: u16 = 0xFF00;
pub const GROUP_KNOWN_FLAGS: u16 =
    GROUP_FLAG_ENCRYPTED | GROUP_FLAG_HAS_STRIPE_CRCS | GROUP_FLAG_ALIGN_4K;

// ColumnDescriptor.flags (M4: bits 0..8 = incompat, bits 8..16 = compat)
pub const COL_FLAG_NULLABLE: u16 = 1 << 0;
pub const COL_FLAG_HAS_ZONE_MAP: u16 = 1 << 1;
pub const COL_FLAG_ENCRYPTED: u16 = 1 << 2;
pub const COL_FLAG_HAS_STRIPE_CRCS: u16 = 1 << 3;
pub const COL_FLAG_ZONE_HAS_NULLS: u16 = 1 << 4;
pub const COL_FLAG_ZONE_ALL_NULL: u16 = 1 << 5;
pub const COL_FLAG_ZONE_HAS_NAN: u16 = 1 << 6;
pub const COL_FLAG_ALIGN_4K: u16 = 1 << 7; // M5: per-column 4 KiB GDS alignment
pub const COL_INCOMPAT_MASK: u16 = 0x00FF;
pub const COL_COMPAT_MASK: u16 = 0xFF00;
pub const COL_KNOWN_FLAGS: u16 = COL_FLAG_NULLABLE
    | COL_FLAG_HAS_ZONE_MAP
    | COL_FLAG_ENCRYPTED
    | COL_FLAG_HAS_STRIPE_CRCS
    | COL_FLAG_ZONE_HAS_NULLS
    | COL_FLAG_ZONE_ALL_NULL
    | COL_FLAG_ZONE_HAS_NAN
    | COL_FLAG_ALIGN_4K;

// FrameDescriptor.frame_flags (M4: bits 0..8 codec_id, 8..16 codec_param, 16..24 incompat, 24..32 compat)
pub const FRAME_FLAG_ENCRYPTED: u32 = 1 << 16;
pub const FRAME_FLAG_INCOMPAT_MASK: u32 = 0x00FF_0000;
pub const FRAME_FLAG_COMPAT_MASK: u32 = 0xFF00_0000;
pub const FRAME_FLAG_KNOWN_INCOMPAT: u32 = FRAME_FLAG_ENCRYPTED;

// Encoding IDs
pub const ENC_PACKED_GROUP_MEMBER: u16 = 0;
pub const ENC_FIXED_WIDTH: u16 = 1;
pub const ENC_VARLEN: u16 = 2;
pub const ENC_LIST_VARLEN: u16 = 3;
pub const ENC_VAR_TENSOR: u16 = 4;
pub const ENC_BLOB_REF: u16 = 5;
pub const ENC_VIDEO_SEGMENT: u16 = 6;
pub const ENC_TEMPORAL_ARRAY: u16 = 7;
pub const ENC_ARROW_PASSTHROUGH: u16 = 8;

// Codec IDs (M4 + M8: 4..=8 reserved for future minor revisions, 255 = adaptive per-frame parent)
pub const CODEC_NONE: u8 = 0;
pub const CODEC_BITPACK: u8 = 1;
pub const CODEC_LZ4: u8 = 2;
pub const CODEC_ZSTD: u8 = 3;
pub const CODEC_RLE: u8 = 4;
pub const CODEC_DICT: u8 = 5;
pub const CODEC_BYTE_STREAM_SPLIT_LZ4: u8 = 6;
pub const CODEC_BYTE_STREAM_SPLIT_ZSTD: u8 = 7;
pub const CODEC_FSST: u8 = 8;
pub const CODEC_ADAPTIVE: u8 = 255;

// Logical Type IDs (M5: 27..=34 added for 2026+ AI dtypes)
pub const TYPE_BOOL: u16 = 1;
pub const TYPE_I8: u16 = 2;
pub const TYPE_I16: u16 = 3;
pub const TYPE_I32: u16 = 4;
pub const TYPE_I64: u16 = 5;
pub const TYPE_U8: u16 = 6;
pub const TYPE_U16: u16 = 7;
pub const TYPE_U32: u16 = 8;
pub const TYPE_U64: u16 = 9;
pub const TYPE_F16: u16 = 10;
pub const TYPE_BF16: u16 = 11;
pub const TYPE_F32: u16 = 12;
pub const TYPE_F64: u16 = 13;
pub const TYPE_FP8_E4M3FN: u16 = 14;
pub const TYPE_FP8_E5M2: u16 = 15;
pub const TYPE_TIMESTAMP_US: u16 = 16;
pub const TYPE_TIMESTAMP_NS: u16 = 17;
pub const TYPE_UTF8: u16 = 18;
pub const TYPE_BINARY: u16 = 19;
pub const TYPE_FIXED_TENSOR: u16 = 20;
pub const TYPE_VAR_TENSOR: u16 = 21;
pub const TYPE_LIST: u16 = 22;
pub const TYPE_BLOB_REF: u16 = 23;
pub const TYPE_VIDEO_SEGMENT: u16 = 24;
pub const TYPE_TEMPORAL_ARRAY: u16 = 25;
pub const TYPE_ARROW_PASSTHROUGH: u16 = 26;
pub const TYPE_FP8_E4M3FNUZ: u16 = 27;
pub const TYPE_FP8_E5M2FNUZ: u16 = 28;
pub const TYPE_FP8_E8M0: u16 = 29;
pub const TYPE_FP4_E2M1: u16 = 30;
pub const TYPE_INT4: u16 = 31;
pub const TYPE_UINT4: u16 = 32;
pub const TYPE_COMPLEX64: u16 = 33;
pub const TYPE_COMPLEX128: u16 = 34;

// TLV tags
pub const TLV_STRING_TABLE: u16 = 0x0001;
pub const TLV_SHAPE_TABLE: u16 = 0x0002;
pub const TLV_GROUP_DESCRIPTORS: u16 = 0x0003;
pub const TLV_COLUMN_DESCRIPTORS: u16 = 0x0004;
pub const TLV_PYTREE_SPEC: u16 = 0x0005;
pub const TLV_SIDECAR_PROVENANCE: u16 = 0x0006;
pub const TLV_USER_METADATA: u16 = 0x0007;
pub const TLV_BLOB_REF_TABLES: u16 = 0x0008;
pub const TLV_SPARSE_ROW_MAP: u16 = 0x0009;

// TlvRecordHeader.flags (M4: bits 0..8 = incompat, bits 8..16 = compat)
pub const TLV_FLAG_REQUIRED: u16 = 1 << 0;
pub const TLV_INCOMPAT_MASK: u16 = 0x00FF;
pub const TLV_COMPAT_MASK: u16 = 0xFF00;

// BlobRefRow.media_flags (M8)
pub const BLOB_MEDIA_FLAG_IMMUTABLE: u16 = 1 << 0;
pub const BLOB_MEDIA_FLAG_HAS_BLAKE3_64: u16 = 1 << 1;

// VideoSegmentRow.flags
pub const VIDEO_FLAG_FRAGMENTED_MP4: u16 = 1 << 0;
pub const VIDEO_FLAG_CLOSED_GOP: u16 = 1 << 1;
pub const VIDEO_FLAG_HAS_AUDIO: u16 = 1 << 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ldv2Error {
    InvalidFormat(String),
    Corruption(String),
    UnsupportedFeature(String),
    Crypto(String),
    Io(String),
    InvalidArgument(String),
    CasConflict(String),
    NotFound(String),
}

impl fmt::Display for Ldv2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFormat(s) => write!(f, "InvalidFormat: {s}"),
            Self::Corruption(s) => write!(f, "Corruption: {s}"),
            Self::UnsupportedFeature(s) => write!(f, "UnsupportedFeature: {s}"),
            Self::Crypto(s) => write!(f, "Crypto: {s}"),
            Self::Io(s) => write!(f, "Io: {s}"),
            Self::InvalidArgument(s) => write!(f, "InvalidArgument: {s}"),
            Self::CasConflict(s) => write!(f, "CasConflict: {s}"),
            Self::NotFound(s) => write!(f, "NotFound: {s}"),
        }
    }
}

impl std::error::Error for Ldv2Error {}

impl From<std::io::Error> for Ldv2Error {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

pub type Ldv2Result<T> = Result<T, Ldv2Error>;

#[inline]
pub const fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

#[inline]
pub const fn align_up_usize(val: usize, align: usize) -> Option<usize> {
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

/// Bit width of any primitive/tensor element dtype, including 4-bit sub-byte types (M5).
/// Uses 8 bits for `TYPE_BOOL` inside packed groups, tensors, and lists.
#[inline]
pub const fn primitive_bit_width(type_id: u16) -> Option<usize> {
    match type_id {
        TYPE_FP4_E2M1 | TYPE_INT4 | TYPE_UINT4 => Some(4),
        TYPE_BOOL | TYPE_I8 | TYPE_U8 | TYPE_FP8_E4M3FN | TYPE_FP8_E5M2 | TYPE_FP8_E4M3FNUZ
        | TYPE_FP8_E5M2FNUZ | TYPE_FP8_E8M0 => Some(8),
        TYPE_I16 | TYPE_U16 | TYPE_F16 | TYPE_BF16 => Some(16),
        TYPE_I32 | TYPE_U32 | TYPE_F32 => Some(32),
        TYPE_I64 | TYPE_U64 | TYPE_F64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS | TYPE_COMPLEX64 => {
            Some(64)
        }
        TYPE_COMPLEX128 => Some(128),
        _ => None,
    }
}

/// Byte width of a byte-addressable primitive dtype (`TYPE_BOOL..=TYPE_TIMESTAMP_NS`,
/// `TYPE_FP8_*`, `TYPE_COMPLEX64`, `TYPE_COMPLEX128`), using 1 byte for `BOOL`
/// (packed groups, tensors, lists). Returns `None` for 4-bit sub-byte types (`FP4`/`INT4`/`UINT4`)
/// so callers use `tensor_row_byte_width` / `primitive_bit_width` instead.
#[inline]
pub const fn primitive_byte_width(type_id: u16) -> Option<usize> {
    match type_id {
        TYPE_BOOL | TYPE_I8 | TYPE_U8 | TYPE_FP8_E4M3FN | TYPE_FP8_E5M2 | TYPE_FP8_E4M3FNUZ
        | TYPE_FP8_E5M2FNUZ | TYPE_FP8_E8M0 => Some(1),
        TYPE_I16 | TYPE_U16 | TYPE_F16 | TYPE_BF16 => Some(2),
        TYPE_I32 | TYPE_U32 | TYPE_F32 => Some(4),
        TYPE_I64 | TYPE_U64 | TYPE_F64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS | TYPE_COMPLEX64 => {
            Some(8)
        }
        TYPE_COMPLEX128 => Some(16),
        _ => None,
    }
}

/// Exact row byte stride for `num_elems` elements of `elem_dtype_id` (M5).
/// For 4-bit sub-byte types (`FP4_E2M1`, `INT4`, `UINT4`), packs 2 elements per byte
/// (low nibble = elem `2k`, high nibble = elem `2k+1`, trailing nibble zero-padded per row):
/// `row_byte_stride = (num_elems + 1) / 2`.
#[inline]
pub const fn tensor_row_byte_width(elem_dtype_id: u16, num_elems: usize) -> Option<usize> {
    match primitive_bit_width(elem_dtype_id) {
        Some(4) => match num_elems.checked_add(1) {
            Some(v) => Some(v / 2),
            None => None,
        },
        Some(bits) => num_elems.checked_mul(bits / 8),
        None => None,
    }
}

#[inline]
pub const fn is_sub_byte_dtype(type_id: u16) -> bool {
    matches!(type_id, TYPE_FP4_E2M1 | TYPE_INT4 | TYPE_UINT4)
}

#[inline]
pub const fn is_primitive_scalar(type_id: u16) -> bool {
    (type_id >= TYPE_BOOL && type_id <= TYPE_TIMESTAMP_NS)
        || matches!(
            type_id,
            TYPE_FP8_E4M3FNUZ
                | TYPE_FP8_E5M2FNUZ
                | TYPE_FP8_E8M0
                | TYPE_COMPLEX64
                | TYPE_COMPLEX128
        )
}

#[inline]
pub const fn is_integer_or_timestamp(type_id: u16) -> bool {
    matches!(
        type_id,
        TYPE_I8
            | TYPE_I16
            | TYPE_I32
            | TYPE_I64
            | TYPE_U8
            | TYPE_U16
            | TYPE_U32
            | TYPE_U64
            | TYPE_TIMESTAMP_US
            | TYPE_TIMESTAMP_NS
    )
}

#[inline]
pub const fn is_float_type(type_id: u16) -> bool {
    matches!(
        type_id,
        TYPE_F16
            | TYPE_BF16
            | TYPE_F32
            | TYPE_F64
            | TYPE_FP8_E4M3FN
            | TYPE_FP8_E5M2
            | TYPE_FP8_E4M3FNUZ
            | TYPE_FP8_E5M2FNUZ
            | TYPE_FP8_E8M0
    )
}

#[inline]
pub const fn is_signed_int_or_ts(type_id: u16) -> bool {
    matches!(
        type_id,
        TYPE_I8 | TYPE_I16 | TYPE_I32 | TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS
    )
}

#[inline]
pub const fn is_unsigned_int(type_id: u16) -> bool {
    matches!(type_id, TYPE_U8 | TYPE_U16 | TYPE_U32 | TYPE_U64)
}

#[inline]
pub const fn is_valid_tensor_elem_dtype(type_id: u16) -> bool {
    (type_id >= TYPE_BOOL && type_id <= TYPE_TIMESTAMP_NS)
        || (type_id >= TYPE_FP8_E4M3FNUZ && type_id <= TYPE_COMPLEX128)
}

#[inline]
pub const fn is_valid_list_elem_dtype(type_id: u16) -> bool {
    (type_id >= TYPE_BOOL && type_id <= TYPE_BINARY)
        || matches!(
            type_id,
            TYPE_FP8_E4M3FNUZ
                | TYPE_FP8_E5M2FNUZ
                | TYPE_FP8_E8M0
                | TYPE_COMPLEX64
                | TYPE_COMPLEX128
        )
}

#[inline]
pub const fn is_known_logical_type(type_id: u16) -> bool {
    type_id >= TYPE_BOOL && type_id <= TYPE_COMPLEX128
}

#[inline]
pub const fn is_known_encoding(encoding_id: u16) -> bool {
    encoding_id <= ENC_ARROW_PASSTHROUGH
}

/// Returns `true` for codecs supported in a `FrameDescriptor` (v1.0).
#[inline]
pub const fn is_known_codec(codec_id: u8) -> bool {
    codec_id <= CODEC_ZSTD
}

/// Returns `true` for codecs valid on a `ColumnDescriptor` (includes `CODEC_ADAPTIVE = 255`, M4).
#[inline]
pub const fn is_known_column_codec(codec_id: u8) -> bool {
    codec_id <= CODEC_ZSTD || codec_id == CODEC_ADAPTIVE
}

/// Returns `true` for codecs valid on a `ColumnGroupDescriptor` (M4).
#[inline]
pub const fn is_known_group_codec(codec_id: u8) -> bool {
    matches!(
        codec_id,
        CODEC_NONE | CODEC_LZ4 | CODEC_ZSTD | CODEC_ADAPTIVE
    )
}

#[inline]
pub const fn bitmap_bytes(num_rows: u32) -> usize {
    (num_rows as usize).div_ceil(8)
}

/// Validates Contract 1 compatibility between a column's `encoding_id`,
/// `logical_type_id`, `elem_dtype_id`, `list_depth`, and `shape_ndim`.
pub(crate) fn validate_column_type_encoding_combo(c: &ColumnDescriptor) -> Ldv2Result<()> {
    match c.encoding_id {
        ENC_PACKED_GROUP_MEMBER | ENC_FIXED_WIDTH => {
            if c.list_depth != 0 {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "column {} encoding {} requires list_depth == 0, got {}",
                    c.column_id, c.encoding_id, c.list_depth
                )));
            }
            if is_primitive_scalar(c.logical_type_id) {
                if c.shape_ndim != 0 || c.elem_dtype_id != 0 {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "scalar column {} encoding {} requires shape_ndim == 0 and elem_dtype_id == 0",
                        c.column_id, c.encoding_id
                    )));
                }
            } else if c.logical_type_id == TYPE_FIXED_TENSOR {
                if !is_valid_tensor_elem_dtype(c.elem_dtype_id)
                    || c.shape_ndim == 0
                    || c.shape_ndim > 8
                {
                    return Err(Ldv2Error::InvalidFormat(format!(
                        "FIXED_TENSOR column {} has invalid elem_dtype_id={} or shape_ndim={}",
                        c.column_id, c.elem_dtype_id, c.shape_ndim
                    )));
                }
            } else {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "column {} encoding {} incompatible with logical_type_id {}",
                    c.column_id, c.encoding_id, c.logical_type_id
                )));
            }
        }
        ENC_VARLEN => {
            if !matches!(c.logical_type_id, TYPE_UTF8 | TYPE_BINARY)
                || c.elem_dtype_id != 0
                || c.list_depth != 0
                || c.shape_ndim != 0
            {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "VARLEN column {} incompatible with logical_type_id={} elem_dtype_id={} list_depth={} shape_ndim={}",
                    c.column_id, c.logical_type_id, c.elem_dtype_id, c.list_depth, c.shape_ndim
                )));
            }
        }
        ENC_LIST_VARLEN => {
            if c.logical_type_id != TYPE_LIST
                || !(1..=4).contains(&c.list_depth)
                || !is_valid_list_elem_dtype(c.elem_dtype_id)
                || c.shape_ndim != 0
            {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "LIST_VARLEN column {} has invalid logical_type_id={} elem_dtype_id={} list_depth={} shape_ndim={}",
                    c.column_id, c.logical_type_id, c.elem_dtype_id, c.list_depth, c.shape_ndim
                )));
            }
        }
        ENC_VAR_TENSOR => {
            if c.logical_type_id != TYPE_VAR_TENSOR
                || !is_valid_tensor_elem_dtype(c.elem_dtype_id)
                || !(1..=8).contains(&c.shape_ndim)
                || c.list_depth != 0
            {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "VAR_TENSOR column {} has invalid logical_type_id={} elem_dtype_id={} shape_ndim={} list_depth={}",
                    c.column_id, c.logical_type_id, c.elem_dtype_id, c.shape_ndim, c.list_depth
                )));
            }
        }
        ENC_BLOB_REF => {
            if c.logical_type_id != TYPE_BLOB_REF
                || c.elem_dtype_id != 0
                || c.list_depth != 0
                || c.shape_ndim != 0
            {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "BLOB_REF column {} incompatible with logical_type_id={} elem_dtype_id={} list_depth={} shape_ndim={}",
                    c.column_id, c.logical_type_id, c.elem_dtype_id, c.list_depth, c.shape_ndim
                )));
            }
        }
        ENC_VIDEO_SEGMENT => {
            if c.logical_type_id != TYPE_VIDEO_SEGMENT
                || c.elem_dtype_id != 0
                || c.list_depth != 0
                || c.shape_ndim != 0
            {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "VIDEO_SEGMENT column {} incompatible with logical_type_id={} elem_dtype_id={} list_depth={} shape_ndim={}",
                    c.column_id, c.logical_type_id, c.elem_dtype_id, c.list_depth, c.shape_ndim
                )));
            }
        }
        ENC_TEMPORAL_ARRAY => {
            if c.logical_type_id != TYPE_TEMPORAL_ARRAY
                || c.elem_dtype_id != TYPE_BINARY
                || c.list_depth != 1
                || c.shape_ndim != 0
            {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "TEMPORAL_ARRAY column {} has invalid logical_type_id={} elem_dtype_id={} list_depth={} shape_ndim={}",
                    c.column_id, c.logical_type_id, c.elem_dtype_id, c.list_depth, c.shape_ndim
                )));
            }
        }
        ENC_ARROW_PASSTHROUGH => {
            if c.logical_type_id != TYPE_ARROW_PASSTHROUGH
                || c.elem_dtype_id != 0
                || c.list_depth != 0
                || c.shape_ndim != 0
            {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "ARROW_PASSTHROUGH column {} incompatible with logical_type_id={} elem_dtype_id={} list_depth={} shape_ndim={}",
                    c.column_id, c.logical_type_id, c.elem_dtype_id, c.list_depth, c.shape_ndim
                )));
            }
        }
        other => {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown encoding_id {other}"
            )));
        }
    }
    Ok(())
}

// =============================================================================
// Binary #[repr(C)] Structures
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileHeader {
    pub magic: [u8; 4],
    pub format_major: u16,
    pub format_minor: u16,
    pub min_reader_ver: u16,
    pub flags: u16,
    pub key_id: u32,
    pub chunk_uuid: [u8; 16],
    pub num_rows: u32,
    pub file_kind: u32,
    pub reserved: [u8; 20],
    pub header_crc32c: u32,
}

const _: () = {
    assert!(size_of::<FileHeader>() == FILE_HEADER_SIZE);
    assert!(offset_of!(FileHeader, key_id) == 12);
    assert!(offset_of!(FileHeader, chunk_uuid) == 16);
    assert!(offset_of!(FileHeader, num_rows) == 32);
    assert!(offset_of!(FileHeader, file_kind) == 36);
    assert!(offset_of!(FileHeader, reserved) == 40);
    assert!(offset_of!(FileHeader, header_crc32c) == 60);
};

impl FileHeader {
    pub fn to_le_bytes(&self) -> [u8; FILE_HEADER_SIZE] {
        let mut buf = [0u8; FILE_HEADER_SIZE];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..6].copy_from_slice(&self.format_major.to_le_bytes());
        buf[6..8].copy_from_slice(&self.format_minor.to_le_bytes());
        buf[8..10].copy_from_slice(&self.min_reader_ver.to_le_bytes());
        buf[10..12].copy_from_slice(&self.flags.to_le_bytes());
        buf[12..16].copy_from_slice(&self.key_id.to_le_bytes());
        buf[16..32].copy_from_slice(&self.chunk_uuid);
        buf[32..36].copy_from_slice(&self.num_rows.to_le_bytes());
        buf[36..40].copy_from_slice(&self.file_kind.to_le_bytes());
        buf[40..60].copy_from_slice(&self.reserved);
        let crc = crc32c::crc32c(&buf[0..60]);
        buf[60..64].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(buf: &[u8]) -> Ldv2Result<Self> {
        if buf.len() < FILE_HEADER_SIZE {
            return Err(Ldv2Error::InvalidFormat("truncated FileHeader".into()));
        }
        let magic: [u8; 4] = buf[0..4].try_into().unwrap();
        if magic != FILE_HEADER_MAGIC {
            return Err(Ldv2Error::InvalidFormat(format!(
                "bad FileHeader magic: {magic:?}"
            )));
        }
        let stored_crc = u32::from_le_bytes(buf[60..64].try_into().unwrap());
        let computed_crc = crc32c::crc32c(&buf[0..60]);
        if stored_crc != computed_crc {
            return Err(Ldv2Error::Corruption(format!(
                "FileHeader CRC32C mismatch: stored={stored_crc:#010x}, computed={computed_crc:#010x}"
            )));
        }
        let format_major = u16::from_le_bytes(buf[4..6].try_into().unwrap());
        let format_minor = u16::from_le_bytes(buf[6..8].try_into().unwrap());
        let min_reader_ver = u16::from_le_bytes(buf[8..10].try_into().unwrap());
        if format_major != FORMAT_MAJOR {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unsupported format_major {format_major} (expected {FORMAT_MAJOR})"
            )));
        }
        if min_reader_ver > FORMAT_VERSION_U16 {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "min_reader_ver {min_reader_ver:#06x} > supported {FORMAT_VERSION_U16:#06x}"
            )));
        }
        let flags = u16::from_le_bytes(buf[10..12].try_into().unwrap());
        if (flags & FILE_HEADER_INCOMPAT_MASK) & !FILE_HEADER_KNOWN_FLAGS != 0 {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown FileHeader incompat flags: {flags:#06x}"
            )));
        }
        let key_id = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        let encrypted = (flags & FLAG_ENCRYPTED_AES_256_GCM) != 0;
        if encrypted && key_id == 0 {
            return Err(Ldv2Error::InvalidFormat(
                "encrypted chunk has key_id == 0".into(),
            ));
        }
        if !encrypted && key_id != 0 {
            return Err(Ldv2Error::InvalidFormat(
                "unencrypted chunk has non-zero key_id".into(),
            ));
        }
        let chunk_uuid: [u8; 16] = buf[16..32].try_into().unwrap();
        let num_rows = u32::from_le_bytes(buf[32..36].try_into().unwrap());
        if num_rows == u32::MAX {
            return Err(Ldv2Error::InvalidFormat(
                "num_rows == u32::MAX violates contract invariant".into(),
            ));
        }
        let file_kind = u32::from_le_bytes(buf[36..40].try_into().unwrap());
        if file_kind != FILE_KIND_BASE_CHUNK && file_kind != FILE_KIND_SIDECAR_CHUNK {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown file_kind: {file_kind}"
            )));
        }
        let reserved: [u8; 20] = buf[40..60].try_into().unwrap();
        if format_major == 1 && format_minor == 0 && reserved != [0u8; 20] {
            return Err(Ldv2Error::InvalidFormat(
                "non-zero reserved bytes in FileHeader v1.0".into(),
            ));
        }
        Ok(Self {
            magic,
            format_major,
            format_minor,
            min_reader_ver,
            flags,
            key_id,
            chunk_uuid,
            num_rows,
            file_kind,
            reserved,
            header_crc32c: stored_crc,
        })
    }

    #[inline]
    pub const fn is_strict_v1_0(&self) -> bool {
        self.format_major == 1 && self.format_minor == 0
    }

    #[inline]
    pub const fn align(&self) -> u64 {
        if (self.flags & FLAG_ALIGN_4K) != 0 {
            4096
        } else {
            64
        }
    }

    #[inline]
    pub const fn is_encrypted(&self) -> bool {
        (self.flags & FLAG_ENCRYPTED_AES_256_GCM) != 0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileTrailer {
    pub footer_len: u32,
    pub footer_crc32c: u32,
    pub trailer_flags: u32,
    pub magic: [u8; 4],
}

const _: () = {
    assert!(size_of::<FileTrailer>() == FILE_TRAILER_SIZE);
    assert!(offset_of!(FileTrailer, magic) == 12);
};

impl FileTrailer {
    pub fn to_le_bytes(&self) -> [u8; FILE_TRAILER_SIZE] {
        let mut buf = [0u8; FILE_TRAILER_SIZE];
        buf[0..4].copy_from_slice(&self.footer_len.to_le_bytes());
        buf[4..8].copy_from_slice(&self.footer_crc32c.to_le_bytes());
        buf[8..12].copy_from_slice(&self.trailer_flags.to_le_bytes());
        buf[12..16].copy_from_slice(&self.magic);
        buf
    }

    pub fn from_le_bytes(buf: &[u8]) -> Ldv2Result<Self> {
        if buf.len() < FILE_TRAILER_SIZE {
            return Err(Ldv2Error::InvalidFormat("truncated FileTrailer".into()));
        }
        let magic: [u8; 4] = buf[12..16].try_into().unwrap();
        if magic != FILE_TRAILER_MAGIC {
            return Err(Ldv2Error::InvalidFormat(format!(
                "bad FileTrailer magic: {magic:?}"
            )));
        }
        let footer_len = u32::from_le_bytes(buf[0..4].try_into().unwrap());
        if (footer_len as u64) > MAX_FOOTER_BYTES {
            return Err(Ldv2Error::InvalidFormat(format!(
                "footer_len {footer_len} exceeds MAX_FOOTER_BYTES ({MAX_FOOTER_BYTES})"
            )));
        }
        let footer_crc32c = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let trailer_flags = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if (trailer_flags & TRAILER_INCOMPAT_MASK) & !TRAILER_FLAG_HAS_FOOTER_AUTH_TAG != 0 {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown FileTrailer incompat flags: {trailer_flags:#010x}"
            )));
        }
        Ok(Self {
            footer_len,
            footer_crc32c,
            trailer_flags,
            magic,
        })
    }

    #[inline]
    pub const fn has_auth_tag(&self) -> bool {
        (self.trailer_flags & TRAILER_FLAG_HAS_FOOTER_AUTH_TAG) != 0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ColumnGroupDescriptor {
    pub group_id: u32,
    pub flags: u16,
    pub codec_id: u8,
    pub codec_param: u8,
    pub row_stride: u32,
    pub member_count: u32,
    pub region_off: u64,
    pub region_len: u64,
    pub data_off: u64,
    pub data_len: u64,
    pub frame_table_off: u64,
    pub frame_count: u32,
    pub frame_table_crc32c: u32,
    pub uncompressed_bytes: u64,
    pub stripe_shift: u8,
    pub reserved: [u8; 7],
}

const _: () = {
    assert!(size_of::<ColumnGroupDescriptor>() == COLUMN_GROUP_DESC_SIZE);
    assert!(offset_of!(ColumnGroupDescriptor, region_off) == 16);
    assert!(offset_of!(ColumnGroupDescriptor, frame_table_crc32c) == 60);
    assert!(offset_of!(ColumnGroupDescriptor, uncompressed_bytes) == 64);
    assert!(offset_of!(ColumnGroupDescriptor, stripe_shift) == 72);
    assert!(offset_of!(ColumnGroupDescriptor, reserved) == 73);
};

impl ColumnGroupDescriptor {
    pub fn to_le_bytes(&self) -> [u8; COLUMN_GROUP_DESC_SIZE] {
        let mut buf = [0u8; COLUMN_GROUP_DESC_SIZE];
        buf[0..4].copy_from_slice(&self.group_id.to_le_bytes());
        buf[4..6].copy_from_slice(&self.flags.to_le_bytes());
        buf[6] = self.codec_id;
        buf[7] = self.codec_param;
        buf[8..12].copy_from_slice(&self.row_stride.to_le_bytes());
        buf[12..16].copy_from_slice(&self.member_count.to_le_bytes());
        buf[16..24].copy_from_slice(&self.region_off.to_le_bytes());
        buf[24..32].copy_from_slice(&self.region_len.to_le_bytes());
        buf[32..40].copy_from_slice(&self.data_off.to_le_bytes());
        buf[40..48].copy_from_slice(&self.data_len.to_le_bytes());
        buf[48..56].copy_from_slice(&self.frame_table_off.to_le_bytes());
        buf[56..60].copy_from_slice(&self.frame_count.to_le_bytes());
        buf[60..64].copy_from_slice(&self.frame_table_crc32c.to_le_bytes());
        buf[64..72].copy_from_slice(&self.uncompressed_bytes.to_le_bytes());
        buf[72] = self.stripe_shift;
        buf[73..80].copy_from_slice(&self.reserved);
        buf
    }

    pub fn from_le_bytes(buf: &[u8]) -> Ldv2Result<Self> {
        Self::from_le_bytes_ver(buf, true)
    }

    pub fn from_le_bytes_ver(buf: &[u8], strict_v1_0: bool) -> Ldv2Result<Self> {
        if buf.len() < COLUMN_GROUP_DESC_SIZE {
            return Err(Ldv2Error::InvalidFormat(
                "truncated ColumnGroupDescriptor".into(),
            ));
        }
        let flags = u16::from_le_bytes(buf[4..6].try_into().unwrap());
        if (flags & GROUP_INCOMPAT_MASK) & !GROUP_KNOWN_FLAGS != 0 {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown ColumnGroupDescriptor incompat flags: {flags:#06x}"
            )));
        }
        let codec_id = buf[6];
        if !is_known_group_codec(codec_id) {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unsupported ColumnGroup codec_id: {codec_id}"
            )));
        }
        let stripe_shift = buf[72];
        if !is_valid_stripe_shift(stripe_shift) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "invalid ColumnGroupDescriptor stripe_shift: {stripe_shift}"
            )));
        }
        let reserved: [u8; 7] = buf[73..80].try_into().unwrap();
        if strict_v1_0 && reserved != [0u8; 7] {
            return Err(Ldv2Error::InvalidFormat(
                "non-zero reserved bytes in ColumnGroupDescriptor v1.0".into(),
            ));
        }
        Ok(Self {
            group_id: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            flags,
            codec_id,
            codec_param: buf[7],
            row_stride: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
            member_count: u32::from_le_bytes(buf[12..16].try_into().unwrap()),
            region_off: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            region_len: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
            data_off: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
            data_len: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
            frame_table_off: u64::from_le_bytes(buf[48..56].try_into().unwrap()),
            frame_count: u32::from_le_bytes(buf[56..60].try_into().unwrap()),
            frame_table_crc32c: u32::from_le_bytes(buf[60..64].try_into().unwrap()),
            uncompressed_bytes: u64::from_le_bytes(buf[64..72].try_into().unwrap()),
            stripe_shift,
            reserved,
        })
    }

    #[inline]
    pub const fn is_encrypted(&self) -> bool {
        (self.flags & GROUP_FLAG_ENCRYPTED) != 0
    }

    #[inline]
    pub const fn has_stripe_crcs(&self) -> bool {
        (self.flags & GROUP_FLAG_HAS_STRIPE_CRCS) != 0
    }

    #[inline]
    pub const fn align_4k(&self) -> bool {
        (self.flags & GROUP_FLAG_ALIGN_4K) != 0
    }

    #[inline]
    pub const fn is_framed(&self) -> bool {
        self.is_encrypted() || self.codec_id != CODEC_NONE
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnDescriptor {
    pub column_id: u32,
    pub name_str_off: u32,
    pub name_str_len: u32,
    pub encoding_id: u16,
    pub logical_type_id: u16,
    pub elem_dtype_id: u16,
    pub codec_id: u8,
    pub codec_param: u8,
    pub flags: u16,
    pub list_depth: u8,
    pub shape_ndim: u8,
    pub group_id: u32,
    pub group_field_off: u32,
    pub region_off: u64,
    pub region_len: u64,
    pub data_off: u64,
    pub data_len: u64,
    pub validity_off: u64,
    pub validity_len: u64,
    pub offsets_off: u64,
    pub offsets_len: u64,
    pub frame_table_off: u64,
    pub frame_count: u32,
    pub shape_off: u32,
    pub validity_crc32c: u32,
    pub offsets_crc32c: u32,
    pub frame_table_crc32c: u32,
    pub null_count: u32,
    pub zone_min: [u8; 8],
    pub zone_max: [u8; 8],
    pub total_elements: u64,
    pub uncompressed_bytes: u64,
    pub stripe_shift: u8,
    pub reserved: [u8; 15],
}

const _: () = {
    assert!(size_of::<ColumnDescriptor>() == COLUMN_DESC_SIZE);
    assert!(offset_of!(ColumnDescriptor, group_id) == 24);
    assert!(offset_of!(ColumnDescriptor, region_off) == 32);
    assert!(offset_of!(ColumnDescriptor, frame_table_off) == 96);
    assert!(offset_of!(ColumnDescriptor, null_count) == 124);
    assert!(offset_of!(ColumnDescriptor, zone_min) == 128);
    assert!(offset_of!(ColumnDescriptor, zone_max) == 136);
    assert!(offset_of!(ColumnDescriptor, total_elements) == 144);
    assert!(offset_of!(ColumnDescriptor, uncompressed_bytes) == 152);
    assert!(offset_of!(ColumnDescriptor, stripe_shift) == 160);
    assert!(offset_of!(ColumnDescriptor, reserved) == 161);
};

impl Default for ColumnDescriptor {
    fn default() -> Self {
        Self {
            column_id: 0,
            name_str_off: 0,
            name_str_len: 0,
            encoding_id: 0,
            logical_type_id: 0,
            elem_dtype_id: 0,
            codec_id: 0,
            codec_param: 0,
            flags: 0,
            list_depth: 0,
            shape_ndim: 0,
            group_id: u32::MAX,
            group_field_off: 0,
            region_off: 0,
            region_len: 0,
            data_off: 0,
            data_len: 0,
            validity_off: 0,
            validity_len: 0,
            offsets_off: 0,
            offsets_len: 0,
            frame_table_off: 0,
            frame_count: 0,
            shape_off: 0,
            validity_crc32c: 0,
            offsets_crc32c: 0,
            frame_table_crc32c: 0,
            null_count: 0,
            zone_min: [0; 8],
            zone_max: [0; 8],
            total_elements: 0,
            uncompressed_bytes: 0,
            stripe_shift: 0,
            reserved: [0; 15],
        }
    }
}

impl ColumnDescriptor {
    pub fn to_le_bytes(&self) -> [u8; COLUMN_DESC_SIZE] {
        let mut buf = [0u8; COLUMN_DESC_SIZE];
        buf[0..4].copy_from_slice(&self.column_id.to_le_bytes());
        buf[4..8].copy_from_slice(&self.name_str_off.to_le_bytes());
        buf[8..12].copy_from_slice(&self.name_str_len.to_le_bytes());
        buf[12..14].copy_from_slice(&self.encoding_id.to_le_bytes());
        buf[14..16].copy_from_slice(&self.logical_type_id.to_le_bytes());
        buf[16..18].copy_from_slice(&self.elem_dtype_id.to_le_bytes());
        buf[18] = self.codec_id;
        buf[19] = self.codec_param;
        buf[20..22].copy_from_slice(&self.flags.to_le_bytes());
        buf[22] = self.list_depth;
        buf[23] = self.shape_ndim;
        buf[24..28].copy_from_slice(&self.group_id.to_le_bytes());
        buf[28..32].copy_from_slice(&self.group_field_off.to_le_bytes());
        buf[32..40].copy_from_slice(&self.region_off.to_le_bytes());
        buf[40..48].copy_from_slice(&self.region_len.to_le_bytes());
        buf[48..56].copy_from_slice(&self.data_off.to_le_bytes());
        buf[56..64].copy_from_slice(&self.data_len.to_le_bytes());
        buf[64..72].copy_from_slice(&self.validity_off.to_le_bytes());
        buf[72..80].copy_from_slice(&self.validity_len.to_le_bytes());
        buf[80..88].copy_from_slice(&self.offsets_off.to_le_bytes());
        buf[88..96].copy_from_slice(&self.offsets_len.to_le_bytes());
        buf[96..104].copy_from_slice(&self.frame_table_off.to_le_bytes());
        buf[104..108].copy_from_slice(&self.frame_count.to_le_bytes());
        buf[108..112].copy_from_slice(&self.shape_off.to_le_bytes());
        buf[112..116].copy_from_slice(&self.validity_crc32c.to_le_bytes());
        buf[116..120].copy_from_slice(&self.offsets_crc32c.to_le_bytes());
        buf[120..124].copy_from_slice(&self.frame_table_crc32c.to_le_bytes());
        buf[124..128].copy_from_slice(&self.null_count.to_le_bytes());
        buf[128..136].copy_from_slice(&self.zone_min);
        buf[136..144].copy_from_slice(&self.zone_max);
        buf[144..152].copy_from_slice(&self.total_elements.to_le_bytes());
        buf[152..160].copy_from_slice(&self.uncompressed_bytes.to_le_bytes());
        buf[160] = self.stripe_shift;
        buf[161..176].copy_from_slice(&self.reserved);
        buf
    }

    pub fn from_le_bytes(buf: &[u8]) -> Ldv2Result<Self> {
        Self::from_le_bytes_ver(buf, true)
    }

    pub fn from_le_bytes_ver(buf: &[u8], strict_v1_0: bool) -> Ldv2Result<Self> {
        if buf.len() < COLUMN_DESC_SIZE {
            return Err(Ldv2Error::InvalidFormat(
                "truncated ColumnDescriptor".into(),
            ));
        }
        let encoding_id = u16::from_le_bytes(buf[12..14].try_into().unwrap());
        if !is_known_encoding(encoding_id) {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown encoding_id: {encoding_id}"
            )));
        }
        let logical_type_id = u16::from_le_bytes(buf[14..16].try_into().unwrap());
        if !is_known_logical_type(logical_type_id) {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown logical_type_id: {logical_type_id}"
            )));
        }
        let codec_id = buf[18];
        if !is_known_column_codec(codec_id) {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown codec_id: {codec_id}"
            )));
        }
        let flags = u16::from_le_bytes(buf[20..22].try_into().unwrap());
        if (flags & COL_INCOMPAT_MASK) & !COL_KNOWN_FLAGS != 0 {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown ColumnDescriptor incompat flags: {flags:#06x}"
            )));
        }
        let stripe_shift = buf[160];
        if !is_valid_stripe_shift(stripe_shift) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "invalid ColumnDescriptor stripe_shift: {stripe_shift}"
            )));
        }
        let reserved: [u8; 15] = buf[161..176].try_into().unwrap();
        if strict_v1_0 && reserved != [0u8; 15] {
            return Err(Ldv2Error::InvalidFormat(
                "non-zero reserved bytes in ColumnDescriptor v1.0".into(),
            ));
        }
        Ok(Self {
            column_id: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            name_str_off: u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            name_str_len: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
            encoding_id,
            logical_type_id,
            elem_dtype_id: u16::from_le_bytes(buf[16..18].try_into().unwrap()),
            codec_id,
            codec_param: buf[19],
            flags,
            list_depth: buf[22],
            shape_ndim: buf[23],
            group_id: u32::from_le_bytes(buf[24..28].try_into().unwrap()),
            group_field_off: u32::from_le_bytes(buf[28..32].try_into().unwrap()),
            region_off: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
            region_len: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
            data_off: u64::from_le_bytes(buf[48..56].try_into().unwrap()),
            data_len: u64::from_le_bytes(buf[56..64].try_into().unwrap()),
            validity_off: u64::from_le_bytes(buf[64..72].try_into().unwrap()),
            validity_len: u64::from_le_bytes(buf[72..80].try_into().unwrap()),
            offsets_off: u64::from_le_bytes(buf[80..88].try_into().unwrap()),
            offsets_len: u64::from_le_bytes(buf[88..96].try_into().unwrap()),
            frame_table_off: u64::from_le_bytes(buf[96..104].try_into().unwrap()),
            frame_count: u32::from_le_bytes(buf[104..108].try_into().unwrap()),
            shape_off: u32::from_le_bytes(buf[108..112].try_into().unwrap()),
            validity_crc32c: u32::from_le_bytes(buf[112..116].try_into().unwrap()),
            offsets_crc32c: u32::from_le_bytes(buf[116..120].try_into().unwrap()),
            frame_table_crc32c: u32::from_le_bytes(buf[120..124].try_into().unwrap()),
            null_count: u32::from_le_bytes(buf[124..128].try_into().unwrap()),
            zone_min: buf[128..136].try_into().unwrap(),
            zone_max: buf[136..144].try_into().unwrap(),
            total_elements: u64::from_le_bytes(buf[144..152].try_into().unwrap()),
            uncompressed_bytes: u64::from_le_bytes(buf[152..160].try_into().unwrap()),
            stripe_shift,
            reserved,
        })
    }

    #[inline]
    pub const fn is_nullable(&self) -> bool {
        (self.flags & COL_FLAG_NULLABLE) != 0
    }

    #[inline]
    pub const fn has_zone_map(&self) -> bool {
        (self.flags & COL_FLAG_HAS_ZONE_MAP) != 0
    }

    #[inline]
    pub const fn is_encrypted(&self) -> bool {
        (self.flags & COL_FLAG_ENCRYPTED) != 0
    }

    #[inline]
    pub const fn has_stripe_crcs(&self) -> bool {
        (self.flags & COL_FLAG_HAS_STRIPE_CRCS) != 0
    }

    #[inline]
    pub const fn align_4k(&self) -> bool {
        (self.flags & COL_FLAG_ALIGN_4K) != 0
    }

    #[inline]
    pub const fn is_framed(&self) -> bool {
        self.encoding_id != ENC_PACKED_GROUP_MEMBER
            && self.frame_table_off != 0
            && !self.has_stripe_crcs()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FrameDescriptor {
    pub first_row: u32,
    pub row_count: u32,
    pub comp_off: u64,
    pub comp_len: u32,
    pub uncomp_len: u32,
    pub crc32c_stored: u32,
    pub frame_flags: u32,
}

const _: () = {
    assert!(size_of::<FrameDescriptor>() == FRAME_DESC_SIZE);
    assert!(offset_of!(FrameDescriptor, comp_off) == 8);
    assert!(offset_of!(FrameDescriptor, frame_flags) == 28);
};

impl FrameDescriptor {
    #[inline]
    pub const fn pack_frame_flags(codec_id: u8, codec_param: u8, encrypted: bool) -> u32 {
        (codec_id as u32) | ((codec_param as u32) << 8) | ((encrypted as u32) << 16)
    }

    #[inline]
    pub const fn frame_codec_id(&self) -> u8 {
        (self.frame_flags & 0xFF) as u8
    }

    #[inline]
    pub const fn frame_codec_param(&self) -> u8 {
        ((self.frame_flags >> 8) & 0xFF) as u8
    }

    #[inline]
    pub const fn is_encrypted(&self) -> bool {
        ((self.frame_flags >> 16) & 1) != 0
    }

    pub fn to_le_bytes(&self) -> [u8; FRAME_DESC_SIZE] {
        let mut buf = [0u8; FRAME_DESC_SIZE];
        buf[0..4].copy_from_slice(&self.first_row.to_le_bytes());
        buf[4..8].copy_from_slice(&self.row_count.to_le_bytes());
        buf[8..16].copy_from_slice(&self.comp_off.to_le_bytes());
        buf[16..20].copy_from_slice(&self.comp_len.to_le_bytes());
        buf[20..24].copy_from_slice(&self.uncomp_len.to_le_bytes());
        buf[24..28].copy_from_slice(&self.crc32c_stored.to_le_bytes());
        buf[28..32].copy_from_slice(&self.frame_flags.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(buf: &[u8]) -> Ldv2Result<Self> {
        if buf.len() < FRAME_DESC_SIZE {
            return Err(Ldv2Error::InvalidFormat("truncated FrameDescriptor".into()));
        }
        let frame_flags = u32::from_le_bytes(buf[28..32].try_into().unwrap());
        if (frame_flags & FRAME_FLAG_INCOMPAT_MASK) & !FRAME_FLAG_KNOWN_INCOMPAT != 0 {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown FrameDescriptor incompat frame_flags bits: {frame_flags:#010x}"
            )));
        }
        let codec_id = (frame_flags & 0xFF) as u8;
        if !is_known_codec(codec_id) {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown frame codec_id: {codec_id}"
            )));
        }
        Ok(Self {
            first_row: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            row_count: u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            comp_off: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            comp_len: u32::from_le_bytes(buf[16..20].try_into().unwrap()),
            uncomp_len: u32::from_le_bytes(buf[20..24].try_into().unwrap()),
            crc32c_stored: u32::from_le_bytes(buf[24..28].try_into().unwrap()),
            frame_flags,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct BlobRefRow {
    pub uri_id: u32,
    pub version_id_idx: u32,
    pub byte_off: u64,
    pub byte_len: u64,
    pub etag_hint64: u64,
    pub media_flags: u16,
    pub content_type_id: u16,
    pub reserved_u32: u32,
    pub blake3_64: u64,
}

const _: () = {
    assert!(size_of::<BlobRefRow>() == BLOB_REF_ROW_SIZE);
    assert!(offset_of!(BlobRefRow, byte_off) == 8);
    assert!(offset_of!(BlobRefRow, etag_hint64) == 24);
    assert!(offset_of!(BlobRefRow, media_flags) == 32);
    assert!(offset_of!(BlobRefRow, content_type_id) == 34);
    assert!(offset_of!(BlobRefRow, reserved_u32) == 36);
    assert!(offset_of!(BlobRefRow, blake3_64) == 40);
};

impl BlobRefRow {
    pub fn to_le_bytes(&self) -> [u8; BLOB_REF_ROW_SIZE] {
        let mut buf = [0u8; BLOB_REF_ROW_SIZE];
        buf[0..4].copy_from_slice(&self.uri_id.to_le_bytes());
        buf[4..8].copy_from_slice(&self.version_id_idx.to_le_bytes());
        buf[8..16].copy_from_slice(&self.byte_off.to_le_bytes());
        buf[16..24].copy_from_slice(&self.byte_len.to_le_bytes());
        buf[24..32].copy_from_slice(&self.etag_hint64.to_le_bytes());
        buf[32..34].copy_from_slice(&self.media_flags.to_le_bytes());
        buf[34..36].copy_from_slice(&self.content_type_id.to_le_bytes());
        buf[36..40].copy_from_slice(&self.reserved_u32.to_le_bytes());
        buf[40..48].copy_from_slice(&self.blake3_64.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(buf: &[u8]) -> Ldv2Result<Self> {
        Self::from_le_bytes_ver(buf, true)
    }

    pub fn from_le_bytes_ver(buf: &[u8], strict_v1_0: bool) -> Ldv2Result<Self> {
        if buf.len() < BLOB_REF_ROW_SIZE {
            return Err(Ldv2Error::InvalidFormat("truncated BlobRefRow".into()));
        }
        let reserved_u32 = u32::from_le_bytes(buf[36..40].try_into().unwrap());
        if strict_v1_0 && reserved_u32 != 0 {
            return Err(Ldv2Error::InvalidFormat(
                "non-zero reserved_u32 in BlobRefRow v1.0".into(),
            ));
        }
        Ok(Self {
            uri_id: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            version_id_idx: u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            byte_off: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            byte_len: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            etag_hint64: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
            media_flags: u16::from_le_bytes(buf[32..34].try_into().unwrap()),
            content_type_id: u16::from_le_bytes(buf[34..36].try_into().unwrap()),
            reserved_u32,
            blake3_64: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoSegmentRow {
    pub uri_id: u32,
    pub init_segment_id: u32,
    pub media_byte_off: u64,
    pub media_byte_len: u32,
    pub flags: u16,
    pub reserved16: u16,
    pub decode_start_dts_us: i64,
    pub requested_pts_start_us: i64,
    pub requested_pts_end_us: i64,
    pub codec_fourcc: [u8; 4],
    /// `u32::MAX` = inherit `version_id_idx` from referenced `InitSegmentEntry` (M8).
    pub version_id_idx: u32,
    /// `0` = inherit `etag_hint64` from referenced `InitSegmentEntry` (M8).
    pub etag_hint64: u64,
}

impl Default for VideoSegmentRow {
    fn default() -> Self {
        Self {
            uri_id: 0,
            init_segment_id: 0,
            media_byte_off: 0,
            media_byte_len: 0,
            flags: 0,
            reserved16: 0,
            decode_start_dts_us: 0,
            requested_pts_start_us: 0,
            requested_pts_end_us: 0,
            codec_fourcc: [0; 4],
            version_id_idx: u32::MAX,
            etag_hint64: 0,
        }
    }
}

const _: () = {
    assert!(size_of::<VideoSegmentRow>() == VIDEO_SEGMENT_ROW_SIZE);
    assert!(offset_of!(VideoSegmentRow, decode_start_dts_us) == 24);
    assert!(offset_of!(VideoSegmentRow, codec_fourcc) == 48);
    assert!(offset_of!(VideoSegmentRow, version_id_idx) == 52);
    assert!(offset_of!(VideoSegmentRow, etag_hint64) == 56);
};

impl VideoSegmentRow {
    pub fn to_le_bytes(&self) -> [u8; VIDEO_SEGMENT_ROW_SIZE] {
        let mut buf = [0u8; VIDEO_SEGMENT_ROW_SIZE];
        buf[0..4].copy_from_slice(&self.uri_id.to_le_bytes());
        buf[4..8].copy_from_slice(&self.init_segment_id.to_le_bytes());
        buf[8..16].copy_from_slice(&self.media_byte_off.to_le_bytes());
        buf[16..20].copy_from_slice(&self.media_byte_len.to_le_bytes());
        buf[20..22].copy_from_slice(&self.flags.to_le_bytes());
        buf[22..24].copy_from_slice(&self.reserved16.to_le_bytes());
        buf[24..32].copy_from_slice(&self.decode_start_dts_us.to_le_bytes());
        buf[32..40].copy_from_slice(&self.requested_pts_start_us.to_le_bytes());
        buf[40..48].copy_from_slice(&self.requested_pts_end_us.to_le_bytes());
        buf[48..52].copy_from_slice(&self.codec_fourcc);
        buf[52..56].copy_from_slice(&self.version_id_idx.to_le_bytes());
        buf[56..64].copy_from_slice(&self.etag_hint64.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(buf: &[u8]) -> Ldv2Result<Self> {
        Self::from_le_bytes_ver(buf, true)
    }

    pub fn from_le_bytes_ver(buf: &[u8], strict_v1_0: bool) -> Ldv2Result<Self> {
        if buf.len() < VIDEO_SEGMENT_ROW_SIZE {
            return Err(Ldv2Error::InvalidFormat("truncated VideoSegmentRow".into()));
        }
        let reserved16 = u16::from_le_bytes(buf[22..24].try_into().unwrap());
        if strict_v1_0 && reserved16 != 0 {
            return Err(Ldv2Error::InvalidFormat(
                "non-zero reserved field in VideoSegmentRow v1.0".into(),
            ));
        }
        Ok(Self {
            uri_id: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            init_segment_id: u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            media_byte_off: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            media_byte_len: u32::from_le_bytes(buf[16..20].try_into().unwrap()),
            flags: u16::from_le_bytes(buf[20..22].try_into().unwrap()),
            reserved16,
            decode_start_dts_us: i64::from_le_bytes(buf[24..32].try_into().unwrap()),
            requested_pts_start_us: i64::from_le_bytes(buf[32..40].try_into().unwrap()),
            requested_pts_end_us: i64::from_le_bytes(buf[40..48].try_into().unwrap()),
            codec_fourcc: buf[48..52].try_into().unwrap(),
            version_id_idx: u32::from_le_bytes(buf[52..56].try_into().unwrap()),
            etag_hint64: u64::from_le_bytes(buf[56..64].try_into().unwrap()),
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FooterHeader {
    pub tlv_count: u32,
    pub footer_version: u16,
    pub reserved: u16,
    pub schema_fingerprint: u64,
}

const _: () = {
    assert!(size_of::<FooterHeader>() == FOOTER_HEADER_SIZE);
    assert!(offset_of!(FooterHeader, schema_fingerprint) == 8);
};

impl FooterHeader {
    pub fn to_le_bytes(&self) -> [u8; FOOTER_HEADER_SIZE] {
        let mut buf = [0u8; FOOTER_HEADER_SIZE];
        buf[0..4].copy_from_slice(&self.tlv_count.to_le_bytes());
        buf[4..6].copy_from_slice(&self.footer_version.to_le_bytes());
        buf[6..8].copy_from_slice(&self.reserved.to_le_bytes());
        buf[8..16].copy_from_slice(&self.schema_fingerprint.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(buf: &[u8]) -> Ldv2Result<Self> {
        Self::from_le_bytes_ver(buf, true)
    }

    pub fn from_le_bytes_ver(buf: &[u8], strict_v1_0: bool) -> Ldv2Result<Self> {
        if buf.len() < FOOTER_HEADER_SIZE {
            return Err(Ldv2Error::InvalidFormat("truncated FooterHeader".into()));
        }
        let footer_version = u16::from_le_bytes(buf[4..6].try_into().unwrap());
        if footer_version != FOOTER_VERSION {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unsupported footer_version: {footer_version}"
            )));
        }
        let reserved = u16::from_le_bytes(buf[6..8].try_into().unwrap());
        if strict_v1_0 && reserved != 0 {
            return Err(Ldv2Error::InvalidFormat(
                "non-zero reserved bytes in FooterHeader v1.0".into(),
            ));
        }
        Ok(Self {
            tlv_count: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            footer_version,
            reserved,
            schema_fingerprint: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlvRecordHeader {
    pub tag: u16,
    pub flags: u16,
    pub len: u32,
}

const _: () = {
    assert!(size_of::<TlvRecordHeader>() == TLV_RECORD_HEADER_SIZE);
};

impl TlvRecordHeader {
    pub fn to_le_bytes(&self) -> [u8; TLV_RECORD_HEADER_SIZE] {
        let mut buf = [0u8; TLV_RECORD_HEADER_SIZE];
        buf[0..2].copy_from_slice(&self.tag.to_le_bytes());
        buf[2..4].copy_from_slice(&self.flags.to_le_bytes());
        buf[4..8].copy_from_slice(&self.len.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(buf: &[u8]) -> Ldv2Result<Self> {
        if buf.len() < TLV_RECORD_HEADER_SIZE {
            return Err(Ldv2Error::InvalidFormat("truncated TlvRecordHeader".into()));
        }
        let flags = u16::from_le_bytes(buf[2..4].try_into().unwrap());
        if (flags & TLV_INCOMPAT_MASK) & !TLV_FLAG_REQUIRED != 0 {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "unknown TLV incompat flags: {flags:#06x}"
            )));
        }
        Ok(Self {
            tag: u16::from_le_bytes(buf[0..2].try_into().unwrap()),
            flags,
            len: u32::from_le_bytes(buf[4..8].try_into().unwrap()),
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SidecarProvenance {
    pub base_chunk_uuid: [u8; 16],
    pub base_snapshot_hash: [u8; 16],
    pub base_schema_fp: u64,
    pub base_num_rows: u32,
    pub reserved: u32,
}

const _: () = {
    assert!(size_of::<SidecarProvenance>() == SIDECAR_PROVENANCE_SIZE);
    assert!(offset_of!(SidecarProvenance, base_schema_fp) == 32);
    assert!(offset_of!(SidecarProvenance, base_num_rows) == 40);
};

impl SidecarProvenance {
    pub fn to_le_bytes(&self) -> [u8; SIDECAR_PROVENANCE_SIZE] {
        let mut buf = [0u8; SIDECAR_PROVENANCE_SIZE];
        buf[0..16].copy_from_slice(&self.base_chunk_uuid);
        buf[16..32].copy_from_slice(&self.base_snapshot_hash);
        buf[32..40].copy_from_slice(&self.base_schema_fp.to_le_bytes());
        buf[40..44].copy_from_slice(&self.base_num_rows.to_le_bytes());
        buf[44..48].copy_from_slice(&self.reserved.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(buf: &[u8]) -> Ldv2Result<Self> {
        Self::from_le_bytes_ver(buf, true)
    }

    pub fn from_le_bytes_ver(buf: &[u8], strict_v1_0: bool) -> Ldv2Result<Self> {
        if buf.len() != SIDECAR_PROVENANCE_SIZE {
            return Err(Ldv2Error::InvalidFormat(format!(
                "SIDECAR_PROVENANCE must be {SIDECAR_PROVENANCE_SIZE} bytes, got {}",
                buf.len()
            )));
        }
        let reserved = u32::from_le_bytes(buf[44..48].try_into().unwrap());
        if strict_v1_0 && reserved != 0 {
            return Err(Ldv2Error::InvalidFormat(
                "non-zero reserved bytes in SIDECAR_PROVENANCE v1.0".into(),
            ));
        }
        let base_num_rows = u32::from_le_bytes(buf[40..44].try_into().unwrap());
        if base_num_rows == u32::MAX {
            return Err(Ldv2Error::InvalidFormat(
                "SIDECAR_PROVENANCE base_num_rows == u32::MAX violates contract invariant".into(),
            ));
        }
        Ok(Self {
            base_chunk_uuid: buf[0..16].try_into().unwrap(),
            base_snapshot_hash: buf[16..32].try_into().unwrap(),
            base_schema_fp: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
            base_num_rows,
            reserved,
        })
    }
}

/// Metadata tables stored in Footer `TLV 0x0008 BLOB_REF_TABLES`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlobRefTables {
    pub ns_table: Vec<(u32, String)>,
    pub uri_table: Vec<(u32, String)>,
    pub version_id_table: Vec<String>,
    pub init_segment_table: Vec<InitSegmentEntry>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InitSegmentEntry {
    pub uri_id: u32,
    pub version_id_idx: u32,
    pub etag_hint64: u64,
    pub ftyp_off: u64,
    pub ftyp_len: u32,
    pub moov_off: u64,
    pub moov_len: u32,
    /// Video track metadata (M8): 0 = unknown/unspecified.
    pub width: u16,
    pub height: u16,
    pub timescale: u32,
    pub track_id: u32,
    pub extradata: Vec<u8>,
}

impl BlobRefTables {
    pub fn encode(&self) -> Ldv2Result<Vec<u8>> {
        let mut out = Vec::new();
        let push_str = |buf: &mut Vec<u8>, s: &str| -> Ldv2Result<()> {
            let len: u32 = s
                .len()
                .try_into()
                .map_err(|_| Ldv2Error::InvalidArgument("string exceeds u32".into()))?;
            buf.extend_from_slice(&len.to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
            Ok(())
        };

        out.extend_from_slice(&(self.ns_table.len() as u32).to_le_bytes());
        for (ns_id, prefix) in &self.ns_table {
            out.extend_from_slice(&ns_id.to_le_bytes());
            push_str(&mut out, prefix)?;
        }

        out.extend_from_slice(&(self.uri_table.len() as u32).to_le_bytes());
        for (ns_id, path) in &self.uri_table {
            out.extend_from_slice(&ns_id.to_le_bytes());
            push_str(&mut out, path)?;
        }

        out.extend_from_slice(&(self.version_id_table.len() as u32).to_le_bytes());
        for vid in &self.version_id_table {
            push_str(&mut out, vid)?;
        }

        out.extend_from_slice(&(self.init_segment_table.len() as u32).to_le_bytes());
        for e in &self.init_segment_table {
            out.extend_from_slice(&e.uri_id.to_le_bytes());
            out.extend_from_slice(&e.version_id_idx.to_le_bytes());
            out.extend_from_slice(&e.etag_hint64.to_le_bytes());
            out.extend_from_slice(&e.ftyp_off.to_le_bytes());
            out.extend_from_slice(&e.ftyp_len.to_le_bytes());
            out.extend_from_slice(&e.moov_off.to_le_bytes());
            out.extend_from_slice(&e.moov_len.to_le_bytes());
            out.extend_from_slice(&e.width.to_le_bytes());
            out.extend_from_slice(&e.height.to_le_bytes());
            out.extend_from_slice(&e.timescale.to_le_bytes());
            out.extend_from_slice(&e.track_id.to_le_bytes());
            let extra_len: u32 = e
                .extradata
                .len()
                .try_into()
                .map_err(|_| Ldv2Error::InvalidArgument("extradata exceeds u32".into()))?;
            out.extend_from_slice(&extra_len.to_le_bytes());
            out.extend_from_slice(&e.extradata);
        }
        Ok(out)
    }

    pub fn decode(data: &[u8]) -> Ldv2Result<Self> {
        let mut pos = 0usize;
        let read_u16 = |pos: &mut usize| -> Ldv2Result<u16> {
            let end = pos
                .checked_add(2)
                .ok_or_else(|| Ldv2Error::InvalidFormat("BLOB_REF_TABLES overflow".into()))?;
            if end > data.len() {
                return Err(Ldv2Error::InvalidFormat(
                    "truncated u16 in BLOB_REF_TABLES".into(),
                ));
            }
            let v = u16::from_le_bytes(data[*pos..end].try_into().unwrap());
            *pos = end;
            Ok(v)
        };
        let read_u32 = |pos: &mut usize| -> Ldv2Result<u32> {
            let end = pos
                .checked_add(4)
                .ok_or_else(|| Ldv2Error::InvalidFormat("BLOB_REF_TABLES overflow".into()))?;
            if end > data.len() {
                return Err(Ldv2Error::InvalidFormat(
                    "truncated u32 in BLOB_REF_TABLES".into(),
                ));
            }
            let v = u32::from_le_bytes(data[*pos..end].try_into().unwrap());
            *pos = end;
            Ok(v)
        };
        let read_u64 = |pos: &mut usize| -> Ldv2Result<u64> {
            let end = pos
                .checked_add(8)
                .ok_or_else(|| Ldv2Error::InvalidFormat("BLOB_REF_TABLES overflow".into()))?;
            if end > data.len() {
                return Err(Ldv2Error::InvalidFormat(
                    "truncated u64 in BLOB_REF_TABLES".into(),
                ));
            }
            let v = u64::from_le_bytes(data[*pos..end].try_into().unwrap());
            *pos = end;
            Ok(v)
        };
        let read_str = |pos: &mut usize| -> Ldv2Result<String> {
            let len = read_u32(pos)? as usize;
            let end = pos
                .checked_add(len)
                .ok_or_else(|| Ldv2Error::InvalidFormat("string len overflow".into()))?;
            if end > data.len() {
                return Err(Ldv2Error::InvalidFormat(
                    "truncated string in BLOB_REF_TABLES".into(),
                ));
            }
            let s = std::str::from_utf8(&data[*pos..end])
                .map_err(|_| Ldv2Error::InvalidFormat("invalid UTF-8 in BLOB_REF_TABLES".into()))?
                .to_string();
            *pos = end;
            Ok(s)
        };

        let ns_count = read_u32(&mut pos)? as usize;
        if ns_count > data.len() / 8 {
            return Err(Ldv2Error::InvalidFormat("implausible ns_count".into()));
        }
        let mut ns_table = Vec::with_capacity(ns_count);
        for _ in 0..ns_count {
            let ns_id = read_u32(&mut pos)?;
            let prefix = read_str(&mut pos)?;
            ns_table.push((ns_id, prefix));
        }

        let uri_count = read_u32(&mut pos)? as usize;
        if uri_count > data.len() / 8 {
            return Err(Ldv2Error::InvalidFormat("implausible uri_count".into()));
        }
        let mut uri_table = Vec::with_capacity(uri_count);
        for _ in 0..uri_count {
            let ns_id = read_u32(&mut pos)?;
            let path = read_str(&mut pos)?;
            uri_table.push((ns_id, path));
        }

        let vid_count = read_u32(&mut pos)? as usize;
        if vid_count > data.len() / 4 {
            return Err(Ldv2Error::InvalidFormat(
                "implausible version_id_count".into(),
            ));
        }
        let mut version_id_table = Vec::with_capacity(vid_count);
        for _ in 0..vid_count {
            version_id_table.push(read_str(&mut pos)?);
        }

        let init_count = read_u32(&mut pos)? as usize;
        if init_count > data.len() / 56 {
            return Err(Ldv2Error::InvalidFormat(
                "implausible init_segment_count".into(),
            ));
        }
        let mut init_segment_table = Vec::with_capacity(init_count);
        for _ in 0..init_count {
            let uri_id = read_u32(&mut pos)?;
            let version_id_idx = read_u32(&mut pos)?;
            let etag_hint64 = read_u64(&mut pos)?;
            let ftyp_off = read_u64(&mut pos)?;
            let ftyp_len = read_u32(&mut pos)?;
            let moov_off = read_u64(&mut pos)?;
            let moov_len = read_u32(&mut pos)?;
            let width = read_u16(&mut pos)?;
            let height = read_u16(&mut pos)?;
            let timescale = read_u32(&mut pos)?;
            let track_id = read_u32(&mut pos)?;
            let extra_len = read_u32(&mut pos)? as usize;
            let end = pos
                .checked_add(extra_len)
                .ok_or_else(|| Ldv2Error::InvalidFormat("extradata overflow".into()))?;
            if end > data.len() {
                return Err(Ldv2Error::InvalidFormat(
                    "truncated extradata in BLOB_REF_TABLES".into(),
                ));
            }
            let extradata = data[pos..end].to_vec();
            pos = end;
            init_segment_table.push(InitSegmentEntry {
                uri_id,
                version_id_idx,
                etag_hint64,
                ftyp_off,
                ftyp_len,
                moov_off,
                moov_len,
                width,
                height,
                timescale,
                track_id,
                extradata,
            });
        }

        if pos != data.len() {
            return Err(Ldv2Error::InvalidFormat(
                "trailing bytes in BLOB_REF_TABLES".into(),
            ));
        }
        Ok(Self {
            ns_table,
            uri_table,
            version_id_table,
            init_segment_table,
        })
    }
}

/// Canonical `schema_fingerprint` formula (Contract 1 §2.7):
/// `xxHash3-64(seed = 0)` over `num_columns: u32 LE` followed, for each column sorted by
/// ascending `column_id`, by its exact structural signature.
pub struct SchemaFingerprintInput<'a> {
    pub column_id: u32,
    pub name: &'a str,
    pub encoding_id: u16,
    pub logical_type_id: u16,
    pub elem_dtype_id: u16,
    pub nullable: bool,
    pub list_depth: u8,
    pub group_id_or_0: u32,
    pub group_field_off_or_0: u32,
    pub shape_dims: &'a [u32],
}

pub fn compute_schema_fingerprint(cols: &[SchemaFingerprintInput<'_>]) -> u64 {
    let mut indices: Vec<usize> = (0..cols.len()).collect();
    indices.sort_unstable_by_key(|&i| cols[i].column_id);

    let mut buf = Vec::with_capacity(4 + cols.len() * 48);
    buf.extend_from_slice(&(cols.len() as u32).to_le_bytes());
    for idx in indices {
        let c = &cols[idx];
        buf.extend_from_slice(&c.column_id.to_le_bytes());
        buf.extend_from_slice(&(c.name.len() as u32).to_le_bytes());
        buf.extend_from_slice(c.name.as_bytes());
        buf.extend_from_slice(&c.encoding_id.to_le_bytes());
        buf.extend_from_slice(&c.logical_type_id.to_le_bytes());
        buf.extend_from_slice(&c.elem_dtype_id.to_le_bytes());
        buf.push(u8::from(c.nullable));
        buf.push(c.list_depth);
        buf.extend_from_slice(&c.group_id_or_0.to_le_bytes());
        buf.extend_from_slice(&c.group_field_off_or_0.to_le_bytes());
        buf.push(c.shape_dims.len() as u8);
        for &d in c.shape_dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
    }
    xxhash_rust::xxh3::xxh3_64(&buf)
}

/// Computes `etag_hint64 = xxHash3-64(raw_etag_utf8_trimmed_of_quotes)`.
pub fn compute_etag_hint64(raw_etag: &str) -> u64 {
    let trimmed = raw_etag.trim().trim_matches('"');
    xxhash_rust::xxh3::xxh3_64(trimmed.as_bytes())
}

/// Generates a fresh 128-bit CSPRNG UUIDv4 (`version = 4`, RFC 4122 variant).
pub fn generate_uuid_v4() -> Ldv2Result<[u8; 16]> {
    let mut bytes = [0u8; 16];
    getrandom::getrandom(&mut bytes)
        .map_err(|e| Ldv2Error::Crypto(format!("CSPRNG failed: {e}")))?;
    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    Ok(bytes)
}

/// Encodes `bytes` as a lowercase hexadecimal string using a single pre-sized buffer.
pub(crate) fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

/// Decodes a hexadecimal ASCII string into `out` without slicing on UTF-8 char boundaries.
pub(crate) fn decode_hex_into(hex: &str, out: &mut [u8]) -> Ldv2Result<()> {
    let bytes = hex.as_bytes();
    let expected = out.len() * 2;
    if bytes.len() != expected {
        return Err(Ldv2Error::InvalidArgument(format!(
            "expected {expected} hex chars, got {} bytes",
            bytes.len()
        )));
    }
    let (pairs, _) = bytes.as_chunks::<2>();
    for (slot, chunk) in out.iter_mut().zip(pairs) {
        let hi = hex_nibble(chunk[0])?;
        let lo = hex_nibble(chunk[1])?;
        *slot = (hi << 4) | lo;
    }
    Ok(())
}

/// Formats a 16-byte UUID as lowercase 32-char hex string.
pub fn uuid_to_hex(uuid: &[u8; 16]) -> String {
    encode_hex(uuid)
}

/// Parses a 32-char lowercase/uppercase hex string into `[u8; 16]`.
pub fn hex_to_uuid(hex: &str) -> Ldv2Result<[u8; 16]> {
    let clean = hex.replace('-', "");
    let mut out = [0u8; 16];
    decode_hex_into(&clean, &mut out)?;
    Ok(out)
}

fn hex_nibble(b: u8) -> Ldv2Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(Ldv2Error::InvalidArgument(format!(
            "invalid hex byte: {b:#04x}"
        ))),
    }
}
