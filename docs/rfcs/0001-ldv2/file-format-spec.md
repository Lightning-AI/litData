# Contract 1: LDV2 Binary File Format Specification (`.ld2` / `.col.ld2`)

- **Parent RFC:** [RFC 0001: LDV2 Storage & Data-Delivery Engine](../0001-ldv2-storage-engine.md)
- **Format Version:** `1.0` (`format_major = 1`, `format_minor = 0`, `min_reader_ver = 0x0100`, Rev 10)
- **Status:** Wire-Format Freeze Candidate (Implemented & Verified in Rust `_litdata_rs` + Python conformance tests)

______________________________________________________________________

## 1. Fundamental Invariants

1. **Byte order:** All multi-byte integers and floating-point fields are **little-endian (`LE`)**.
2. **Offset & row-count widths:** All file byte offsets are **`u64`** (no 4 GiB file ceiling). Every chunk holds `0 <= num_rows <= u32::MAX - 1` rows (`u32`, guaranteeing `num_rows + 1` never overflows `u32`).
3. **Self-describing:** Every `.ld2` (base chunk) and `.col.ld2` (sidecar chunk) is readable standalone without an external manifest (for `BLOB_REF`/`VIDEO_SEGMENT`, `ns_id = 0` or optional inline `ns_table` in `TLV 0x0008` resolves full URIs standalone).
4. **Alignment:**
   - `FileHeader` is 64 bytes at offset `0`.
   - Every `ColumnGroup` `region_off`, standalone column `region_off`, sub-component start (`validity_off`, `offsets_off`, `data_off`, `frame_table_off`), and `Footer` MUST begin on a **64-byte boundary** (`offset % 64 == 0`) whenever non-zero.
   - When `FileHeader.flags` bit 0 (`FLAG_ALIGN_4K`) is set, every non-zero `ColumnGroup` `region_off`, standalone `region_off`, `data_off`, and `footer_off` MUST begin on a **4,096-byte boundary** (`offset % 4096 == 0`). Per-column / per-group 4 KiB alignment is also opt-in via `COL_FLAG_ALIGN_4K` / `GROUP_FLAG_ALIGN_4K` (`bit 7`) for GDS / `O_DIRECT` alignment of large tensors without inflating small scalar columns.
   - Individual variable-length items inside a `VARLEN` / `LIST_VARLEN` payload are tightly packed without per-item padding.
   - All inter-region padding bytes and TLV 8-byte alignment padding bytes MUST be `0x00`; readers MUST reject non-zero TLV padding or trailing bytes between the final TLV record and `FileTrailer` / `FooterAuthTag`.
5. **Contiguous streaming region invariant & canonical tight packing (both groups AND standalone columns):**
   - For `num_rows > 0`, every `ColumnGroup` and every standalone column (`encoding_id != PACKED_GROUP_MEMBER`) MUST occupy one **non-overlapping contiguous byte range** `[region_off .. region_off + region_len]` inside `[64 .. footer_off)`.
   - Within `[region_off .. region_off + region_len]`, present sub-components MUST appear in strict streaming order with **canonical tight packing** (so zero-Footer readers can compute exact sub-component spans from `DirSpanEntry`):
     1. `validity` bitmap (standalone nullable columns only; starts at `validity_off = region_off`)
     2. global `offsets` arrays (unframed `VARLEN` / `LIST_VARLEN` / `VAR_TENSOR` / `TEMPORAL_ARRAY` only; starts at `offsets_off = align64(validity_off + validity_len)` if nullable, else `region_off` — always 64 B aligned even under `FLAG_ALIGN_4K`)
     3. primary `data` payload stream (`data_off = align(end_of_prev)` using 64 B or 4 KiB per `FLAG_ALIGN_4K` / per-stream `ALIGN_4K`; for `num_rows > 0 && data_len == 0`, writers MUST still set `data_off = align(end_of_prev)` rather than `0`, with `region_len >= data_off - region_off`, preventing `data_rel_off` underflow)
     4. trailing `frame_table` (`FrameDescriptor[frame_count]`, or `u32[frame_count]` stripe CRCs with `stripe_size = 1 << stripe_shift` [default `256 KiB`, `stripe_shift = 18`] for unencrypted `NONE`/`BITPACK` + `HAS_STRIPE_CRCS`; `frame_table_off = align64(data_off + data_len)`).
   - `region_off + region_len` MUST equal the **exact** end of the last present sub-component (zero trailing alignment padding inside `region_len`, so encrypted `frame_table` plaintext bytes equal `(region_len - frame_table_rel_off) - 16`). Placing `frame_table` **after** `data` lets single-pass writers stream frames without full-column buffering while preserving 1-range-GET full-column projection.
6. **Zero-row chunks (`num_rows == 0`):** Valid for empty partitions. Every group and standalone column MUST set `region_off = 0, region_len = 0, data_off = 0, data_len = 0, validity_off = 0, validity_len = 0, offsets_off = 0, offsets_len = 0, frame_table_off = 0, frame_count = 0, HAS_ZONE_MAP = 0, HAS_STRIPE_CRCS = 0` (exempt from `[64 .. footer_off)` non-overlap and from encrypted payload/table creation — when `num_rows == 0` and `ENCRYPTED == 1`, zero payload/validity/frame-table bytes and zero GCM tags are stored, while `FileTrailer.HAS_FOOTER_AUTH_TAG == 1` still authenticates `FileHeader || Footer`); `PACKED_GROUP_MEMBER` entries MUST likewise set `HAS_ZONE_MAP = 0` (`zone_min = zone_max = [0; 8]`) while retaining `data_len = tensor_row_byte_width(elem_dtype, elem_count)` (or primitive byte width).
7. **Anti-DoS & memory-safety validation:** Readers MUST validate every offset, length, count, and multiplication with checked `u64` arithmetic against `file_len` before allocating or slicing memory:
   - `footer_len <= MAX_FOOTER_BYTES` (`64 MiB`), `frame_count <= 2^25` (`frame_table` plaintext `<= 1 GiB`, fitting in `u32`), TLV payload lengths divisible by element struct size (`80 B`, `176 B`, `4 B`), `shape_off % 4 == 0`, `USER_METADATA.count <= 4,096`, and mandatory TLVs present (`0x0006` when `file_kind == 1`, `0x0008` when `BLOB_REF`/`VIDEO_SEGMENT` columns exist).
   - For `num_rows > 0`, all `FrameDescriptor` entries MUST partition `[0 .. num_rows)` strictly monotonically with zero gaps/overlaps (`d[0].first_row == 0`, `d[i+1].first_row == d[i].first_row + d[i].row_count`, `d.last().first_row + d.last().row_count == num_rows`), AND their compressed spans `[comp_off .. comp_off + comp_len)` MUST be pairwise disjoint inside `[0 .. data_len]` (blocking overlapping-frame compression bombs).
   - `ColumnGroup` validation: `group_id`s contiguous `0 .. num_groups - 1`, `member_count > 0`, `row_stride > 0`, every `PACKED_GROUP_MEMBER` has `NULLABLE == 0`, `m.data_len == elem_count * sizeof(elem_dtype)` (supporting packed scalars and small fixed tensors such as `f32[4]`), and member `[group_field_off .. +data_len)` spans are pairwise disjoint inside `[0 .. row_stride)`.
   - `FIXED_TENSOR` & `VAR_TENSOR` validation: all `FIXED_TENSOR` dims in `SHAPE_TABLE` MUST be `> 0`; for `VAR_TENSOR`, `checked_product(shape[i]) == offsets[i+1] - offsets[i]` for every row, static dim constraints (`> 0` in `SHAPE_TABLE`) apply to **non-NULL rows only**, and NULL rows MUST store `shape == [0..]` (all zeros).
   - `BOOL` validation: every `u8` boolean byte in packed groups / tensors MUST be `0x00` or `0x01` (readers MUST check before converting to Rust `bool` to prevent UB); trailing bits in standalone 1-bit `BOOL` and `validity` bitmaps MUST be `0`.
   - `ColumnDescriptor` entries MUST have strictly ascending unique `column_id`s and unique UTF-8 names validated **per slice** (never assuming whole-table UTF-8 guarantees slice char boundaries).

______________________________________________________________________

## 2. Exact Physical Structures (`#[repr(C)]`)

All structs below have **zero implicit compiler padding** (enforced at compile time by `const _: () = assert!(size_of::<T>() == N);`).

### 2.1 `FileHeader` (64 bytes, offset `0x0000`)

```rust
#[repr(C)]
pub struct FileHeader {
    pub magic: [u8; 4],        // 0..4   = *b"LDV2"
    pub format_major: u16,     // 4..6   = 1 (LE)
    pub format_minor: u16,     // 6..8   = 0 (LE)
    pub min_reader_ver: u16,   // 8..10  = packed (major << 8) | minor required (0x0100 for v1.0)
    pub flags: u16,            // 10..12 = bits 0..8 INCOMPAT (unknown -> fail), bits 8..16 COMPAT (unknown -> ignore):
                               //          bit 0: FLAG_ALIGN_4K,
                               //          bit 1: FLAG_ENCRYPTED_AES_256_GCM,
                               //          bit 2: FLAG_HAS_STRIPE_CRCS (1 iff >=1 stream has HAS_STRIPE_CRCS),
                               //          bits 3..7: reserved incompat (must be 0 in v1.0)
    pub key_id: u32,           // 12..16 = encryption key ID (0 iff FLAG_ENCRYPTED == 0)
    pub chunk_uuid: [u8; 16],  // 16..32 = CSPRNG UUIDv4; globally unique, NEVER reused
    pub num_rows: u32,         // 32..36 = exact row count (0 <= num_rows <= u32::MAX - 1)
    pub file_kind: u32,        // 36..40 = 0 = BASE_CHUNK (.ld2), 1 = SIDECAR_CHUNK (.col.ld2)
    pub reserved: [u8; 20],    // 40..60 = must be 0 in v1.0; ignored on v1.1+ when min_reader_ver <= 0x0100
    pub header_crc32c: u32,    // 60..64 = Castagnoli CRC32C of bytes [0..60]
}
// size_of::<FileHeader>() == 64
```

### 2.2 `FileTrailer` (16 bytes, `EOF - 16 .. EOF`) & Optional `FooterAuthTag` (32 bytes)

```rust
#[repr(C)]
pub struct FileTrailer {
    pub footer_len: u32,       // 0..4   = byte length of Footer (<= MAX_FOOTER_BYTES = 64 MiB)
    pub footer_crc32c: u32,    // 4..8   = Castagnoli CRC32C of bytes [footer_off .. footer_off + footer_len]
    pub trailer_flags: u32,    // 8..12  = bits 0..16 INCOMPAT (bit 0: HAS_FOOTER_AUTH_TAG == FileHeader.ENCRYPTED),
                               //          bits 16..32 COMPAT (unknown compat bits ignored on v1.1+)
    pub magic: [u8; 4],        // 12..16 = *b"2VDL"
}
// size_of::<FileTrailer>() == 16
```

- When `HAS_FOOTER_AUTH_TAG == 0`: `footer_off = file_len - 16 - footer_len`. Manifest `ChunkDirHeader.footer_auth_or_blake3` binds `BLAKE3-256(Footer)` for end-to-end Merkle chunk identity (`verify_manifest_identity`).
- When `HAS_FOOTER_AUTH_TAG == 1`: a 32-byte `FooterAuthTag = HMAC-SHA256(footer_mac_key, FileHeader[0..60] || Footer[0..footer_len] || footer_len.to_le_bytes() || trailer_flags.to_le_bytes())` sits at `[file_len - 48 .. file_len - 16]`, `footer_off = file_len - 48 - footer_len`, and `ChunkDirHeader.footer_auth_or_blake3` binds the exact 32-byte `FooterAuthTag`.
- Reader MUST verify `footer_off >= 64`, `footer_off % align == 0`, `footer_crc32c`, and (when encrypted) constant-time `FooterAuthTag` BEFORE parsing any TLV record. *(Note: standalone suffix opens of encrypted chunks fetch `[0..64]` alongside the tail to verify `FooterAuthTag`; warm-dir zero-Footer reads verify `LDSMAuthTag` + per-frame AES-GCM + `DirSpanEntry` component CRCs.)*

### 2.3 `ColumnGroupDescriptor` (80 bytes)

Default hybrid rule: non-nullable fixed-width primitive scalars (`<= 8 B`) and small fixed-width tensors (`<= 16 B`, e.g., `f32[4]`) auto-pack into `group_id = 0`; larger tensors (`> 16 B`), nullable columns, and variable-length columns remain standalone unless overridden by explicit `column_groups`.

```rust
#[repr(C)]
pub struct ColumnGroupDescriptor {
    pub group_id: u32,           // 0..4   = 0-based group index
    pub flags: u16,              // 4..6   = bits 0..8 INCOMPAT (bit 0: ENCRYPTED, bit 1: HAS_STRIPE_CRCS,
                                 //          bit 7: ALIGN_4K), bits 8..16 COMPAT
    pub codec_id: u8,            // 6..7   = 0=NONE (default), 2=LZ4, 3=ZSTD, 255=ADAPTIVE
    pub codec_param: u8,         // 7..8   = codec parameter
    pub row_stride: u32,         // 8..12  = bytes per row (multiple of max_member_align, where max_member_align <= 8)
    pub member_count: u32,       // 12..16 = number of ColumnDescriptors referencing this group
    pub region_off: u64,         // 16..24 = contiguous 64B/4KiB-aligned region start
    pub region_len: u64,         // 24..32 = total contiguous bytes (data + optional trailing frame_table)
    pub data_off: u64,           // 32..40 = 64B/4KiB-aligned payload start
    pub data_len: u64,           // 40..48 = stored payload bytes (num_rows * row_stride when NONE & !ENC)
    pub frame_table_off: u64,    // 48..56 = 0 if unframed & no stripes; else FrameDescriptor[] or u32[] CRCs
    pub frame_count: u32,        // 56..60 = number of FrameDescriptors (or stripe CRC entries)
    pub frame_table_crc32c: u32, // 60..64 = CRC32C of stored frame_table / stripe CRCs (0 if absent)
    pub uncompressed_bytes: u64, // 64..72 = exact uncompressed payload bytes (num_rows * row_stride)
    pub stripe_shift: u8,        // 72..73 = 0 (inline CRC in frame_table_crc32c / no stripes) or 12..=26 (default 18 = 256 KiB)
    pub reserved: [u8; 7],       // 73..80 = must be 0 in v1.0
}
// size_of::<ColumnGroupDescriptor>() == 80
```

### 2.4 `ColumnDescriptor` (176 bytes)

```rust
#[repr(C)]
pub struct ColumnDescriptor {
    pub column_id: u32,          // 0..4     = monotonic file-local ID (base: schema ID; sidecar: 0..K-1)
    pub name_str_off: u32,       // 4..8     = byte offset in Footer STRING_TABLE
    pub name_str_len: u32,       // 8..12    = UTF-8 byte length in Footer STRING_TABLE
    pub encoding_id: u16,        // 12..14   = 0=PACKED_GROUP_MEMBER, 1=FIXED_WIDTH, 2=VARLEN,
                                 //            3=LIST_VARLEN, 4=VAR_TENSOR, 5=BLOB_REF,
                                 //            6=VIDEO_SEGMENT, 7=TEMPORAL_ARRAY, 8=ARROW_PASSTHROUGH
    pub logical_type_id: u16,    // 14..16   = see Section 3.1 (1..=34)
    pub elem_dtype_id: u16,      // 16..18   = inner primitive dtype for tensor/list/temporal, else 0
    pub codec_id: u8,            // 18..19   = 0=NONE, 1=BITPACK, 2=LZ4, 3=ZSTD, 255=ADAPTIVE (4..=8 reserved)
    pub codec_param: u8,         // 19..20   = see Section 3.4 & Section 4
    pub flags: u16,              // 20..22   = bits 0..8 INCOMPAT (bit 0: NULLABLE, bit 1: HAS_ZONE_MAP,
                                 //            bit 2: ENCRYPTED, bit 3: HAS_STRIPE_CRCS, bit 4: ZONE_HAS_NULLS,
                                 //            bit 5: ZONE_ALL_NULL, bit 6: ZONE_HAS_NAN, bit 7: ALIGN_4K),
                                 //            bits 8..16 COMPAT
    pub list_depth: u8,          // 22..23   = 0 (non-list) or 1..=4 (number of list<> wrappers)
    pub shape_ndim: u8,          // 23..24   = 0 (scalar/varlen) or 1..=8 (FIXED_WIDTH tensor / VAR_TENSOR)
    pub group_id: u32,           // 24..28   = u32::MAX if standalone, else index into groups[]
    pub group_field_off: u32,    // 28..32   = row byte offset if PACKED_GROUP_MEMBER, else 0
    pub region_off: u64,         // 32..40   = start of contiguous column span (0 if group member or 0 rows)
    pub region_len: u64,         // 40..48   = total contiguous span length (0 if group member or 0 rows)
    pub data_off: u64,           // 48..56   = 64B/4KiB-aligned payload start (0 if group member or 0 rows)
    pub data_len: u64,           // 56..64   = stored payload bytes (or member byte width if packed)
    pub validity_off: u64,       // 64..72   = 0 if non-nullable, else 64B-aligned bitmap offset
    pub validity_len: u64,       // 72..80   = 0 if non-nullable, else stored bytes (ceil(N/8) [+16 if ENC])
    pub offsets_off: u64,        // 80..88   = 64B-aligned global offset arrays start (0 when framed or ENC)
    pub offsets_len: u64,        // 88..96   = stored global offset array bytes (0 when framed or ENC)
    pub frame_table_off: u64,    // 96..104  = 64B-aligned trailing FrameDescriptor[] or stripe CRCs, or 0
    pub frame_count: u32,        // 104..108 = number of FrameDescriptors (or stripe CRCs); if ENC, stored len = frame_count*32 + 16
    pub shape_off: u32,          // 108..112 = byte offset into Footer SHAPE_TABLE (must be % 4 == 0), or 0
    pub validity_crc32c: u32,    // 112..116 = CRC32C of stored validity bytes (0 if validity_off == 0)
    pub offsets_crc32c: u32,     // 116..120 = CRC32C of stored offsets bytes (0 if offsets_off == 0)
    pub frame_table_crc32c: u32, // 120..124 = CRC32C of stored frame_table/stripe bytes (or inline data CRC when stripe_shift==0)
    pub null_count: u32,         // 124..128 = exact count of NULL rows in this chunk (0 if non-nullable)
    pub zone_min: [u8; 8],       // 128..136 = LE zero-padded [0..width] non-null non-NaN min (0 if none)
    pub zone_max: [u8; 8],       // 136..144 = LE zero-padded [0..width] non-null non-NaN max (0 if none)
    pub total_elements: u64,     // 144..152 = exact total scalar/tensor elements across chunk (O(1) TokensLoader sizing!)
    pub uncompressed_bytes: u64, // 152..160 = exact uncompressed payload bytes across chunk
    pub stripe_shift: u8,        // 160..161 = 0 (inline CRC in frame_table_crc32c) or 12..=26 (default 18 = 256 KiB)
    pub reserved: [u8; 15],      // 161..176 = must be 0 in v1.0
}
// size_of::<ColumnDescriptor>() == 176
```

### 2.5 `FrameDescriptor` (32 bytes)

```rust
#[repr(C)]
pub struct FrameDescriptor {
    pub first_row: u32,        // 0..4   = 0-based local row index of frame start
    pub row_count: u32,        // 4..8   = rows in frame (>= 1)
    pub comp_off: u64,         // 8..16  = byte offset relative to data_off
    pub comp_len: u32,         // 16..20 = stored bytes (includes 16B GCM tag if encrypted)
    pub uncomp_len: u32,       // 20..24 = exact uncompressed native payload bytes (<= MAX_FRAME_UNCOMPRESSED_BYTES)
    pub crc32c_stored: u32,    // 24..28 = CRC32C of stored bytes BEFORE decryption/decompression
    pub frame_flags: u32,      // 28..32 = bits 0..7: frame codec_id (may fall back to 0=NONE per frame),
                               //          bits 8..15: frame codec_param,
                               //          bit 16: encrypted (MUST equal parent col/group ENCRYPTED),
                               //          bits 17..31: must be 0
}
// size_of::<FrameDescriptor>() == 32
```

### 2.6 `BlobRefRow` (48 bytes) & `VideoSegmentRow` (64 bytes)

Stored directly as fixed-width row payloads at `data_off` (shared lookup tables live in Footer `TLV 0x0008`):

```rust
#[repr(C)]
pub struct BlobRefRow {
    pub uri_id: u32,           // 0..4   = index into TLV 0x0008 uri_table
    pub version_id_idx: u32,   // 4..8   = index into TLV 0x0008 version_id_table (u32::MAX if none)
    pub byte_off: u64,         // 8..16  = external object start byte
    pub byte_len: u64,         // 16..24 = external object byte length
    pub etag_hint64: u64,      // 24..32 = xxHash3-64(raw ETag UTF-8 stripped of surrounding quotes)
    pub media_flags: u16,      // 32..34 = bit 0: IMMUTABLE, bit 1: HAS_BLAKE3_64
    pub content_type_id: u16,  // 34..36 = optional registered media MIME/content-type ID (0 = unspecified)
    pub reserved_u32: u32,     // 36..40 = must be 0 in v1.0
    pub blake3_64: u64,        // 40..48 = optional BLAKE3(blob)[0..8] LE integrity check (0 if !HAS_BLAKE3_64)
}
// size_of::<BlobRefRow>() == 48

#[repr(C)]
pub struct VideoSegmentRow {
    pub uri_id: u32,                 // 0..4   = index into TLV 0x0008 uri_table
    pub init_segment_id: u32,        // 4..8   = index into TLV 0x0008 init_segment_table
    pub media_byte_off: u64,         // 8..16  = byte start of GOP/fragment at leading IDR/CRA keyframe
    pub media_byte_len: u32,         // 16..20 = byte length covering full decode window
    pub flags: u16,                  // 20..22 = bit 0: FRAGMENTED_MP4, bit 1: CLOSED_GOP, bit 2: HAS_AUDIO
    pub reserved16: u16,             // 22..24 = must be 0
    pub decode_start_dts_us: i64,    // 24..32 = DTS of leading IDR/CRA keyframe
    pub requested_pts_start_us: i64, // 32..40 = logical clip presentation start (inclusive)
    pub requested_pts_end_us: i64,   // 40..48 = logical clip presentation end (exclusive)
    pub codec_fourcc: [u8; 4],       // 48..52 = e.g. *b"avc1" or *b"hvc1"
    pub version_id_idx: u32,         // 52..56 = per-segment version_id_idx (u32::MAX = inherit from InitSegmentEntry)
    pub etag_hint64: u64,            // 56..64 = per-segment etag_hint64 (0 = inherit from InitSegmentEntry)
}
// size_of::<VideoSegmentRow>() == 64
```

### 2.7 Canonical Binary TLV Footer & `schema_fingerprint`

Starts at `footer_off` (`footer_off % align == 0`).

```rust
#[repr(C)]
pub struct FooterHeader {
    pub tlv_count: u32,          // 0..4  = number of TLV records following
    pub footer_version: u16,     // 4..6  = 1 for v1.0
    pub reserved: u16,           // 6..8  = must be 0
    pub schema_fingerprint: u64, // 8..16 = canonical xxHash3-64 (seed=0) defined below
}
// size_of::<FooterHeader>() == 16

#[repr(C)]
pub struct TlvRecordHeader {
    pub tag: u16,                // 0..2  = strictly ascending across records
    pub flags: u16,              // 2..4  = bit 0: TLV_REQUIRED (unknown required tag MUST fail)
    pub len: u32,                // 4..8  = payload bytes (followed by 0..7 zero pad bytes to 8B)
}
// size_of::<TlvRecordHeader>() == 8
```

- **Canonical `schema_fingerprint` formula:** `xxHash3-64(seed = 0)` over `num_columns: u32 LE` followed, for each column sorted by ascending `column_id`, by: `column_id: u32 || name_len: u32 || name_utf8 || encoding_id: u16 || logical_type_id: u16 || elem_dtype_id: u16 || nullable_u8 (0 or 1): u8 || list_depth: u8 || group_id_or_0: u32 || group_field_off_or_0: u32 || shape_ndim: u8 || shape_dims: u32[shape_ndim]` (where `group_id_or_0`/`group_field_off_or_0` bind packed-group layout for `PACKED_GROUP_MEMBER`, `0` otherwise, and `shape_dims` for `VAR_TENSOR` uses `0` for dynamic dims and `> 0` for static dim constraints).
- **Canonical v1.0 TLV Registry** (strictly ascending `tag`):

| Tag      | Required          | Name                 | Payload Representation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| -------- | ----------------- | -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0x0001` | Yes               | `STRING_TABLE`       | Contiguous UTF-8 bytes indexed by `(name_str_off, name_str_len)`; every slice validated as UTF-8                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `0x0002` | Yes\*             | `SHAPE_TABLE`        | Packed `u32` LE dimensions (`shape_off % 4 == 0`, `shape_ndim` entries; for `VAR_TENSOR`, `0` = dynamic dim, `> 0` = static dim constraint); omitted if no tensor columns                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `0x0003` | Yes\*             | `GROUP_DESCRIPTORS`  | `ColumnGroupDescriptor[num_groups]` (80 B each); omitted if `num_groups == 0`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `0x0004` | Yes               | `COLUMN_DESCRIPTORS` | `ColumnDescriptor[num_columns]` (176 B each), strictly ascending `column_id`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `0x0005` | No                | `PYTREE_SPEC`        | Canonical UTF-8 JSON for standalone read fallback (snapshot root `PYTREE_SPEC` takes precedence in datasets)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `0x0006` | Req if sidecar    | `SIDECAR_PROVENANCE` | Fixed 48B struct: `base_chunk_uuid[16]`, `base_snapshot_hash[16] = BLAKE3(id)[0..16]`, `base_schema_fp: u64` (base `.ld2` `FooterHeader.schema_fingerprint`), `base_num_rows: u32`, `reserved: u32`                                                                                                                                                                                                                                                                                                                                                                                                      |
| `0x0007` | No                | `USER_METADATA`      | `count: u32` (`<= 4096`) followed by `(key_len: u32, val_len: u32, key_utf8, val_utf8)` entries                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `0x0008` | Req if blob/video | `BLOB_REF_TABLES`    | Packed LE stream: `ns_table` (`ns_count: u32` — always present, `0` when empty; `{ns_id: u32, uri_prefix_len: u32, uri_prefix_utf8}`, `ns_id = 0` = full URI standalone; manifest `STORAGE_NAMESPACES` overrides inline `ns_table` when opening via a manifest), `uri_table` (`count: u32`, `{ns_id: u32, path_len: u32, path_utf8}`), `version_id_table` (`count: u32`, len-prefixed UTF-8), `init_segment_table` (`count: u32`, `{uri_id: u32, version_id_idx: u32 (u32::MAX = none), etag_hint64: u64, ftyp_off: u64, ftyp_len: u32, moov_off: u64, moov_len: u32, extra_len: u32, extradata_bytes}`) |

Readers MUST ignore unknown tags with `TLV_REQUIRED == 0` and MUST fail loudly with `UnsupportedFeatureError` on any unknown tag with `TLV_REQUIRED == 1`, any `min_reader_ver > reader_ver`, or any unknown `encoding_id`/`codec_id`.

______________________________________________________________________

## 3. Type System, Legal Encoding Matrix, `BITPACK`, & Variable Encodings

### 3.1 Logical Types (`logical_type_id`)

| ID       | Name                           | Physical Representation                                                                                                                                        |
| -------- | ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `1`      | `BOOL`                         | `u8` (`0`/`1`) in packed groups, `FIXED_WIDTH` tensors (`ndim >= 1`), `VAR_TENSOR`, & `LIST`; 1-bit LSB-first packed only when standalone scalar (`ndim == 0`) |
| `2..5`   | `I8`, `I16`, `I32`, `I64`      | Two's-complement LE signed integers                                                                                                                            |
| `6..9`   | `U8`, `U16`, `U32`, `U64`      | Unsigned LE integers                                                                                                                                           |
| `10..13` | `F16`, `BF16`, `F32`, `F64`    | IEEE-754 LE (`bf16` = upper 16 bits of IEEE-754 `f32`)                                                                                                         |
| `14..15` | `FP8_E4M3FN`, `FP8_E5M2`       | Explicit opt-in OCP 1-byte FP8 dtypes (`E4M3FN` bias 7; `E5M2` IEEE 1-5-2 — never silent)                                                                      |
| `16..17` | `TIMESTAMP_US`, `TIMESTAMP_NS` | UTC signed `i64` microseconds / nanoseconds since Unix epoch                                                                                                   |
| `18`     | `UTF8`                         | Validated UTF-8 bytes (`VARLEN`)                                                                                                                               |
| `19`     | `BINARY`                       | Opaque bytes (`VARLEN` — e.g., JPEG, WebP, PNG, FLAC)                                                                                                          |
| `20`     | `FIXED_TENSOR`                 | Row-major C-contiguous `elem_dtype_id` with `SHAPE_TABLE` dims (`encoding_id = 1`; supports 4-bit sub-byte `elem_dtype_id` packed 2 values/byte)               |
| `21`     | `VAR_TENSOR`                   | Per-row variable-shape N-D tensor of `elem_dtype_id` (`encoding_id = 4`; supports 4-bit sub-byte `elem_dtype_id` packed 2 values/byte per row)                 |
| `22`     | `LIST`                         | Ragged list (`encoding_id = 3`, `list_depth ∈ 1..=4` wrappers)                                                                                                 |
| `23`     | `BLOB_REF`                     | Fixed 48B/row `BlobRefRow` (`encoding_id = 5`)                                                                                                                 |
| `24`     | `VIDEO_SEGMENT`                | Fixed 64B/row `VideoSegmentRow` (`encoding_id = 6`)                                                                                                            |
| `25`     | `TEMPORAL_ARRAY`               | `list_depth = 1` of `BINARY` video frames (`clip_offs -> frame_offs -> payload`, same layout as `LIST_VARLEN`)                                                 |
| `26`     | `ARROW_PASSTHROUGH`            | Self-contained Arrow IPC Stream (`Schema + RecordBatch`) per frame (`encoding_id = 8`, MUST always use `FrameDescriptor[]` for random-seek decode)             |
| `27..28` | `FP8_E4M3FNUZ`, `FP8_E5M2FNUZ` | Explicit opt-in AMD/ROCm 1-byte FNUZ FP8 dtypes (bias 8 / 16, single NaN at `0x80`, no `-0.0` or `±Inf`; ZoneMaps supported)                                   |
| `29`     | `FP8_E8M0`                     | OCP MX 8-bit unsigned power-of-two scale exponent (`2^(e-127)`, `0xFF = NaN`; ZoneMaps supported)                                                              |
| `30..32` | `FP4_E2M1`, `INT4`, `UINT4`    | 4-bit sub-byte tensor `elem_dtype_id` (packed 2 elements/byte: low nibble = elem `2k`, high nibble = elem `2k+1`, trailing nibble zero-padded per row)          |
| `33..34` | `COMPLEX64`, `COMPLEX128`      | Interleaved LE `(re, im)` IEEE-754 complex floats (`2×f32` = 8 B, `2×f64` = 16 B)                                                                              |

### 3.2 Legal `(encoding_id, codec_id, flags)` Matrix

| `encoding_id`            | Permitted `codec_id`                           | `offsets_off` Usage                                                                   | `HAS_STRIPE_CRCS`                               |
| ------------------------ | ---------------------------------------------- | ------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `0 PACKED_GROUP_MEMBER`  | Inherits group (`NONE`/`LZ4`/`ZSTD`)           | `0`                                                                                   | Group-level only (`NONE & !ENC`)                |
| `1 FIXED_WIDTH`          | `NONE`, `BITPACK` (int/ts only), `LZ4`, `ZSTD` | `0`                                                                                   | Allowed when unframed `!ENC` (`NONE`/`BITPACK`) |
| `2 VARLEN`               | `NONE`, `LZ4`, `ZSTD`                          | `NONE & !ENC`: global `u64[N+1]`; framed/encrypted: `0` (frame-local `u32[R+1]`)      | Allowed only when `NONE & !ENC`                 |
| `3 LIST_VARLEN`          | `NONE`, `LZ4`, `ZSTD`                          | `NONE & !ENC`: global `u64` arrays; framed/encrypted: `0` (frame-local `u32`)         | Allowed only when `NONE & !ENC`                 |
| `4 VAR_TENSOR`           | `NONE`, `LZ4`, `ZSTD`                          | `NONE & !ENC`: `u64[N+1]` elem offs + `align64` `u32[N*ndim]` shapes; framed/enc: `0` | Allowed only when `NONE & !ENC`                 |
| `5 BLOB_REF` / `6 VIDEO` | `NONE`, `LZ4`, `ZSTD`                          | `0`                                                                                   | Allowed only when `NONE & !ENC`                 |
| `7 TEMPORAL`             | `NONE`, `LZ4`, `ZSTD`                          | Same as `LIST_VARLEN` (`list_depth = 1`, `elem_dtype_id = BINARY`)                    | Allowed only when `NONE & !ENC`                 |
| `8 ARROW_PASSTHROUGH`    | `NONE`, `LZ4`, `ZSTD`                          | `0` (MUST always emit `FrameDescriptor[]`, even when `codec_id = NONE`)               | Forbidden (uses per-frame CRC32C)               |

### 3.3 Nullability, `VARLEN` Framing, `LIST_VARLEN`, & `VAR_TENSOR`

- **Nullability vs. empty vs. missing:** Non-nullable columns set `validity_off = 0, validity_len = 0`. Nullable columns store `ceil(num_rows / 8)` LSB-first bitmap (`valid(i) = (bitmap[i >> 3] >> (i & 7)) & 1`, trailing bits zeroed): `valid == 0` is **Null** (dense zeroed slot / zero-length span), `valid == 1 && len == 0` is **Empty**, absent column is **Missing**.
- **Compressed / encrypted `VARLEN` row delimiting:** Each decompressed frame begins with `u32[row_count + 1]` LE byte offsets relative to the end of that offset array (starting at `0`, monotonically non-decreasing, ending at `frame_payload_len`).
- **`LIST_VARLEN` (`list_depth ∈ 1..=4` = exact number of `list<>` nesting wrappers; permitted `elem_dtype_id ∈ 1..=19`):**
  - **Number of offset arrays (`K`):** `K = list_depth` for fixed-width `elem_dtype_id` (e.g., `list<i32>` has `list_depth = 1`, `K = 1` element-count array, and `final_total * sizeof(elem) == total_uncompressed_payload_bytes`); `K = list_depth + 1` for `UTF8`/`BINARY` (e.g., `list<binary>` multi-image VLM has `list_depth = 1`, `K = 2`: `row_offsets -> item_byte_offsets`, and `final_total == total_uncompressed_payload_bytes`).
  - When unframed (`NONE & !ENC`): level `0` is `u64[num_rows + 1]`; each subsequent level `d` begins at `align64(end_of_level_{d-1})` with `(prev_total + 1) * 8` bytes. When framed/encrypted: each decompressed frame holds `K` contiguous `u32` offset arrays padded with `0x00` bytes (0 or 4 bytes) to an 8-byte boundary before the frame payload.
  - v1.0 supports outer-row nullability via `validity` bitmap (inner-element nulls deferred to v1.1 or `ARROW_PASSTHROUGH`).
- **`VAR_TENSOR` (permitted `elem_dtype_id ∈ 1..=17`, same as `FIXED_TENSOR`):** Stores per-row shapes `u32[shape_ndim]` and contiguous `elem_dtype_id` elements (global `u64[N+1]` element offsets + `align64` `u32[N*ndim]` shapes when unframed, or frame-local `u32[R+1]` + `u32[R*ndim]` padded with `0x00` bytes to an 8B boundary before payload inside each frame).

### 3.4 Normative `BITPACK` Wire Layout (`codec_id = 1`, Integer & Timestamp Dtypes Only)

`codec_param`: bits `0..=5` = `bit_width ∈ 0..=63` (`w = 0` on a framed `FrameDescriptor` = **constant frame**: 0 packed payload bytes [raw 0 or 8-byte FOR base]; `codec_param == 0` on `ColumnDescriptor` when framed means per-frame adaptive width/mode in `FrameDescriptor.frame_flags`), bits `6..=7` = `BITPACK_MODE`: `0 = UNSIGNED`, `1 = ZIGZAG`, `2 = FOR_UNSIGNED` (Frame-of-Reference with 8-byte LE `u64` base prefix per frame), `3 = FOR_ZIGZAG` (8-byte LE `i64` base prefix per frame). Dispatches on `elem_dtype_id` when `logical_type_id == FIXED_TENSOR`, otherwise on `logical_type_id`. Writers may also specify `codec_id = 255` (`CODEC_ADAPTIVE`), which selects per-frame between `NONE`, `BITPACK` (with FOR/ZigZag/constant `w = 0`), `LZ4`, and `ZSTD` inside `FrameDescriptor.frame_flags`.

| Integer / Timestamp Dtype                | Permitted `BITPACK_MODE` & Valid `bit_width` (`w`)                                             | Exact Wire Mapping (`mask = (1u128 << w) - 1`)                                                      |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `U8`, `U16`, `U32`, `U64`                | `0 = UNSIGNED` (`w ∈ 0..=min(type_bits, 63)`) or `2 = FOR_UNSIGNED` (`8B u64 min` + delta)     | `delta = val - base`; valid iff `delta <= mask` (`w == 0` encodes constant `base` in 8 B!)          |
| `I8`, `I16`, `I32`, `I64`, `TIMESTAMP_*` | `0 = UNSIGNED` (`min >= 0`, `w <= min(type_bits-1, 63)`), `1 = ZIGZAG`, `2 = FOR_UNSIGNED`, `3 = FOR_ZIGZAG` | `FOR_UNSIGNED` stores `min: i64` as LE `u64` + unsigned `val.wrapping_sub(min)` (ideal for epoch timestamps & IDs!); `ZIGZAG` maps `((v << 1) ^ (v >> 63))` |

- **Exact bit-packing formula (sequential LSB-first 8-element blocks):** Every block of 8 values `v_0..v_7` occupies exactly `w` bytes (`8 * w` bits, `w ∈ 0..=63`); element `k ∈ 0..8` sits at bit offset `b = k * w` (LE bit stream: byte `b >> 3`, shift `b & 7`). For `FOR_*` modes (`2` / `3`), an **8-byte LE `base` prefix** precedes the packed 8-element blocks. Any partial trailing block (`rem < 8`, `w > 0`) MUST be written on disk as a **full `w`-byte zero-padded block** (zero OOB SIMD reads). NULL rows write dense zeroed values.
- **Unframed vs. framed `BITPACK`:**
  - **Unframed column-wide `BITPACK` (`frame_count == 0` or `HAS_STRIPE_CRCS`):** Permitted **only when `elems_per_row >= 8`** (ideally `elems_per_row % 8 == 0`, e.g., `tokens: i32[512]`), `mode ∈ {UNSIGNED, ZIGZAG}`, and **`bit_width ∈ 1..=63`**. Each row aligns to an 8-element block boundary (`row_byte_stride = ceil(elems_per_row / 8) * w`) for `O(1)` random row seeks without scalar bloat.
  - **Framed / encrypted `BITPACK` (`FrameDescriptor[]`):** Required whenever `elems_per_row < 8`, `FOR_*` / constant `w == 0` is used, or when encrypted / per-frame adaptive width is used. `FrameDescriptor.uncomp_len` is the **exact unpacked native byte size** (`row_count * elems_per_row * sizeof(elem)`); `comp_len` is `(8 if FOR else 0) + ceil(row_count * elems_per_row / 8) * w` (`+16` if encrypted).

______________________________________________________________________

## 4. Dual-Bounded Framing, Oversized Rows, Integrity, & Encryption

### 4.1 Dual-Bounded Frames & Oversized Row Policy

- **Frame boundaries:** Framed streams (`LZ4`, `ZSTD`, per-frame `BITPACK`, `CODEC_ADAPTIVE`, `ARROW_PASSTHROUGH`, or encrypted `NONE`) close a frame whenever **either** `max_rows` (default **`1024`** for sequential/analytical throughput; **`64`** random-access preset for point lookups) **or** `max_uncompressed_bytes` (default `1 MiB`; `4 MiB` for encrypted `NONE`) is reached.
- **Hard allocation cap (`MAX_FRAME_UNCOMPRESSED_BYTES`):** Strict wire ceiling of **`64 MiB`** (tunable up to `256 MiB`, never `>= 2 GiB`). Readers MUST reject any `FrameDescriptor` with `uncomp_len > MAX_READER_FRAME_ALLOC` (default `64 MiB`).
- **Oversized single rows (`> MAX_FRAME_UNCOMPRESSED_BYTES`, including `> 4 GiB` values):** Rows are never split across compressed frames. Columns containing such rows MUST store unencrypted `codec_id = NONE` (using `u64` offsets + optional `256 KiB` stripe CRCs) or store externally via **`BLOB_REF`** (preferred for `> 100 MiB` media).

### 4.2 Integrity (`CRC32C`) & Domain-Separated `AES-256-GCM` Encryption

- **Corruption coverage (`CRC32C`):** Covers `FileHeader[0..60]`, `Footer`, every `validity` bitmap (`validity_crc32c`), every global `offsets` array (`offsets_crc32c`), every `frame_table` / stripe CRC array (`frame_table_crc32c`), every `FrameDescriptor` payload **before** decryption/decompression, and — when `HAS_STRIPE_CRCS` is enabled (recommended default for production writers, **forbidden whenever `data_len == 0`**) — either an inline single `CRC32C` in `frame_table_crc32c` when `stripe_shift == 0` (`data_len <= stripe_size`) OR every **`1 << stripe_shift` stripe** (default `stripe_shift = 18` -> **`256 KiB`**, valid `12..=26`, `stripe_count = ceil(data_len / (1 << stripe_shift))`) of unframed `!ENC` `NONE`/`BITPACK` payloads. `FileHeader.FLAG_HAS_STRIPE_CRCS` MUST be `1` iff at least one column or group sets `HAS_STRIPE_CRCS`.
- **Zone-map semantics (`zone_min` / `zone_max`):** Permitted only on `<= 8 B` scalar columns (including `FP8_E4M3FN`, `FP8_E5M2`, `FP8_E4M3FNUZ`, `FP8_E5M2FNUZ`, `FP8_E8M0`), computed strictly over **non-null, non-NaN** values (`0` if all null/NaN; pruning bounds only — never exact `MIN`/`MAX` stats when `ZONE_HAS_NAN == 1`). Pruners MUST use lossless typed comparisons (`i64`/`u64`/`f64`, never casting 64-bit integers through `f64`), treat IEEE `-0.0 == +0.0` (never pruning `x == +0.0` solely because `zone_max == -0.0`), and honor `ZONE_HAS_NAN` on `IS NAN`, `!=`, and negated comparisons (`~(...)`, since `~(NaN > c)` is `True`).
- **Per-frame & per-metadata `AES-256-GCM` (`FLAG_ENCRYPTED_AES_256_GCM`):**
  - **Strict all-or-nothing flag consistency & Footer threat model:** `FileHeader.ENCRYPTED == 1 <=> FileTrailer.HAS_FOOTER_AUTH_TAG == 1 <=> FileHeader.key_id != 0`. When `FileHeader.ENCRYPTED == 1`, **every** standalone column, `ColumnGroup`, and `PACKED_GROUP_MEMBER` (mirroring its group's `ENCRYPTED = 1`, and zeroing `HAS_ZONE_MAP` unless `allow_plaintext_zone_maps = True`) MUST set `ENCRYPTED == 1` (mixed plaintext/encrypted columns in one chunk are forbidden), `offsets_off == 0` (frame-local offsets only), and every `FrameDescriptor` MUST set `frame_flags.encrypted == 1` (preventing plaintext-downgrade mismatches). Even `codec_id = NONE` encrypted columns/groups MUST use row-aligned `FrameDescriptor`s (up to `4 MiB` uncompressed, `comp_len = uncomp_len + 16`). Note that `Footer` (`STRING_TABLE`, `USER_METADATA`, `BLOB_REF_TABLES`) is **authenticated plaintext (not confidential)** — never store secrets in `USER_METADATA` or `PYTREE_SPEC`.
  - **Key lookup without extra RTT:** `key_id: u32` lives in BOTH `FileHeader` (`12..16`) and `ChunkDirHeader` (Contract 2, §4.2).
  - **One-shot key derivation (strict key separation):**
    `OKM[76] = HKDF-SHA256(ikm = DEK[key_id], salt = chunk_uuid, info = b"ldv2-keys-v1")`
    - `frame_key[32] = OKM[0..32]` (AES-256-GCM key — NEVER reused as HKDF IKM)
    - `base_nonce[12] = OKM[32..44]`
    - `footer_mac_key[32] = OKM[44..76]` (computes 32B `FooterAuthTag`)
  - **Mathematically collision-free 96-bit nonce:**
    `nonce = base_nonce ^ (stream_kind: u16 LE || stream_id: u32 LE || frame_id: u32 LE || 0u16)`
    where `stream_kind` strictly partitions domains:
    - `0` = standalone `ColumnDescriptor` data frame (`stream_id = column_id`, `frame_id = frame_idx`)
    - `1` = `ColumnGroupDescriptor` data frame (`stream_id = group_id`, `frame_id = frame_idx`)
    - `2` = standalone `ColumnDescriptor` `validity` bitmap (`stream_id = column_id`, `frame_id = 0`)
    - `4` = standalone `ColumnDescriptor` `FrameDescriptor[]` table (`stream_id = column_id`, `frame_id = 0`, stored len = `frame_count * 32 + 16`)
    - `5` = `ColumnGroupDescriptor` `FrameDescriptor[]` table (`stream_id = group_id`, `frame_id = 0`, stored len = `frame_count * 32 + 16`)
      *(Domain `3` reserved.)*
  - **44-byte LE Authenticated Additional Data (`AAD`):**
    `chunk_uuid[16] || format_major: u16 || stream_kind: u16 || stream_id: u32 || frame_id: u32 || first_row: u32 || row_count: u32 || codec_id: u8 || codec_param: u8 || reserved_zero: u16 || uncomp_len: u32` — for data frames (`stream_kind = 0, 1`), `codec_id` and `codec_param` MUST be the **per-frame** `(frame_codec_id, frame_codec_param)` from `FrameDescriptor.frame_flags` (binding per-frame `NONE` fallbacks and adaptive `BITPACK` widths); for metadata streams (`2, 4, 5`), `first_row = 0`, `row_count = num_rows`, `codec_id = 0`, `codec_param = 0`, `uncomp_len = plaintext_len` (`<= 1 GiB`).
  - **Invariant:** `chunk_uuid` MUST be a fresh 128-bit CSPRNG UUIDv4 on every new write, rewrite, compaction, or re-encryption. Plaintext `zone_min`/`zone_max` MUST be zeroed (`HAS_ZONE_MAP = 0`) on encrypted columns unless `allow_plaintext_zone_maps = True`.
  - **Recovery tooling:** `litdata verify <dataset>` checks headers, trailers, `FooterAuthTag`, `LDSMAuthTag`, directory pages, and every sub-table, frame, & stripe CRC, reporting exact `(chunk_uuid, stream_kind, stream_id, frame_id)`.

______________________________________________________________________

## 5. Worked Annotated Binary Example (3 Rows × 3 Columns, 1,008 Bytes)

Schema (`num_rows = 3`, `file_kind = 0`, `flags = 0`, `key_id = 0`, `enable_stripe_crcs = false`):

- `column_id = 0`, `"label"`: `i32`, non-nullable -> `group 0` (`group_field_off = 0`, width `4`)
- `column_id = 1`, `"score"`: `f32`, non-nullable -> `group 0` (`group_field_off = 4`, width `4`)
- `column_id = 2`, `"caption"`: `utf8`, **nullable**, `codec = NONE` (`VARLEN`) — Row 0: `"cat"`, Row 1: `NULL`, Row 2: `""`

| Hex Offset         | Decimal Range | Bytes | Structure / Contents                                                                                                                                         |
| ------------------ | ------------- | ----: | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `0x0000 .. 0x0040` | `0 .. 64`     |    64 | **`FileHeader`**: `magic="LDV2"`, `major=1`, `minor=0`, `min_reader=0x0100`, `flags=0`, `key_id=0`, `chunk_uuid`, `num_rows=3`, `file_kind=0`, `header_crc` |
| `0x0040 .. 0x0058` | `64 .. 88`    |    24 | **`ColumnGroup 0`** (`region_off=64`, `region_len=24`, `row_stride=8`, `member_count=2`): 3 × `(i32, f32)`                                                   |
| `0x0058 .. 0x0080` | `88 .. 128`   |    40 | Zero padding to 64B boundary                                                                                                                                 |
| `0x0080 .. 0x0081` | `128 .. 129`  |     1 | **`caption` validity** (`region_off=128`, `validity_off=128`, `validity_len=1`): `0x05` (`0b0000_0101`), CRC in descriptor                                   |
| `0x0081 .. 0x00C0` | `129 .. 192`  |    63 | Zero padding to 64B boundary                                                                                                                                 |
| `0x00C0 .. 0x00E0` | `192 .. 224`  |    32 | **`caption` offsets** (`offsets_off=192`, `offsets_len=32`): `u64[4] = [0, 3, 3, 3]`, CRC in descriptor                                                      |
| `0x00E0 .. 0x0100` | `224 .. 256`  |    32 | Zero padding to 64B boundary                                                                                                                                 |
| `0x0100 .. 0x0103` | `256 .. 259`  |     3 | **`caption` data** (`data_off=256`, `data_len=3`, `region_len=131`): `b"cat"`                                                                                |
| `0x0103 .. 0x0140` | `259 .. 320`  |    61 | Zero padding to 64B boundary                                                                                                                                 |
| `0x0140 .. 0x0150` | `320 .. 336`  |    16 | **`FooterHeader`** (`footer_off=320`): `tlv_count=3`, `footer_version=1`, `reserved=0`, `schema_fingerprint`                                                 |
| `0x0150 .. 0x0170` | `336 .. 368`  |    32 | **TLV `0x0001 STRING_TABLE`** (req): 8B hdr + 17B `b"labelscorecaption"` + 7B zero pad                                                                       |
| `0x0170 .. 0x01C8` | `368 .. 456`  |    88 | **TLV `0x0003 GROUP_DESCRIPTORS`** (req): 8B hdr + 1 × 80B `ColumnGroupDescriptor`                                                                           |
| `0x01C8 .. 0x03E0` | `456 .. 992`  |   536 | **TLV `0x0004 COLUMN_DESCRIPTORS`** (req): 8B hdr + 3 × 176B `ColumnDescriptor`                                                                              |
| `0x03E0 .. 0x03F0` | `992 .. 1008` |    16 | **`FileTrailer`**: `footer_len=672`, `footer_crc32c=CRC32C([320..992])`, `trailer_flags=0`, `magic="2VDL"`                                                   |

Check: `file_len = 1008`, `footer_off = 1008 - 16 - 672 = 320` (`320 % 64 == 0`), `caption.region_off + caption.region_len = 128 + 131 = 259`.

______________________________________________________________________

## 6. Conformance Suite & Fuzzing Requirements

Before LDV2 v1.0 is declared frozen, `tests/conformance/ldv2/` MUST include golden binary fixtures executable by both Rust and an independent Python reference parser:

1. **Golden valid fixtures:** Minimal 1,008-byte file (§5), all primitive/2026 AI dtypes (`FP8_E4M3FN`/`E5M2`/`FNUZ`/`E8M0`, 4-bit `FP4_E2M1`/`INT4`/`UINT4`, `COMPLEX64`/`COMPLEX128`)/tensor/`VAR_TENSOR` types, `num_rows = 0`, nullable + empty + null-list cases, `BITPACK` unsigned vs ZigZag vs `FOR_UNSIGNED`/`FOR_ZIGZAG` vs constant `w = 0` + 63-bit deltas + partial 8-elem SIMD tails + `CODEC_ADAPTIVE`, compressed `VARLEN` (`LZ4`/`ZSTD` + per-frame `NONE` fallback), compressed `ColumnGroup`, `list<i32>` & `list<binary>` `LIST_VARLEN`, `BLOB_REF` + `VIDEO_SEGMENT` (standalone + manifest), encrypted `AES-256-GCM` chunk (group + standalone + metadata + `FooterAuthTag`), `.col.ld2` sidecar with `SIDECAR_PROVENANCE`, and golden `LDSM`/`LDPG`/`LDSV` files.
2. **Forward-compatibility fixtures:** Unknown optional TLV (`TLV_REQUIRED=0`), unknown compat flags (`bits 8..15`), and v1.1+ `reserved` bytes -> MUST succeed; unknown required TLV (`TLV_REQUIRED=1`), unknown incompat flags (`bits 0..7`), `min_reader_ver > 0x0100`, or unknown `codec_id`/`encoding_id` -> MUST fail cleanly.
3. **Corruption & anti-DoS fixtures:** Bit flips in `FileHeader`, `Footer`, `FooterAuthTag`, `validity`, `offsets`, `frame_table`, stripe CRCs, and frame payloads; GCM AAD mismatch; non-zero TLV padding; overlapping `FrameDescriptor` byte ranges (compression bomb); `footer_len > MAX_FOOTER_BYTES`; mid-codepoint `STRING_TABLE` slice; invalid `BOOL > 1`; `VAR_TENSOR` shape overflow; `uncomp_len > MAX_FRAME_UNCOMPRESSED_BYTES`.
4. **Explicit `cargo-fuzz` / property-test targets:** Header/trailer parser, TLV parser, `FrameDescriptor` partition & non-overlap validator, nested `LIST_VARLEN` / `VAR_TENSOR` decoder, `BITPACK` unpacker (all `w ∈ 1..=32` + tails), AES-GCM decryptor, `LDSM`/`LDPG`/`LDSV` parsers. **Invariant:** No malformed input may trigger panic, UB, OOB read, integer overflow, unbounded allocation, or silent corruption.
