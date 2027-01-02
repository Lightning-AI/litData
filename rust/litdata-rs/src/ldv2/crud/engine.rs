//! Parallel Rust CRUD Execution Engines built on `Ldv2Store`, `ChunkReaderV2`, `writer`, and
//! `ldv2_rayon_pool()`:
//! 1. `execute_overlay_update` — Xet-style adaptive Sparse Row-Patch / Dense Column-Overlay engine
//! 2. `execute_delete_dv` — Iceberg/Lance-style RoaringBitmap Deletion Vector engine
//! 3. `execute_transform_chunks` — Parallel single-pass fused CoW rewrite / transaction engine
//! 4. `execute_find_keys` — Parallel key-column lookup engine for `upsert(..., on=...)`
//! 5. `execute_compact` — Parallel zero-copy compaction engine (strips DVs, folds overlays/sidecars)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use rayon::prelude::*;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64;

use crate::ldv2::codecs::{decode_float_to_f64, f16_to_f32, f64_to_bf16_rne, f64_to_f16_rne};
use crate::ldv2::crud::ops::{
    bf16_to_f32, build_sparse_patch_column, cmp_i128_f64, concat_decoded_columns,
    decoded_column_to_input, evaluate_pred, merge_sparse_overlay_column,
    patch_decoded_column_broadcast, patch_decoded_column_sparse, read_cell_as_scalar,
    synthesize_default_column, widen_decoded_column,
};
use crate::ldv2::crud::{
    parse_snap_hash16, run_in_pool, CmpOp, ColReadSource, ColSchemaSpec, CrudBaseDirEntryJson,
    CrudPred, CrudSidecarDirEntryJson, ScalarValue,
};
use crate::ldv2::crypto::KeyRing;
use crate::ldv2::format::{
    generate_uuid_v4, hex_to_uuid, uuid_to_hex, BlobRefTables, InitSegmentEntry, Ldv2Error,
    Ldv2Result, SidecarProvenance, CODEC_NONE, COL_FLAG_ALIGN_4K, ENC_PACKED_GROUP_MEMBER,
    FILE_KIND_BASE_CHUNK, FILE_KIND_SIDECAR_CHUNK, TYPE_BF16, TYPE_BINARY, TYPE_BLOB_REF,
    TYPE_BOOL, TYPE_COMPLEX128, TYPE_COMPLEX64, TYPE_F16, TYPE_F32, TYPE_F64, TYPE_FIXED_TENSOR,
    TYPE_FP8_E4M3FN, TYPE_FP8_E4M3FNUZ, TYPE_FP8_E5M2, TYPE_FP8_E5M2FNUZ, TYPE_FP8_E8M0, TYPE_I16,
    TYPE_I32, TYPE_I64, TYPE_I8, TYPE_TIMESTAMP_NS, TYPE_TIMESTAMP_US, TYPE_U16, TYPE_U32,
    TYPE_U64, TYPE_U8, TYPE_UTF8, TYPE_VIDEO_SEGMENT,
};
use crate::ldv2::ldv2_rayon_pool;
use crate::ldv2::manifest::{
    blake3_256, build_base_chunk_dir_entry, build_sidecar_chunk_dir_entry, decode_ldsv_page,
    encode_ldsv_page_with_codec, hex_hash32, parse_hex_hash32, ChunkSelectionInput, DirSpanEntry,
    LDSV_FLAG_HAS_WEIGHTS, LDSV_WEIGHTS_F32, LDSV_WEIGHTS_UNIFORM_F32,
};
use crate::ldv2::reader::{slice_decoded_column, ChunkReaderV2, DecodedColumn, DecodedValues};
use crate::ldv2::resources::ResourceBudget;
use crate::ldv2::store::Ldv2Store;
use crate::ldv2::writer::{write_chunk_to_vec, ChunkWriteOptions, ColumnInput};

type TransformChunkResult = (TransformChunkOutcome, Option<(Vec<u32>, [u8; 16])>);
type PageChunkRemap = HashMap<usize, HashMap<[u8; 16], (Option<[u8; 16]>, Vec<u32>)>>;
type ViewChunkSelectionMap = HashMap<[u8; 16], (RoaringBitmap, Option<Vec<f32>>)>;

/// Canonical NodeCache key for sidecars (`sidecar:{uuid_hex}` matching `snapshot.py`).
fn sidecar_cache_key(rel_path: &str) -> String {
    if let Some(fname) = rel_path.rsplit('/').next() {
        if let Some(stem) = fname.strip_suffix(".col.ld2") {
            return format!("sidecar:{stem}");
        }
    }
    format!("sidecar:{rel_path}")
}

/// Validates and resolves write encryption parameters BEFORE any I/O is performed.
/// Rejects `key_id == Some(0)` unconditionally and forbids plaintext writes when
/// `require_encryption == true`.
fn resolve_write_encryption(
    key_id: Option<u32>,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<Option<(u32, [u8; 32])>> {
    match key_id {
        Some(0) => Err(Ldv2Error::InvalidArgument(
            "key_id=0 is reserved for unencrypted chunks; omit key_id or pass >= 1".into(),
        )),
        Some(kid) => {
            let kr = key_ring.ok_or_else(|| {
                Ldv2Error::Crypto(format!(
                    "key_id={kid} requested for CRUD write without a KeyRing"
                ))
            })?;
            Ok(Some((kid, *kr.get(kid)?)))
        }
        None => {
            if require_encryption {
                Err(Ldv2Error::Crypto(
                    "require_encryption=true forbids unencrypted CRUD writes (missing key_id)"
                        .into(),
                ))
            } else {
                Ok(None)
            }
        }
    }
}

/// Computes RAM-safe worker cap for memory-heavy full-chunk rewrite / compaction ops,
/// clamped to `ldv2_rayon_pool()` so common calls reuse the global Rayon pool.
fn ram_capped_workers(requested: Option<usize>, target_chunk_bytes: u64) -> Option<usize> {
    let budget = ResourceBudget::detect();
    let ram = budget.node_ram_bytes.unwrap_or(4 * 1024 * 1024 * 1024);
    let per_worker = target_chunk_bytes.max(32 * 1024 * 1024).saturating_mul(3);
    let pool_cap = ldv2_rayon_pool().current_num_threads().max(1);
    let safe_max = ((ram / 2) / per_worker).clamp(1, budget.node_cpus as u64) as usize;
    let capped = safe_max.min(pool_cap).max(1);
    match requested {
        Some(n) => Some(n.clamp(1, capped)),
        None => Some(capped),
    }
}

/// Optional `LDPG` directory metadata for a base chunk (enables 1-RTT range projection +
/// manifest identity enforcement against chunk-swap/replay attacks).
struct BaseChunkHint<'a> {
    rel: &'a str,
    uuid_hex: &'a str,
    footer_auth_hex: Option<&'a str>,
    chunk_bytes: u64,
    footer_off: u64,
    footer_len: u32,
    spans: Option<&'a [DirSpanEntry]>,
}

fn parse_expected_identity(
    uuid_hex: Option<&str>,
    auth_hex: Option<&str>,
) -> Ldv2Result<Option<([u8; 16], [u8; 32])>> {
    match (uuid_hex, auth_hex) {
        (Some(uh), Some(ah)) if !uh.is_empty() && !ah.is_empty() => {
            Ok(Some((hex_to_uuid(uh)?, parse_hex_hash32(ah)?)))
        }
        _ => Ok(None),
    }
}

fn open_verified_reader(
    store: &Ldv2Store,
    rel: &str,
    cache_key: &str,
    size_hint: Option<u64>,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
    expected_identity: Option<([u8; 16], [u8; 32])>,
) -> Ldv2Result<ChunkReaderV2> {
    if store.is_local() {
        let r = store.open_chunk_reader(rel, cache_key, key_ring, require_encryption)?;
        if let Some((eu, ea)) = expected_identity {
            r.verify_manifest_identity(&eu, &ea)?;
        }
        Ok(r)
    } else {
        let hint = size_hint.filter(|&sz| sz > 0);
        store.open_chunk_reader_remote_verified_sized(
            rel,
            cache_key,
            hint,
            key_ring,
            require_encryption,
            expected_identity,
        )
    }
}

/// Verifies the BLAKE3-256 content hash encoded in a content-addressed `.ldsv` / `.lds`
/// relative path (e.g. `deletions/<64-hex>.ldsv` or `selections/<view>/<64-hex>.lds`).
fn verify_content_addressed_page(rel: &str, bytes: &[u8]) -> Ldv2Result<()> {
    let fname = rel.rsplit('/').next().unwrap_or(rel);
    let stem = fname
        .strip_suffix(".ldsv")
        .or_else(|| fname.strip_suffix(".lds"))
        .unwrap_or(fname);
    let expected = parse_hex_hash32(stem).map_err(|_| {
        Ldv2Error::InvalidFormat(format!(
            "content-addressed page '{rel}' missing 64-hex BLAKE3 digest in filename"
        ))
    })?;
    let actual = blake3_256(bytes);
    if actual != expected {
        return Err(Ldv2Error::Corruption(format!(
            "BLAKE3 content-hash mismatch for '{rel}': expected {}, got {}",
            hex_hash32(&expected),
            hex_hash32(&actual)
        )));
    }
    Ok(())
}

/// Zero-allocation ascending scan_iter over an optional `RoaringBitmap` deletion vector.
/// Avoids per-row `RoaringBitmap::contains()` binary searches when scanning rows in ascending order.
struct DelCursor<'a> {
    iter: Option<roaring::bitmap::Iter<'a>>,
    next: u32,
}

impl<'a> DelCursor<'a> {
    #[inline]
    fn new(bm: Option<&'a RoaringBitmap>) -> Self {
        match bm {
            Some(b) if !b.is_empty() => {
                let mut it = b.iter();
                let next = it.next().unwrap_or(u32::MAX);
                Self {
                    iter: Some(it),
                    next,
                }
            }
            _ => Self {
                iter: None,
                next: u32::MAX,
            },
        }
    }

    #[inline]
    fn is_deleted(&mut self, row: u32) -> bool {
        let Some(ref mut it) = self.iter else {
            return false;
        };
        if row < self.next {
            return false;
        }
        if row == self.next {
            self.next = it.next().unwrap_or(u32::MAX);
            return true;
        }
        for d in it.by_ref() {
            if d == row {
                self.next = it.next().unwrap_or(u32::MAX);
                return true;
            }
            if d > row {
                self.next = d;
                return false;
            }
        }
        self.next = u32::MAX;
        self.iter = None;
        false
    }
}

/// Builds the strictly ascending list of surviving rows in `0..num_rows` not present in `del_bm`
/// via a single sequential two-pointer run merge (zero per-row `RoaringBitmap::contains()` calls).
fn surviving_rows_excluding(num_rows: u32, del_bm: &RoaringBitmap) -> Vec<u32> {
    if del_bm.is_empty() {
        return (0..num_rows).collect();
    }
    let del_count = del_bm.len() as usize;
    let mut rows = Vec::with_capacity((num_rows as usize).saturating_sub(del_count));
    let mut cur = 0u32;
    for d in del_bm.iter() {
        if d >= num_rows {
            break;
        }
        if cur < d {
            rows.extend(cur..d);
        }
        cur = d.saturating_add(1);
    }
    if cur < num_rows {
        rows.extend(cur..num_rows);
    }
    rows
}

/// Batch-loads a set of unique `.ldsv` deletion pages concurrently via `store.get_many`,
/// parallelizing BLAKE3 verification and LDSV decoding when multiple pages are loaded.
fn load_deletion_pages_batch(
    store: &Ldv2Store,
    rels: &HashSet<String>,
    base_chunk_rows: Option<&HashMap<[u8; 16], u32>>,
) -> Ldv2Result<HashMap<String, HashMap<[u8; 16], RoaringBitmap>>> {
    if rels.is_empty() {
        return Ok(HashMap::new());
    }
    let rel_vec: Vec<String> = rels.iter().cloned().collect();
    let bufs = store.get_many(&rel_vec, 32)?;
    if rel_vec.len() >= 4 {
        let decoded_pages: Vec<(String, HashMap<[u8; 16], RoaringBitmap>)> =
            ldv2_rayon_pool().install(|| {
                rel_vec
                    .into_par_iter()
                    .zip(bufs.into_par_iter())
                    .map(|(rel, bytes)| -> Ldv2Result<(String, HashMap<[u8; 16], RoaringBitmap>)> {
                        verify_content_addressed_page(&rel, &bytes)?;
                        let decoded = decode_ldsv_page(&bytes, base_chunk_rows)?;
                        let mut map = HashMap::with_capacity(decoded.chunks.len());
                        for ch in decoded.chunks {
                            map.insert(ch.chunk_uuid, ch.bitmap);
                        }
                        Ok((rel, map))
                    })
                    .collect::<Ldv2Result<Vec<_>>>()
            })?;
        let mut out = HashMap::with_capacity(decoded_pages.len());
        for (rel, map) in decoded_pages {
            out.insert(rel, map);
        }
        Ok(out)
    } else {
        let mut out = HashMap::with_capacity(rel_vec.len());
        for (rel, bytes) in rel_vec.into_iter().zip(bufs) {
            verify_content_addressed_page(&rel, &bytes)?;
            let decoded = decode_ldsv_page(&bytes, base_chunk_rows)?;
            let mut map = HashMap::with_capacity(decoded.chunks.len());
            for ch in decoded.chunks {
                map.insert(ch.chunk_uuid, ch.bitmap);
            }
            out.insert(rel, map);
        }
        Ok(out)
    }
}

#[derive(Clone, Copy)]
struct InitSegFields<'a> {
    uri_id: u32,
    version_id_idx: u32,
    etag_hint64: u64,
    ftyp_off: u64,
    ftyp_len: u32,
    moov_off: u64,
    moov_len: u32,
    width: u16,
    height: u16,
    timescale: u32,
    track_id: u32,
    extradata: &'a [u8],
}

#[inline]
fn init_seg_hash(e: InitSegFields<'_>) -> u64 {
    let mut buf = [0u8; 56];
    buf[0..4].copy_from_slice(&e.uri_id.to_le_bytes());
    buf[4..8].copy_from_slice(&e.version_id_idx.to_le_bytes());
    buf[8..16].copy_from_slice(&e.etag_hint64.to_le_bytes());
    buf[16..24].copy_from_slice(&e.ftyp_off.to_le_bytes());
    buf[24..28].copy_from_slice(&e.ftyp_len.to_le_bytes());
    buf[28..36].copy_from_slice(&e.moov_off.to_le_bytes());
    buf[36..40].copy_from_slice(&e.moov_len.to_le_bytes());
    buf[40..42].copy_from_slice(&e.width.to_le_bytes());
    buf[42..44].copy_from_slice(&e.height.to_le_bytes());
    buf[44..48].copy_from_slice(&e.timescale.to_le_bytes());
    buf[48..52].copy_from_slice(&e.track_id.to_le_bytes());
    buf[52..56].copy_from_slice(&(e.extradata.len() as u32).to_le_bytes());
    let h1 = xxh3_64(&buf);
    let h2 = xxh3_64(e.extradata);
    h1.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ h2.rotate_left(17)
}

#[inline]
fn init_seg_eq(a: &InitSegmentEntry, b: InitSegFields<'_>) -> bool {
    a.uri_id == b.uri_id
        && a.version_id_idx == b.version_id_idx
        && a.etag_hint64 == b.etag_hint64
        && a.ftyp_off == b.ftyp_off
        && a.ftyp_len == b.ftyp_len
        && a.moov_off == b.moov_off
        && a.moov_len == b.moov_len
        && a.width == b.width
        && a.height == b.height
        && a.timescale == b.timescale
        && a.track_id == b.track_id
        && a.extradata.as_slice() == b.extradata
}

enum IdBucket {
    One(u32),
    Many(Vec<u32>),
}

impl IdBucket {
    #[inline]
    fn push_id(&mut self, id: u32) {
        match self {
            Self::One(first) => {
                let f = *first;
                *self = Self::Many(vec![f, id]);
            }
            Self::Many(v) => v.push(id),
        }
    }
}

/// Deduplicating merger for `BlobRefTables` across compacted chunks (remaps `uri_id`,
/// `version_id_idx`, and `init_segment_id` cleanly on `BlobRefRow` / `VideoSegmentRow` while
/// preserving `ns_id = 0` as standalone full-URI, protecting manifest-passthrough `ns_id`s from
/// chunk-local namespace collisions in any chunk ordering, and rejecting out-of-bounds indices).
#[derive(Default)]
struct BlobRefTableMerger {
    tables: BlobRefTables,
    ns_by_id: HashMap<u32, String>,
    ns_by_prefix: HashMap<String, u32>,
    reserved_ns_ids: HashSet<u32>,
    passthrough_ns_ids: HashSet<u32>,
    /// Borrowed-lookup index `(ns_id, xxh3_64(path)) -> uri_id bucket` (eliminates per-lookup
    /// `String::clone` and duplicate URI string storage).
    uri_map: HashMap<(u32, u64), IdBucket>,
    ver_map: HashMap<String, u32>,
    /// Borrowed-lookup index `init_seg_hash -> init_segment_id bucket` (eliminates per-lookup
    /// `extradata.clone` and duplicate `InitSegmentEntry` storage).
    init_map: HashMap<u64, IdBucket>,
}

impl BlobRefTableMerger {
    fn is_empty(&self) -> bool {
        self.tables.ns_table.is_empty()
            && self.tables.uri_table.is_empty()
            && self.tables.version_id_table.is_empty()
            && self.tables.init_segment_table.is_empty()
    }

    fn alloc_fresh_ns_id(&self) -> u32 {
        let mut cand = 1u32;
        while self.ns_by_id.contains_key(&cand)
            || self.reserved_ns_ids.contains(&cand)
            || self.passthrough_ns_ids.contains(&cand)
        {
            cand = cand.saturating_add(1);
        }
        cand
    }

    /// Relocates a previously-allocated chunk-local `ns_id` (`old_id`) to a fresh non-colliding
    /// ID when a later chunk introduces `old_id` as an immutable manifest-passthrough `ns_id`.
    fn relocate_local_ns_id(&mut self, old_id: u32) {
        let Some(prefix) = self.ns_by_id.remove(&old_id) else {
            return;
        };
        self.passthrough_ns_ids.insert(old_id);
        let new_id = self.alloc_fresh_ns_id();
        self.ns_by_id.insert(new_id, prefix.clone());
        self.ns_by_prefix.insert(prefix, new_id);
        for (id, _) in &mut self.tables.ns_table {
            if *id == old_id {
                *id = new_id;
            }
        }
        // Rewrite existing uri_table + uri_map entries that belonged to the relocated local ns_id.
        // Because `old_id` was in `ns_by_id`, no prior passthrough URI could have used `old_id`.
        let mut new_uri_map: HashMap<(u32, u64), IdBucket> =
            HashMap::with_capacity(self.tables.uri_table.len());
        for (idx, (ns_id, path)) in self.tables.uri_table.iter_mut().enumerate() {
            if *ns_id == old_id {
                *ns_id = new_id;
            }
            let key = (*ns_id, xxh3_64(path.as_bytes()));
            match new_uri_map.get_mut(&key) {
                Some(bucket) => bucket.push_id(idx as u32),
                None => {
                    new_uri_map.insert(key, IdBucket::One(idx as u32));
                }
            }
        }
        self.uri_map = new_uri_map;
    }

    #[inline]
    fn lookup_uri(&self, ns_id: u32, path: &str) -> Option<u32> {
        let bucket = self.uri_map.get(&(ns_id, xxh3_64(path.as_bytes())))?;
        match bucket {
            IdBucket::One(id) => {
                let (k_ns, k_path) = &self.tables.uri_table[*id as usize];
                (*k_ns == ns_id && k_path == path).then_some(*id)
            }
            IdBucket::Many(ids) => ids.iter().copied().find(|&id| {
                let (k_ns, k_path) = &self.tables.uri_table[id as usize];
                *k_ns == ns_id && k_path == path
            }),
        }
    }

    #[inline]
    fn lookup_init_seg(&self, cand: InitSegFields<'_>) -> Option<u32> {
        let bucket = self.init_map.get(&init_seg_hash(cand))?;
        match bucket {
            IdBucket::One(id) => {
                init_seg_eq(&self.tables.init_segment_table[*id as usize], cand).then_some(*id)
            }
            IdBucket::Many(ids) => ids
                .iter()
                .copied()
                .find(|&id| init_seg_eq(&self.tables.init_segment_table[id as usize], cand)),
        }
    }

    fn merge_table(&mut self, src: &BlobRefTables) -> Ldv2Result<(Vec<u32>, Vec<u32>, Vec<u32>)> {
        let src_local_ns: HashSet<u32> = src.ns_table.iter().map(|&(id, _)| id).collect();
        // Identify manifest-passthrough `ns_id`s referenced by `src.uri_table` without a local
        // `src.ns_table` entry, and relocate any previously-allocated local namespace using them.
        for &(old_ns, _) in &src.uri_table {
            if old_ns != 0 && !src_local_ns.contains(&old_ns) {
                if self.ns_by_id.contains_key(&old_ns) {
                    self.relocate_local_ns_id(old_ns);
                } else {
                    self.passthrough_ns_ids.insert(old_ns);
                }
            }
        }
        // Reserve all non-zero ns_ids referenced in this chunk's ns_table or uri_table so
        // fresh collision-resolution IDs never collide with passthrough manifest ns_ids.
        for (old_ns, _) in &src.ns_table {
            if *old_ns != 0 {
                self.reserved_ns_ids.insert(*old_ns);
            }
        }
        for (old_ns, _) in &src.uri_table {
            if *old_ns != 0 {
                self.reserved_ns_ids.insert(*old_ns);
            }
        }

        let mut ns_remap: HashMap<u32, u32> = HashMap::with_capacity(src.ns_table.len());
        for (old_ns, prefix) in &src.ns_table {
            let new_ns = if self.ns_by_id.get(old_ns).is_some_and(|p| p == prefix) {
                *old_ns
            } else if *old_ns != 0
                && !self.ns_by_id.contains_key(old_ns)
                && !self.passthrough_ns_ids.contains(old_ns)
            {
                self.tables.ns_table.push((*old_ns, prefix.clone()));
                self.ns_by_id.insert(*old_ns, prefix.clone());
                self.ns_by_prefix.entry(prefix.clone()).or_insert(*old_ns);
                *old_ns
            } else if *old_ns == 0 && prefix.is_empty() && !self.ns_by_id.contains_key(&0) {
                self.tables.ns_table.push((0, String::new()));
                self.ns_by_id.insert(0, String::new());
                0
            } else if let Some(&existing_id) = self.ns_by_prefix.get(prefix) {
                existing_id
            } else {
                let id = self.alloc_fresh_ns_id();
                self.tables.ns_table.push((id, prefix.clone()));
                self.ns_by_id.insert(id, prefix.clone());
                self.ns_by_prefix.insert(prefix.clone(), id);
                id
            };
            ns_remap.insert(*old_ns, new_ns);
        }

        let mut uri_remap = Vec::with_capacity(src.uri_table.len());
        for (old_ns, path) in &src.uri_table {
            let new_ns = ns_remap.get(old_ns).copied().unwrap_or(*old_ns);
            let new_uid = if let Some(id) = self.lookup_uri(new_ns, path) {
                id
            } else {
                let id = self.tables.uri_table.len() as u32;
                let hash = xxh3_64(path.as_bytes());
                self.tables.uri_table.push((new_ns, path.clone()));
                match self.uri_map.get_mut(&(new_ns, hash)) {
                    Some(bucket) => bucket.push_id(id),
                    None => {
                        self.uri_map.insert((new_ns, hash), IdBucket::One(id));
                    }
                }
                id
            };
            uri_remap.push(new_uid);
        }

        let mut ver_remap = Vec::with_capacity(src.version_id_table.len());
        for vid in &src.version_id_table {
            let new_vid = if let Some(&id) = self.ver_map.get(vid) {
                id
            } else {
                let id = self.tables.version_id_table.len() as u32;
                self.tables.version_id_table.push(vid.clone());
                self.ver_map.insert(vid.clone(), id);
                id
            };
            ver_remap.push(new_vid);
        }

        let mut init_remap = Vec::with_capacity(src.init_segment_table.len());
        for (seg_idx, e) in src.init_segment_table.iter().enumerate() {
            let new_uri = *uri_remap.get(e.uri_id as usize).ok_or_else(|| {
                Ldv2Error::InvalidFormat(format!(
                    "init_segment_table[{seg_idx}] uri_id {} out of range (uri_table len {})",
                    e.uri_id,
                    uri_remap.len()
                ))
            })?;
            let new_ver = if e.version_id_idx == u32::MAX {
                u32::MAX
            } else {
                *ver_remap.get(e.version_id_idx as usize).ok_or_else(|| {
                    Ldv2Error::InvalidFormat(format!(
                        "init_segment_table[{seg_idx}] version_id_idx {} out of range (version_id_table len {})",
                        e.version_id_idx,
                        ver_remap.len()
                    ))
                })?
            };
            let fields = InitSegFields {
                uri_id: new_uri,
                version_id_idx: new_ver,
                etag_hint64: e.etag_hint64,
                ftyp_off: e.ftyp_off,
                ftyp_len: e.ftyp_len,
                moov_off: e.moov_off,
                moov_len: e.moov_len,
                width: e.width,
                height: e.height,
                timescale: e.timescale,
                track_id: e.track_id,
                extradata: e.extradata.as_slice(),
            };
            let new_id = if let Some(id) = self.lookup_init_seg(fields) {
                id
            } else {
                let id = self.tables.init_segment_table.len() as u32;
                let hash = init_seg_hash(fields);
                self.tables.init_segment_table.push(InitSegmentEntry {
                    uri_id: fields.uri_id,
                    version_id_idx: fields.version_id_idx,
                    etag_hint64: fields.etag_hint64,
                    ftyp_off: fields.ftyp_off,
                    ftyp_len: fields.ftyp_len,
                    moov_off: fields.moov_off,
                    moov_len: fields.moov_len,
                    width: fields.width,
                    height: fields.height,
                    timescale: fields.timescale,
                    track_id: fields.track_id,
                    extradata: e.extradata.clone(),
                });
                match self.init_map.get_mut(&hash) {
                    Some(bucket) => bucket.push_id(id),
                    None => {
                        self.init_map.insert(hash, IdBucket::One(id));
                    }
                }
                id
            };
            init_remap.push(new_id);
        }

        Ok((uri_remap, ver_remap, init_remap))
    }

    fn remap_column(
        &mut self,
        col: &mut DecodedColumn,
        src_tables: Option<&BlobRefTables>,
    ) -> Ldv2Result<()> {
        let Some(src) = src_tables else {
            return Ok(());
        };
        let valid = col.validity.as_deref();
        match &mut col.values {
            DecodedValues::BlobRef(rows) => {
                let (uri_remap, ver_remap, _) = self.merge_table(src)?;
                for (i, r) in rows.iter_mut().enumerate() {
                    if valid.is_some_and(|v| v[i] == 0) {
                        continue;
                    }
                    r.uri_id = *uri_remap.get(r.uri_id as usize).ok_or_else(|| {
                        Ldv2Error::InvalidFormat(format!(
                            "BlobRef row {i} uri_id {} out of range (uri_table len {})",
                            r.uri_id,
                            uri_remap.len()
                        ))
                    })?;
                    if r.version_id_idx != u32::MAX {
                        r.version_id_idx =
                            *ver_remap.get(r.version_id_idx as usize).ok_or_else(|| {
                                Ldv2Error::InvalidFormat(format!(
                                    "BlobRef row {i} version_id_idx {} out of range (version_id_table len {})",
                                    r.version_id_idx,
                                    ver_remap.len()
                                ))
                            })?;
                    }
                }
            }
            DecodedValues::VideoSegment(rows) => {
                let (uri_remap, ver_remap, init_remap) = self.merge_table(src)?;
                for (i, r) in rows.iter_mut().enumerate() {
                    if valid.is_some_and(|v| v[i] == 0) {
                        continue;
                    }
                    r.uri_id = *uri_remap.get(r.uri_id as usize).ok_or_else(|| {
                        Ldv2Error::InvalidFormat(format!(
                            "VideoSegment row {i} uri_id {} out of range (uri_table len {})",
                            r.uri_id,
                            uri_remap.len()
                        ))
                    })?;
                    if r.init_segment_id != u32::MAX {
                        r.init_segment_id =
                            *init_remap.get(r.init_segment_id as usize).ok_or_else(|| {
                                Ldv2Error::InvalidFormat(format!(
                                    "VideoSegment row {i} init_segment_id {} out of range (init_segment_table len {})",
                                    r.init_segment_id,
                                    init_remap.len()
                                ))
                            })?;
                    }
                    if r.version_id_idx != u32::MAX {
                        r.version_id_idx =
                            *ver_remap.get(r.version_id_idx as usize).ok_or_else(|| {
                                Ldv2Error::InvalidFormat(format!(
                                    "VideoSegment row {i} version_id_idx {} out of range (version_id_table len {})",
                                    r.version_id_idx,
                                    ver_remap.len()
                                ))
                            })?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn reader_codec_for_col(reader: &ChunkReaderV2, col_idx: usize) -> (u8, u8, bool) {
    let desc = &reader.columns[col_idx];
    let align_4k = (desc.flags & COL_FLAG_ALIGN_4K) != 0;
    if desc.encoding_id == ENC_PACKED_GROUP_MEMBER {
        if let Some(g) = reader.groups.iter().find(|g| g.group_id == desc.group_id) {
            return (g.codec_id, g.codec_param, align_4k);
        }
    }
    (desc.codec_id, desc.codec_param, align_4k)
}

fn ensure_base_reader<'a>(
    store: &Ldv2Store,
    slot: &'a mut Option<Arc<ChunkReaderV2>>,
    hint: &BaseChunkHint<'_>,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<&'a ChunkReaderV2> {
    if slot.is_none() {
        let expected_id = parse_expected_identity(Some(hint.uuid_hex), hint.footer_auth_hex)?;
        let r = open_verified_reader(
            store,
            hint.rel,
            &format!("chunk:{}", hint.uuid_hex),
            Some(hint.chunk_bytes),
            key_ring,
            require_encryption,
            expected_id,
        )?;
        *slot = Some(Arc::new(r));
    }
    Ok(slot.as_deref().unwrap())
}

/// Batch-preloads multiple base columns from a remote chunk in a single coalesced Range GET
/// using `LDPG` `chunk_bytes`/footer/span hints + manifest identity enforcement.
fn preload_base_cols_remote_batch(
    store: &Ldv2Store,
    base_reader_slot: &Option<Arc<ChunkReaderV2>>,
    hint: &BaseChunkHint<'_>,
    requests: &[(String, u32, Option<&ColSchemaSpec>)],
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<HashMap<String, DecodedColumn>> {
    if store.is_local() || base_reader_slot.is_some() || requests.len() <= 1 {
        return Ok(HashMap::new());
    }
    if requests.iter().any(|(_, _, sp)| {
        sp.is_some_and(|s| matches!(s.logical_type_id, TYPE_BLOB_REF | TYPE_VIDEO_SEGMENT))
    }) {
        return Ok(HashMap::new());
    }
    let expected_id = parse_expected_identity(Some(hint.uuid_hex), hint.footer_auth_hex)?;
    let flids: Vec<usize> = requests.iter().map(|(_, f, _)| *f as usize).collect();
    match store.read_chunk_columns_remote_with_spans_verified(
        hint.rel,
        &format!("chunk:{}", hint.uuid_hex),
        hint.chunk_bytes,
        &flids,
        &[],
        None,
        hint.spans,
        hint.footer_off,
        hint.footer_len,
        key_ring,
        require_encryption,
        expected_id,
    ) {
        Ok((cols, _, _)) if cols.len() == requests.len() => {
            let mut out = HashMap::with_capacity(cols.len());
            for ((cname, _, sp), col) in requests.iter().zip(cols) {
                let final_col = match sp {
                    Some(s) => widen_decoded_column(col, s)?,
                    None => col,
                };
                out.insert(cname.clone(), final_col);
            }
            Ok(out)
        }
        Err(e @ (Ldv2Error::Crypto(_) | Ldv2Error::Corruption(_))) => Err(e),
        _ => Ok(HashMap::new()),
    }
}

/// Reads a single column from a base chunk, using remote HTTP range projection with `LDPG`
/// directory hints + manifest identity verification when on a cloud store and no full-chunk
/// `ChunkReaderV2` is already open.
#[allow(clippy::too_many_arguments)]
fn read_base_col_projected(
    store: &Ldv2Store,
    base_reader_slot: &mut Option<Arc<ChunkReaderV2>>,
    hint: &BaseChunkHint<'_>,
    flid: u32,
    spec: Option<&ColSchemaSpec>,
    num_rows: usize,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<DecodedColumn> {
    if let Some(br) = base_reader_slot.as_deref() {
        if let Some(&idx) = br.id_to_index.get(&flid) {
            return br.read_column_by_index(idx);
        } else if let Some(sp) = spec {
            return synthesize_default_column(sp, num_rows);
        } else {
            return Err(Ldv2Error::InvalidArgument(format!(
                "base column_id {flid} missing from {}",
                hint.rel
            )));
        }
    }
    let needs_blob_tables =
        spec.is_some_and(|s| matches!(s.logical_type_id, TYPE_BLOB_REF | TYPE_VIDEO_SEGMENT));
    if !store.is_local() && !needs_blob_tables {
        let expected_id = parse_expected_identity(Some(hint.uuid_hex), hint.footer_auth_hex)?;
        match store.read_chunk_columns_remote_with_spans_verified(
            hint.rel,
            &format!("chunk:{}", hint.uuid_hex),
            hint.chunk_bytes,
            &[flid as usize],
            &[],
            None,
            hint.spans,
            hint.footer_off,
            hint.footer_len,
            key_ring,
            require_encryption,
            expected_id,
        ) {
            Ok((mut cols, _, _)) if !cols.is_empty() => return Ok(cols.remove(0)),
            Err(Ldv2Error::InvalidArgument(ref msg))
                if spec.is_some() && msg.contains("not found in chunk") =>
            {
                return synthesize_default_column(spec.unwrap(), num_rows);
            }
            Err(e) => return Err(e),
            _ => {}
        }
    }
    let br = ensure_base_reader(store, base_reader_slot, hint, key_ring, require_encryption)?;
    if let Some(&idx) = br.id_to_index.get(&flid) {
        br.read_column_by_index(idx)
    } else if let Some(sp) = spec {
        synthesize_default_column(sp, num_rows)
    } else {
        Err(Ldv2Error::InvalidArgument(format!(
            "base column_id {flid} missing from {}",
            hint.rel
        )))
    }
}

/// Resolves a logical column for a chunk across base, dense overlay, sparse overlay, or schema default,
/// and widens it to `spec` (if provided) so post-`cast_columns` / widened chunks stay consistent.
#[allow(clippy::too_many_arguments)]
fn read_resolved_col(
    store: &Ldv2Store,
    base_reader_slot: &mut Option<Arc<ChunkReaderV2>>,
    hint: &BaseChunkHint<'_>,
    sidecar_readers: &mut HashMap<String, Arc<ChunkReaderV2>>,
    src: &ColReadSource,
    spec: Option<&ColSchemaSpec>,
    num_rows: usize,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<DecodedColumn> {
    read_resolved_col_ex(
        store,
        base_reader_slot,
        hint,
        sidecar_readers,
        src,
        spec,
        num_rows,
        key_ring,
        require_encryption,
        None,
    )
}

/// Same as `read_resolved_col`, and when `blob_merger` is `Some`, remaps `BlobRef`/`VideoSegment`
/// table indices from the exact owning reader (`base_reader` vs `sidecar_reader`, including per-source
/// remapping BEFORE `merge_sparse_overlay_column` on sparse overlays).
#[allow(clippy::too_many_arguments)]
fn read_resolved_col_ex(
    store: &Ldv2Store,
    base_reader_slot: &mut Option<Arc<ChunkReaderV2>>,
    hint: &BaseChunkHint<'_>,
    sidecar_readers: &mut HashMap<String, Arc<ChunkReaderV2>>,
    src: &ColReadSource,
    spec: Option<&ColSchemaSpec>,
    num_rows: usize,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
    mut blob_merger: Option<&mut BlobRefTableMerger>,
) -> Ldv2Result<DecodedColumn> {
    let raw_col = match src {
        ColReadSource::Base {
            file_local_column_id,
        } => {
            let mut c = read_base_col_projected(
                store,
                base_reader_slot,
                hint,
                *file_local_column_id,
                spec,
                num_rows,
                key_ring,
                require_encryption,
            )?;
            if let Some(ref mut m) = blob_merger {
                if matches!(
                    c.values,
                    DecodedValues::BlobRef(_) | DecodedValues::VideoSegment(_)
                ) {
                    if base_reader_slot.is_none() {
                        let _ = ensure_base_reader(
                            store,
                            base_reader_slot,
                            hint,
                            key_ring,
                            require_encryption,
                        )?;
                    }
                    m.remap_column(
                        &mut c,
                        base_reader_slot
                            .as_deref()
                            .and_then(|br| br.blob_ref_tables.as_ref()),
                    )?;
                }
            }
            c
        }
        ColReadSource::Sidecar {
            rel_path,
            file_local_column_id,
            fallback_base_flid,
            expected_uuid_hex,
            expected_footer_auth_hex,
            chunk_bytes,
            ..
        } => {
            if !sidecar_readers.contains_key(rel_path) {
                let sc_expected_id = parse_expected_identity(
                    expected_uuid_hex.as_deref(),
                    expected_footer_auth_hex.as_deref(),
                )?;
                let r = open_verified_reader(
                    store,
                    rel_path,
                    &sidecar_cache_key(rel_path),
                    Some(*chunk_bytes),
                    key_ring,
                    require_encryption,
                    sc_expected_id,
                )?;
                sidecar_readers.insert(rel_path.clone(), Arc::new(r));
            }
            let sr = Arc::clone(&sidecar_readers[rel_path]);
            let Some(&s_idx) = sr.id_to_index.get(file_local_column_id) else {
                if let Some(fb) = fallback_base_flid {
                    let mut c = read_base_col_projected(
                        store,
                        base_reader_slot,
                        hint,
                        *fb,
                        spec,
                        num_rows,
                        key_ring,
                        require_encryption,
                    )?;
                    if let Some(ref mut m) = blob_merger {
                        if matches!(
                            c.values,
                            DecodedValues::BlobRef(_) | DecodedValues::VideoSegment(_)
                        ) {
                            if base_reader_slot.is_none() {
                                let _ = ensure_base_reader(
                                    store,
                                    base_reader_slot,
                                    hint,
                                    key_ring,
                                    require_encryption,
                                )?;
                            }
                            m.remap_column(
                                &mut c,
                                base_reader_slot
                                    .as_deref()
                                    .and_then(|br| br.blob_ref_tables.as_ref()),
                            )?;
                        }
                    }
                    return match spec {
                        Some(sp) => widen_decoded_column(c, sp),
                        None => Ok(c),
                    };
                }
                if let Some(sp) = spec {
                    return synthesize_default_column(sp, num_rows);
                }
                return Err(Ldv2Error::InvalidArgument(format!(
                    "sidecar column_id {file_local_column_id} missing from {rel_path}"
                )));
            };
            let mut patch_col = sr.read_column_by_index(s_idx)?;
            if let Some(ref smap) = sr.sparse_row_map {
                let fb = fallback_base_flid.ok_or_else(|| {
                    Ldv2Error::InvalidFormat(format!(
                        "sparse sidecar {rel_path} requires fallback_base_flid"
                    ))
                })?;
                let mut base_col = read_base_col_projected(
                    store,
                    base_reader_slot,
                    hint,
                    fb,
                    spec,
                    num_rows,
                    key_ring,
                    require_encryption,
                )?;
                if let Some(ref mut m) = blob_merger {
                    if matches!(
                        base_col.values,
                        DecodedValues::BlobRef(_) | DecodedValues::VideoSegment(_)
                    ) {
                        if base_reader_slot.is_none() {
                            let _ = ensure_base_reader(
                                store,
                                base_reader_slot,
                                hint,
                                key_ring,
                                require_encryption,
                            )?;
                        }
                        m.remap_column(
                            &mut base_col,
                            base_reader_slot
                                .as_deref()
                                .and_then(|br| br.blob_ref_tables.as_ref()),
                        )?;
                    }
                    if matches!(
                        patch_col.values,
                        DecodedValues::BlobRef(_) | DecodedValues::VideoSegment(_)
                    ) {
                        m.remap_column(&mut patch_col, sr.blob_ref_tables.as_ref())?;
                    }
                }
                // Widen BOTH base_col and patch_col to target `spec` BEFORE sparse merge so a
                // narrower older sparse patch never narrows a wider synthesized default!
                if let Some(sp) = spec {
                    base_col = widen_decoded_column(base_col, sp)?;
                    patch_col = widen_decoded_column(patch_col, sp)?;
                }
                merge_sparse_overlay_column(&base_col, &patch_col, smap)?
            } else {
                if let Some(ref mut m) = blob_merger {
                    if matches!(
                        patch_col.values,
                        DecodedValues::BlobRef(_) | DecodedValues::VideoSegment(_)
                    ) {
                        m.remap_column(&mut patch_col, sr.blob_ref_tables.as_ref())?;
                    }
                }
                patch_col
            }
        }
        ColReadSource::Default => {
            let sp = spec.ok_or_else(|| {
                Ldv2Error::InvalidArgument("ColReadSource::Default requires ColSchemaSpec".into())
            })?;
            return synthesize_default_column(sp, num_rows);
        }
    };
    match spec {
        Some(sp) => widen_decoded_column(raw_col, sp),
        None => Ok(raw_col),
    }
}

fn should_use_sparse_overlay(k: usize, num_rows: usize, logical_type_id: u16) -> bool {
    if k == 0 || k >= num_rows || num_rows <= 4 {
        return false;
    }
    if matches!(logical_type_id, TYPE_UTF8 | TYPE_BINARY) {
        k * 4 < num_rows * 3 // < 75% rows touched for variable-length blobs/strings
    } else {
        k * 5 < num_rows // < 20% rows touched for fixed-width scalars/tensors
    }
}

fn choose_ldsv_weight_codec(chunks: &[ChunkSelectionInput], has_weights: bool) -> u8 {
    if !has_weights {
        return LDSV_WEIGHTS_F32;
    }
    let all_uniform = chunks.iter().all(|c| {
        let Some(ref ws) = c.weights else {
            return true;
        };
        if ws.is_empty() {
            return true;
        }
        let first = ws[0].to_bits();
        ws.iter().all(|w| w.to_bits() == first)
    });
    if all_uniform {
        LDSV_WEIGHTS_UNIFORM_F32
    } else {
        LDSV_WEIGHTS_F32
    }
}

// =============================================================================
// 1. Adaptive Sparse / Dense Column-Overlay Update Engine (Xet-style dedup!)
// =============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
pub enum OverlayOp {
    UpdateBroadcast {
        pred: CrudPred,
        patches: HashMap<String, ScalarValue>,
    },
    UpdateSparse {
        /// Map: `col_name -> [(local_row, new_val)]` for this chunk.
        patches_by_col: HashMap<String, Vec<(u32, ScalarValue)>>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverlayTargetCol {
    pub spec: ColSchemaSpec,
    /// Existing overlay `.col.ld2` rel_path for this chunk (if any), for anti-fragmentation merge.
    #[serde(default)]
    pub existing_overlay_rel: Option<String>,
    /// File-local column ID inside the existing overlay (if any).
    #[serde(default)]
    pub existing_overlay_flid: Option<u32>,
    /// Expected sidecar UUID hex for manifest identity enforcement.
    #[serde(default)]
    pub existing_overlay_uuid_hex: Option<String>,
    /// Expected sidecar footer auth / BLAKE3 hex for manifest identity enforcement.
    #[serde(default)]
    pub existing_overlay_footer_auth_hex: Option<String>,
    /// Optional size hint for existing overlay sidecar.
    #[serde(default)]
    pub existing_overlay_chunk_bytes: u64,
    /// Base chunk file-local column ID (for fallback or dense promotion).
    #[serde(default)]
    pub fallback_base_flid: Option<u32>,
    /// True if writing a full sidecar layer (e.g., updating a multi-column non-overlay sidecar layer);
    /// false for per-column adaptive sparse/dense overlay layers.
    #[serde(default)]
    pub force_dense: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverlayChunkTask {
    pub page_idx: usize,
    pub slot_idx: usize,
    pub base_rel: String,
    pub base_uuid_hex: String,
    pub base_schema_fp: u64,
    pub num_rows: u32,
    #[serde(default)]
    pub base_footer_auth_hex: Option<String>,
    #[serde(default)]
    pub chunk_bytes: u64,
    #[serde(default)]
    pub footer_off: u64,
    #[serde(default)]
    pub footer_len: u32,
    #[serde(default)]
    pub spans: Option<Vec<DirSpanEntry>>,
    #[serde(default)]
    pub del_page_rel: Option<String>,
    /// Read sources for predicate / target columns in this chunk.
    pub col_sources: HashMap<String, ColReadSource>,
    /// Target column specs for this chunk (keyed by column name).
    pub targets: Vec<OverlayTargetCol>,
    /// Per-chunk sparse ops (optional; merged with global `plan.ops`).
    #[serde(default)]
    pub chunk_sparse_ops: Vec<OverlayOp>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverlayUpdatePlan {
    pub chunks: Vec<OverlayChunkTask>,
    /// Global ops applied to every candidate chunk in order.
    pub ops: Vec<OverlayOp>,
    /// Schema specs for predicate columns (for Default synthesis if needed).
    #[serde(default)]
    pub col_specs: HashMap<String, ColSchemaSpec>,
    pub base_snap_hash_hex: String,
    #[serde(default)]
    pub key_id: Option<u32>,
    #[serde(default)]
    pub max_workers: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverlayColOutcome {
    pub col_name: String,
    pub sidecar_entry: CrudSidecarDirEntryJson,
    pub is_sparse: bool,
    pub patched_rows: usize,
    pub bytes_written: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverlayChunkOutcome {
    pub page_idx: usize,
    pub slot_idx: usize,
    pub col_outcomes: Vec<OverlayColOutcome>,
    pub rows_updated: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverlayUpdateResult {
    pub chunk_outcomes: Vec<OverlayChunkOutcome>,
    pub total_rows_updated: usize,
    pub total_bytes_written: u64,
}

pub fn execute_overlay_update(
    store: &Ldv2Store,
    plan: OverlayUpdatePlan,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<OverlayUpdateResult> {
    let enc_opt = resolve_write_encryption(plan.key_id, key_ring, require_encryption)?;
    if plan.chunks.is_empty() {
        return Ok(OverlayUpdateResult {
            chunk_outcomes: Vec::new(),
            total_rows_updated: 0,
            total_bytes_written: 0,
        });
    }
    let snap_hash16 = parse_snap_hash16(&plan.base_snap_hash_hex)?;

    // Pre-load unique deletion pages concurrently once to avoid re-reading per chunk.
    let unique_del_rels: HashSet<String> = plan
        .chunks
        .iter()
        .filter_map(|c| c.del_page_rel.clone())
        .collect();
    let del_pages_cache = load_deletion_pages_batch(store, &unique_del_rels, None)?;

    let written_rels = Mutex::new(Vec::<String>::new());

    let chunk_results: Vec<Option<OverlayChunkOutcome>> = run_in_pool(plan.max_workers, || {
        plan.chunks
            .par_iter()
            .map(|task| -> Ldv2Result<Option<OverlayChunkOutcome>> {
                let n = task.num_rows as usize;
                let base_uuid = hex_to_uuid(&task.base_uuid_hex)?;
                let base_hint = BaseChunkHint {
                    rel: &task.base_rel,
                    uuid_hex: &task.base_uuid_hex,
                    footer_auth_hex: task.base_footer_auth_hex.as_deref(),
                    chunk_bytes: task.chunk_bytes,
                    footer_off: task.footer_off,
                    footer_len: task.footer_len,
                    spans: task.spans.as_deref(),
                };
                let del_bm = task
                    .del_page_rel
                    .as_ref()
                    .and_then(|rel| del_pages_cache.get(rel))
                    .and_then(|m| m.get(&base_uuid));
                if let Some(mx) = del_bm.and_then(|bm| bm.max()) {
                    if mx >= task.num_rows {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "LDSV deletion bitmap row {mx} >= base chunk num_rows {}",
                            task.num_rows
                        )));
                    }
                }

                let mut base_reader: Option<Arc<ChunkReaderV2>> = None;
                let mut sidecar_readers: HashMap<String, Arc<ChunkReaderV2>> = HashMap::new();
                let mut loaded_cols: HashMap<String, DecodedColumn> = HashMap::new();
                let target_names: HashSet<&str> =
                    task.targets.iter().map(|t| t.spec.name.as_str()).collect();
                let target_specs_by_name: HashMap<&str, &ColSchemaSpec> = task
                    .targets
                    .iter()
                    .map(|t| (t.spec.name.as_str(), &t.spec))
                    .collect();

                // Map: col_name -> BTreeMap<local_row, ScalarValue> (ordered for sparse RoaringBitmap!)
                let mut pending_patches: HashMap<String, BTreeMap<u32, ScalarValue>> =
                    HashMap::new();
                let mut touched_rows_union = RoaringBitmap::new();

                // Helper to execute one op against this chunk.
                let mut run_op = |op: &OverlayOp| -> Ldv2Result<()> {
                    match op {
                        OverlayOp::UpdateBroadcast { pred, patches } => {
                            let mut pcols = Vec::new();
                            pred.referenced_columns(&mut pcols);
                            // Batch-preload all uncached Base predicate columns in 1 Range GET on cloud!
                            let mut batch_reqs: Vec<(String, u32, Option<&ColSchemaSpec>)> =
                                Vec::new();
                            for pc in &pcols {
                                if !loaded_cols.contains_key(pc) {
                                    if let Some(ColReadSource::Base {
                                        file_local_column_id,
                                    }) = task.col_sources.get(pc)
                                    {
                                        let sp = plan.col_specs.get(pc).or_else(|| {
                                            target_specs_by_name.get(pc.as_str()).copied()
                                        });
                                        batch_reqs.push((pc.clone(), *file_local_column_id, sp));
                                    }
                                }
                            }
                            if batch_reqs.len() > 1 {
                                let preloaded = preload_base_cols_remote_batch(
                                    store,
                                    &base_reader,
                                    &base_hint,
                                    &batch_reqs,
                                    key_ring,
                                    require_encryption,
                                )?;
                                for (pc, mut col) in preloaded {
                                    if let Some(prior) = pending_patches.get(&pc) {
                                        let pairs: Vec<(u32, ScalarValue)> =
                                            prior.iter().map(|(&r, v)| (r, v.clone())).collect();
                                        patch_decoded_column_sparse(&mut col, &pairs)?;
                                    }
                                    loaded_cols.insert(pc, col);
                                }
                            }
                            for pc in &pcols {
                                if !loaded_cols.contains_key(pc) {
                                    let src = task.col_sources.get(pc).ok_or_else(|| {
                                        Ldv2Error::InvalidArgument(format!(
                                            "missing col_source for predicate col '{pc}'"
                                        ))
                                    })?;
                                    let sp = plan
                                        .col_specs
                                        .get(pc)
                                        .or_else(|| target_specs_by_name.get(pc.as_str()).copied());
                                    let mut col = read_resolved_col(
                                        store,
                                        &mut base_reader,
                                        &base_hint,
                                        &mut sidecar_readers,
                                        src,
                                        sp,
                                        n,
                                        key_ring,
                                        require_encryption,
                                    )?;
                                    // Replay any prior op patches on `pc` so sequential ops see fresh state!
                                    if let Some(prior) = pending_patches.get(pc) {
                                        let pairs: Vec<(u32, ScalarValue)> =
                                            prior.iter().map(|(&r, v)| (r, v.clone())).collect();
                                        patch_decoded_column_sparse(&mut col, &pairs)?;
                                    }
                                    loaded_cols.insert(pc.clone(), col);
                                }
                            }
                            let mask = evaluate_pred(pred, &loaded_cols, n)?;
                            let mut matched_indices: Vec<u32> = Vec::new();
                            for (i, &m) in mask.iter().enumerate() {
                                if m {
                                    let r = i as u32;
                                    if del_bm.is_none_or(|bm| !bm.contains(r)) {
                                        matched_indices.push(r);
                                    }
                                }
                            }
                            if matched_indices.is_empty() {
                                return Ok(());
                            }
                            let touches_any_target =
                                patches.keys().any(|k| target_names.contains(k.as_str()));
                            if touches_any_target {
                                for &r in &matched_indices {
                                    touched_rows_union.insert(r);
                                }
                            }
                            for (cname, val) in patches {
                                let entry = pending_patches.entry(cname.clone()).or_default();
                                for &r in &matched_indices {
                                    entry.insert(r, val.clone());
                                }
                                // Keep loaded_cols consistent if a later op reads this updated column!
                                if let Some(existing_col) = loaded_cols.get_mut(cname) {
                                    let mut live_mask = vec![false; n];
                                    for &r in &matched_indices {
                                        live_mask[r as usize] = true;
                                    }
                                    patch_decoded_column_broadcast(existing_col, &live_mask, val)?;
                                }
                            }
                        }
                        OverlayOp::UpdateSparse { patches_by_col } => {
                            for (cname, pairs) in patches_by_col {
                                let mut filtered: Vec<(u32, ScalarValue)> = Vec::new();
                                let is_target = target_names.contains(cname.as_str());
                                for (r, val) in pairs {
                                    if *r >= task.num_rows {
                                        return Err(Ldv2Error::InvalidArgument(format!(
                                            "UpdateSparse row {} >= num_rows {}",
                                            *r, task.num_rows
                                        )));
                                    }
                                    if del_bm.is_none_or(|bm| !bm.contains(*r)) {
                                        if is_target {
                                            touched_rows_union.insert(*r);
                                        }
                                        pending_patches
                                            .entry(cname.clone())
                                            .or_default()
                                            .insert(*r, val.clone());
                                        filtered.push((*r, val.clone()));
                                    }
                                }
                                if !filtered.is_empty() {
                                    if let Some(existing_col) = loaded_cols.get_mut(cname) {
                                        patch_decoded_column_sparse(existing_col, &filtered)?;
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                };

                for op in &plan.ops {
                    run_op(op)?;
                }
                for op in &task.chunk_sparse_ops {
                    run_op(op)?;
                }

                if pending_patches.is_empty() {
                    return Ok(None);
                }

                let mut col_outcomes: Vec<OverlayColOutcome> =
                    Vec::with_capacity(task.targets.len());

                for tgt in &task.targets {
                    let Some(new_map) = pending_patches.remove(&tgt.spec.name) else {
                        continue;
                    };
                    if new_map.is_empty() {
                        continue;
                    }

                    // 100%-overwrite short-circuit: skip opening old sidecar or base!
                    let mut existing_sparse_reader: Option<&ChunkReaderV2> = None;
                    let mut existing_is_dense = false;
                    if new_map.len() < n {
                        if let Some(ref ov_rel) = tgt.existing_overlay_rel {
                            if !sidecar_readers.contains_key(ov_rel) {
                                let ov_expected_id = parse_expected_identity(
                                    tgt.existing_overlay_uuid_hex.as_deref(),
                                    tgt.existing_overlay_footer_auth_hex.as_deref(),
                                )?;
                                let r = open_verified_reader(
                                    store,
                                    ov_rel,
                                    &sidecar_cache_key(ov_rel),
                                    Some(tgt.existing_overlay_chunk_bytes),
                                    key_ring,
                                    require_encryption,
                                    ov_expected_id,
                                )?;
                                sidecar_readers.insert(ov_rel.clone(), Arc::new(r));
                            }
                            let sr = sidecar_readers[ov_rel].as_ref();
                            if sr.sparse_row_map.is_some() {
                                existing_sparse_reader = Some(sr);
                            } else {
                                existing_is_dense = true;
                            }
                        }
                    }

                    // Decide sparse vs dense!
                    let mut merged_sparse: Option<(Vec<u32>, Vec<ScalarValue>)> = None;
                    if new_map.len() < n && !tgt.force_dense && !existing_is_dense {
                        if let Some(sr) = existing_sparse_reader {
                            let old_map = sr.sparse_row_map.as_ref().unwrap();
                            let combined_card = old_map.len() as usize
                                + new_map.keys().filter(|&&r| !old_map.contains(r)).count();
                            if should_use_sparse_overlay(combined_card, n, tgt.spec.logical_type_id)
                            {
                                // Merge old sparse patch rows + new patch rows WITHOUT reading base!
                                // Widen old_col to tgt.spec first so post-cast FIXED_TENSOR widths match!
                                let ov_flid = tgt
                                    .existing_overlay_flid
                                    .unwrap_or(tgt.spec.file_local_column_id);
                                let &s_idx = sr.id_to_index.get(&ov_flid).ok_or_else(|| {
                                    Ldv2Error::InvalidFormat(format!(
                                        "existing sparse overlay missing col_id {ov_flid}"
                                    ))
                                })?;
                                let old_col = widen_decoded_column(
                                    sr.read_column_by_index(s_idx)?,
                                    &tgt.spec,
                                )?;
                                let mut combined: BTreeMap<u32, ScalarValue> = BTreeMap::new();
                                for (pos, r) in old_map.iter().enumerate() {
                                    combined.insert(r, read_cell_as_scalar(&old_col, pos)?);
                                }
                                for (r, v) in &new_map {
                                    combined.insert(*r, v.clone());
                                }
                                let rows: Vec<u32> = combined.keys().copied().collect();
                                let vals: Vec<ScalarValue> = combined.into_values().collect();
                                merged_sparse = Some((rows, vals));
                            }
                        } else if should_use_sparse_overlay(
                            new_map.len(),
                            n,
                            tgt.spec.logical_type_id,
                        ) {
                            // ZERO BASE READS! Pure sparse patch from new_map!
                            let rows: Vec<u32> = new_map.keys().copied().collect();
                            let vals: Vec<ScalarValue> = new_map.values().cloned().collect();
                            merged_sparse = Some((rows, vals));
                        }
                    }

                    let sidecar_uuid = generate_uuid_v4()?;
                    let su_hex = uuid_to_hex(&sidecar_uuid);
                    let sidecar_rel = format!("sidecars/{}/{su_hex}.col.ld2", &su_hex[0..2]);

                    let (col_input, write_num_rows, sparse_rows_opt, is_sparse, patched_count) =
                        if let Some((srows, svals)) = merged_sparse {
                            let k = srows.len();
                            let dcol = build_sparse_patch_column(&tgt.spec, &svals)?;
                            let cid = tgt.spec.file_local_column_id;
                            let codec_id = tgt.spec.codec_id.unwrap_or(CODEC_NONE);
                            let codec_param = tgt.spec.codec_param.unwrap_or(0);
                            let ci = decoded_column_to_input(
                                dcol,
                                cid,
                                tgt.spec.name.clone(),
                                codec_id,
                                codec_param,
                                false,
                            )?;
                            (ci, k as u32, Some(srows), true, k)
                        } else if new_map.len() == n {
                            // 100% dense overwrite fast path: ZERO base/sidecar read needed!
                            let vals: Vec<ScalarValue> = new_map.into_values().collect();
                            let full_col = build_sparse_patch_column(&tgt.spec, &vals)?;
                            let codec_id = tgt.spec.codec_id.unwrap_or(CODEC_NONE);
                            let codec_param = tgt.spec.codec_param.unwrap_or(0);
                            let ci = decoded_column_to_input(
                                full_col,
                                tgt.spec.file_local_column_id,
                                tgt.spec.name.clone(),
                                codec_id,
                                codec_param,
                                false,
                            )?;
                            (ci, task.num_rows, None, false, n)
                        } else {
                            // Dense column overlay: if already in `loaded_cols`, all ops were
                            // already applied in-place (no redundant re-patch!).
                            let pc = new_map.len();
                            let full_col = if let Some(c) = loaded_cols.remove(&tgt.spec.name) {
                                widen_decoded_column(c, &tgt.spec)?
                            } else {
                                let src =
                                    task.col_sources.get(&tgt.spec.name).ok_or_else(|| {
                                        Ldv2Error::InvalidArgument(format!(
                                            "missing col_source for target col '{}'",
                                            tgt.spec.name
                                        ))
                                    })?;
                                let mut c = read_resolved_col(
                                    store,
                                    &mut base_reader,
                                    &base_hint,
                                    &mut sidecar_readers,
                                    src,
                                    Some(&tgt.spec),
                                    n,
                                    key_ring,
                                    require_encryption,
                                )?;
                                let pairs: Vec<(u32, ScalarValue)> = new_map.into_iter().collect();
                                patch_decoded_column_sparse(&mut c, &pairs)?;
                                c
                            };
                            let codec_id = tgt.spec.codec_id.unwrap_or(CODEC_NONE);
                            let codec_param = tgt.spec.codec_param.unwrap_or(0);
                            let ci = decoded_column_to_input(
                                full_col,
                                tgt.spec.file_local_column_id,
                                tgt.spec.name.clone(),
                                codec_id,
                                codec_param,
                                false,
                            )?;
                            (ci, task.num_rows, None, false, pc)
                        };

                    let mut opts = ChunkWriteOptions::default();
                    opts.chunk_uuid = Some(sidecar_uuid);
                    opts.file_kind = FILE_KIND_SIDECAR_CHUNK;
                    opts.encryption = enc_opt;
                    opts.sync_file = false;
                    opts.sparse_row_indices = sparse_rows_opt;
                    opts.sidecar_provenance = Some(SidecarProvenance {
                        base_chunk_uuid: base_uuid,
                        base_snapshot_hash: snap_hash16,
                        base_schema_fp: task.base_schema_fp,
                        base_num_rows: task.num_rows,
                        reserved: 0,
                    });

                    let written = write_chunk_to_vec(write_num_rows, vec![col_input], &opts)?;
                    let bytes_written = written.bytes.len() as u64;
                    let dir_entry = build_sidecar_chunk_dir_entry(&written, base_uuid)?;
                    let entry_json = CrudSidecarDirEntryJson::from_written(&dir_entry, &written);
                    store.put_nosync(&sidecar_rel, written.bytes, false)?;
                    written_rels
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(sidecar_rel);

                    col_outcomes.push(OverlayColOutcome {
                        col_name: tgt.spec.name.clone(),
                        sidecar_entry: entry_json,
                        is_sparse,
                        patched_rows: patched_count,
                        bytes_written,
                    });
                }

                if col_outcomes.is_empty() {
                    return Ok(None);
                }
                Ok(Some(OverlayChunkOutcome {
                    page_idx: task.page_idx,
                    slot_idx: task.slot_idx,
                    col_outcomes,
                    rows_updated: touched_rows_union.len() as usize,
                }))
            })
            .collect::<Ldv2Result<Vec<_>>>()
    })??;

    let rels = written_rels.into_inner().unwrap_or_else(|e| e.into_inner());
    store.sync_local_paths(&rels)?;

    let mut chunk_outcomes = Vec::new();
    let mut total_rows_updated = 0usize;
    let mut total_bytes_written = 0u64;
    for co in chunk_results.into_iter().flatten() {
        total_rows_updated += co.rows_updated;
        for c in &co.col_outcomes {
            total_bytes_written += c.bytes_written;
        }
        chunk_outcomes.push(co);
    }

    Ok(OverlayUpdateResult {
        chunk_outcomes,
        total_rows_updated,
        total_bytes_written,
    })
}

// =============================================================================
// 2. Deletion Vector (RoaringBitmap Tombstone) Delete Engine!
// =============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeleteDvChunkTask {
    pub page_idx: usize,
    pub slot_idx: usize,
    pub base_rel: String,
    pub base_uuid_hex: String,
    pub num_rows: u32,
    #[serde(default)]
    pub base_footer_auth_hex: Option<String>,
    #[serde(default)]
    pub chunk_bytes: u64,
    #[serde(default)]
    pub footer_off: u64,
    #[serde(default)]
    pub footer_len: u32,
    #[serde(default)]
    pub spans: Option<Vec<DirSpanEntry>>,
    pub col_sources: HashMap<String, ColReadSource>,
    #[serde(default)]
    pub explicit_local_rows: Vec<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeleteDvViewPageRef {
    pub view_name: String,
    pub page_idx: usize,
    pub old_view_page_rel: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeleteDvPlan {
    pub chunks: Vec<DeleteDvChunkTask>,
    #[serde(default)]
    pub pred: Option<CrudPred>,
    #[serde(default)]
    pub col_specs: HashMap<String, ColSchemaSpec>,
    /// Existing deletion pages for touched pages: `page_idx -> rel_path` (`deletions/<hash>.ldsv`).
    #[serde(default)]
    pub existing_del_pages: HashMap<usize, String>,
    /// Existing selection view pages on touched pages that must drop newly deleted rows.
    #[serde(default)]
    pub view_pages: Vec<DeleteDvViewPageRef>,
    #[serde(default)]
    pub max_workers: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeleteDvViewPageUpdate {
    pub view_name: String,
    pub page_idx: usize,
    pub new_page_hash_hex: String, // 64 '0's if empty
    pub page_selected_rows: u64,
    pub page_weight_sum: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeleteDvPageOutcome {
    pub page_idx: usize,
    pub new_del_page_hash_hex: String,
    pub page_total_deleted: u64,
    pub page_newly_deleted: u64,
    pub bytes_written: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeleteDvResult {
    pub page_outcomes: Vec<DeleteDvPageOutcome>,
    pub view_updates: Vec<DeleteDvViewPageUpdate>,
    pub total_newly_deleted: u64,
    pub total_bytes_written: u64,
}

pub fn execute_delete_dv(
    store: &Ldv2Store,
    plan: DeleteDvPlan,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<DeleteDvResult> {
    if plan.chunks.is_empty() {
        return Ok(DeleteDvResult {
            page_outcomes: Vec::new(),
            view_updates: Vec::new(),
            total_newly_deleted: 0,
            total_bytes_written: 0,
        });
    }

    // Batch-load existing deletion bitmaps for all candidate pages.
    let del_rel_set: HashSet<String> = plan.existing_del_pages.values().cloned().collect();
    let del_by_rel = load_deletion_pages_batch(store, &del_rel_set, None)?;
    let mut existing_del_by_page: HashMap<usize, HashMap<[u8; 16], RoaringBitmap>> =
        HashMap::with_capacity(plan.existing_del_pages.len());
    for (&p_idx, rel) in &plan.existing_del_pages {
        if let Some(m) = del_by_rel.get(rel) {
            existing_del_by_page.insert(p_idx, m.clone());
        }
    }

    let mut pred_cols: Vec<String> = Vec::new();
    if let Some(ref p) = plan.pred {
        p.referenced_columns(&mut pred_cols);
    }

    // Phase 1: Parallel predicate evaluation across all candidate chunks (reads ONLY predicate cols!).
    let per_chunk_new_dels: Vec<(usize, [u8; 16], RoaringBitmap)> =
        run_in_pool(plan.max_workers, || {
            plan.chunks
                .par_iter()
                .map(|task| -> Ldv2Result<(usize, [u8; 16], RoaringBitmap)> {
                    let n = task.num_rows as usize;
                    let base_uuid = hex_to_uuid(&task.base_uuid_hex)?;
                    let base_hint = BaseChunkHint {
                        rel: &task.base_rel,
                        uuid_hex: &task.base_uuid_hex,
                        footer_auth_hex: task.base_footer_auth_hex.as_deref(),
                        chunk_bytes: task.chunk_bytes,
                        footer_off: task.footer_off,
                        footer_len: task.footer_len,
                        spans: task.spans.as_deref(),
                    };
                    let existing_bm = existing_del_by_page
                        .get(&task.page_idx)
                        .and_then(|m| m.get(&base_uuid));
                    if let Some(mx) = existing_bm.and_then(|bm| bm.max()) {
                        if mx >= task.num_rows {
                            return Err(Ldv2Error::InvalidFormat(format!(
                                "LDSV deletion bitmap row {mx} >= base chunk num_rows {}",
                                task.num_rows
                            )));
                        }
                    }

                    let mut newly_del = RoaringBitmap::new();
                    for &r in &task.explicit_local_rows {
                        if r < task.num_rows && existing_bm.is_none_or(|bm| !bm.contains(r)) {
                            newly_del.insert(r);
                        }
                    }

                    if let Some(ref pred) = plan.pred {
                        let mut base_reader: Option<Arc<ChunkReaderV2>> = None;
                        let mut sidecar_readers: HashMap<String, Arc<ChunkReaderV2>> =
                            HashMap::new();
                        let mut cols: HashMap<String, DecodedColumn> =
                            HashMap::with_capacity(pred_cols.len());
                        let mut batch_reqs: Vec<(String, u32, Option<&ColSchemaSpec>)> = Vec::new();
                        for pc in &pred_cols {
                            if let Some(ColReadSource::Base {
                                file_local_column_id,
                            }) = task.col_sources.get(pc)
                            {
                                batch_reqs.push((
                                    pc.clone(),
                                    *file_local_column_id,
                                    plan.col_specs.get(pc),
                                ));
                            }
                        }
                        if batch_reqs.len() > 1 {
                            let preloaded = preload_base_cols_remote_batch(
                                store,
                                &base_reader,
                                &base_hint,
                                &batch_reqs,
                                key_ring,
                                require_encryption,
                            )?;
                            cols.extend(preloaded);
                        }
                        for pc in &pred_cols {
                            if cols.contains_key(pc) {
                                continue;
                            }
                            let src = task.col_sources.get(pc).ok_or_else(|| {
                                Ldv2Error::InvalidArgument(format!(
                                    "missing col_source for delete pred col '{pc}'"
                                ))
                            })?;
                            let col = read_resolved_col(
                                store,
                                &mut base_reader,
                                &base_hint,
                                &mut sidecar_readers,
                                src,
                                plan.col_specs.get(pc),
                                n,
                                key_ring,
                                require_encryption,
                            )?;
                            cols.insert(pc.clone(), col);
                        }
                        let mask = evaluate_pred(pred, &cols, n)?;
                        let mut del_cur = DelCursor::new(existing_bm);
                        for (i, &m) in mask.iter().enumerate() {
                            if m {
                                let r = i as u32;
                                if !del_cur.is_deleted(r) {
                                    newly_del.insert(r);
                                }
                            }
                        }
                    }
                    Ok((task.page_idx, base_uuid, newly_del))
                })
                .collect::<Ldv2Result<Vec<_>>>()
        })??;

    // Group newly deleted bitmaps by page_idx.
    let mut newly_by_page: HashMap<usize, HashMap<[u8; 16], RoaringBitmap>> = HashMap::new();
    for (p_idx, uuid, bm) in per_chunk_new_dels {
        if !bm.is_empty() {
            newly_by_page
                .entry(p_idx)
                .or_default()
                .entry(uuid)
                .and_modify(|e| *e |= &bm)
                .or_insert(bm);
        }
    }

    if newly_by_page.is_empty() {
        return Ok(DeleteDvResult {
            page_outcomes: Vec::new(),
            view_updates: Vec::new(),
            total_newly_deleted: 0,
            total_bytes_written: 0,
        });
    }

    let written_rels = Mutex::new(Vec::<String>::new());

    // Phase 2: Write updated deletion pages (parallel per touched page).
    let touched_pages: Vec<usize> = {
        let mut v: Vec<usize> = newly_by_page.keys().copied().collect();
        v.sort_unstable();
        v
    };

    let page_outcomes: Vec<DeleteDvPageOutcome> = run_in_pool(plan.max_workers, || {
        touched_pages
            .par_iter()
            .map(|&p_idx| -> Ldv2Result<DeleteDvPageOutcome> {
                let mut merged = existing_del_by_page
                    .get(&p_idx)
                    .cloned()
                    .unwrap_or_default();
                let newly_map = &newly_by_page[&p_idx];
                let mut page_newly_deleted = 0u64;
                for (uuid, new_bm) in newly_map {
                    page_newly_deleted += new_bm.len();
                    merged
                        .entry(*uuid)
                        .and_modify(|e| *e |= new_bm)
                        .or_insert_with(|| new_bm.clone());
                }
                let mut chunks_in: Vec<ChunkSelectionInput> = merged
                    .into_iter()
                    .filter(|(_, bm)| !bm.is_empty())
                    .map(|(chunk_uuid, bitmap)| ChunkSelectionInput {
                        chunk_uuid,
                        bitmap,
                        weights: None,
                    })
                    .collect();
                chunks_in.sort_by_key(|c| c.chunk_uuid);
                let page_total_deleted: u64 = chunks_in.iter().map(|c| c.bitmap.len()).sum();

                let (ldsv_bytes, hash) =
                    encode_ldsv_page_with_codec(&chunks_in, false, LDSV_WEIGHTS_F32)?;
                let hash_hex = hex_hash32(&hash);
                let rel = format!("deletions/{hash_hex}.ldsv");
                let bytes_written = ldsv_bytes.len() as u64;
                store.put_nosync(&rel, ldsv_bytes, false)?;
                written_rels
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(rel);

                Ok(DeleteDvPageOutcome {
                    page_idx: p_idx,
                    new_del_page_hash_hex: hash_hex,
                    page_total_deleted,
                    page_newly_deleted,
                    bytes_written,
                })
            })
            .collect::<Ldv2Result<Vec<_>>>()
    })??;

    // Phase 3: Subtract newly deleted rows from all affected selection view LDSV pages in parallel!
    let affected_view_pages: Vec<&DeleteDvViewPageRef> = plan
        .view_pages
        .iter()
        .filter(|vp| newly_by_page.contains_key(&vp.page_idx))
        .collect();
    let vp_raw_map: HashMap<String, bytes::Bytes> = if affected_view_pages.is_empty() {
        HashMap::new()
    } else {
        let unique_vp_rels: Vec<String> = affected_view_pages
            .iter()
            .map(|vp| vp.old_view_page_rel.clone())
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        let bufs = store.get_many(&unique_vp_rels, 32)?;
        unique_vp_rels.into_iter().zip(bufs).collect()
    };

    let view_updates: Vec<DeleteDvViewPageUpdate> = run_in_pool(plan.max_workers, || {
        affected_view_pages
            .par_iter()
            .map(|vp| -> Ldv2Result<DeleteDvViewPageUpdate> {
                let raw = vp_raw_map.get(&vp.old_view_page_rel).ok_or_else(|| {
                    Ldv2Error::NotFound(format!("missing view page {}", vp.old_view_page_rel))
                })?;
                verify_content_addressed_page(&vp.old_view_page_rel, raw)?;
                let decoded = decode_ldsv_page(raw, None)?;
                let has_weights = (decoded.header.flags & LDSV_FLAG_HAS_WEIGHTS) != 0;
                let newly_map = &newly_by_page[&vp.page_idx];

                let mut out_chunks: Vec<ChunkSelectionInput> =
                    Vec::with_capacity(decoded.chunks.len());
                let mut page_selected = 0u64;
                let mut page_weight_sum = 0.0f64;

                for ch in decoded.chunks {
                    let Some(del_bm) = newly_map.get(&ch.chunk_uuid) else {
                        page_selected += ch.bitmap.len();
                        if let Some(ref ws) = ch.weights {
                            page_weight_sum += ws.iter().map(|&w| w as f64).sum::<f64>();
                        } else {
                            page_weight_sum += ch.bitmap.len() as f64;
                        }
                        out_chunks.push(ch);
                        continue;
                    };
                    if let Some(ws) = ch.weights {
                        let mut new_bm = RoaringBitmap::new();
                        let mut new_ws = Vec::with_capacity(ws.len());
                        for (pos, r) in ch.bitmap.iter().enumerate() {
                            if !del_bm.contains(r) {
                                new_bm.insert(r);
                                new_ws.push(ws[pos]);
                                page_weight_sum += ws[pos] as f64;
                            }
                        }
                        if !new_bm.is_empty() {
                            page_selected += new_bm.len();
                            out_chunks.push(ChunkSelectionInput {
                                chunk_uuid: ch.chunk_uuid,
                                bitmap: new_bm,
                                weights: Some(new_ws),
                            });
                        }
                    } else {
                        let new_bm = &ch.bitmap - del_bm;
                        if !new_bm.is_empty() {
                            page_selected += new_bm.len();
                            page_weight_sum += new_bm.len() as f64;
                            out_chunks.push(ChunkSelectionInput {
                                chunk_uuid: ch.chunk_uuid,
                                bitmap: new_bm,
                                weights: None,
                            });
                        }
                    }
                }

                if out_chunks.is_empty() {
                    return Ok(DeleteDvViewPageUpdate {
                        view_name: vp.view_name.clone(),
                        page_idx: vp.page_idx,
                        new_page_hash_hex: "0".repeat(64),
                        page_selected_rows: 0,
                        page_weight_sum: 0.0,
                    });
                }

                let wcodec = choose_ldsv_weight_codec(&out_chunks, has_weights);
                let (vbytes, vhash) =
                    encode_ldsv_page_with_codec(&out_chunks, has_weights, wcodec)?;
                let vhash_hex = hex_hash32(&vhash);
                let vrel = format!("selections/{}/{vhash_hex}.lds", vp.view_name);
                store.put_nosync(&vrel, vbytes, false)?;
                written_rels
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(vrel);

                Ok(DeleteDvViewPageUpdate {
                    view_name: vp.view_name.clone(),
                    page_idx: vp.page_idx,
                    new_page_hash_hex: vhash_hex,
                    page_selected_rows: page_selected,
                    page_weight_sum,
                })
            })
            .collect::<Ldv2Result<Vec<_>>>()
    })??;

    let rels = written_rels.into_inner().unwrap_or_else(|e| e.into_inner());
    store.sync_local_paths(&rels)?;

    let total_newly_deleted: u64 = page_outcomes.iter().map(|p| p.page_newly_deleted).sum();
    let total_bytes_written: u64 = page_outcomes.iter().map(|p| p.bytes_written).sum();

    Ok(DeleteDvResult {
        page_outcomes,
        view_updates,
        total_newly_deleted,
        total_bytes_written,
    })
}

// =============================================================================
// 3. Parallel CoW Chunk Transform Engine (strategy="rewrite" & Fused Transactions)
// =============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
pub enum TransformOp {
    UpdateBroadcast {
        pred: CrudPred,
        patches: HashMap<String, ScalarValue>,
    },
    UpdateSparse {
        patches_by_col: HashMap<String, Vec<(u32, ScalarValue)>>,
    },
    DeletePred {
        pred: CrudPred,
    },
    DeleteRows {
        local_rows: Vec<u32>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SidecarLayerWriteSpec {
    pub layer_id: u32,
    pub cols: Vec<ColSchemaSpec>,
    /// True for per-column base overlay layers (when rewriting base chunk, values fold into base
    /// so overlay slot becomes `None` for free!).
    #[serde(default)]
    pub is_base_overlay: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransformChunkTask {
    pub page_idx: usize,
    pub slot_idx: usize,
    pub base_rel: String,
    pub base_uuid_hex: String,
    pub num_rows: u32,
    #[serde(default)]
    pub base_footer_auth_hex: Option<String>,
    #[serde(default)]
    pub chunk_bytes: u64,
    #[serde(default)]
    pub footer_off: u64,
    #[serde(default)]
    pub footer_len: u32,
    #[serde(default)]
    pub spans: Option<Vec<DirSpanEntry>>,
    #[serde(default)]
    pub del_page_rel: Option<String>,
    pub col_sources: HashMap<String, ColReadSource>,
    /// Which non-overlay sidecar layers currently have a non-None slot for this chunk.
    #[serde(default)]
    pub present_sidecar_layers: Vec<u32>,
    #[serde(default)]
    pub chunk_ops: Vec<TransformOp>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransformPlan {
    pub chunks: Vec<TransformChunkTask>,
    pub ops: Vec<TransformOp>,
    pub base_cols: Vec<ColSchemaSpec>,
    #[serde(default)]
    pub sidecar_layers: Vec<SidecarLayerWriteSpec>,
    pub base_snap_hash_hex: String,
    #[serde(default)]
    pub pytree_spec: Option<String>,
    #[serde(default)]
    pub key_id: Option<u32>,
    #[serde(default)]
    pub max_workers: Option<usize>,
    /// Existing selection view pages on candidate pages to remap directly in Rust.
    #[serde(default)]
    pub view_pages: Vec<DeleteDvViewPageRef>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransformChunkOutcome {
    pub page_idx: usize,
    pub slot_idx: usize,
    pub old_uuid_hex: String,
    pub status: String, // "unchanged" | "dropped" | "rewritten"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_base_entry: Option<CrudBaseDirEntryJson>,
    /// Map: `layer_id -> Option<CrudSidecarDirEntryJson>` (`None` clears base-overlay slot!).
    #[serde(default)]
    pub new_sidecar_entries: HashMap<u32, Option<CrudSidecarDirEntryJson>>,
    pub rows_deleted: usize,
    pub rows_updated: usize,
    pub bytes_written: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransformResult {
    pub chunk_outcomes: Vec<TransformChunkOutcome>,
    pub view_updates: Vec<DeleteDvViewPageUpdate>,
    pub total_rows_deleted: usize,
    pub total_rows_updated: usize,
    pub total_bytes_written: u64,
}

pub fn execute_transform_chunks(
    store: &Ldv2Store,
    plan: TransformPlan,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<TransformResult> {
    let enc_opt = resolve_write_encryption(plan.key_id, key_ring, require_encryption)?;
    if plan.chunks.is_empty() {
        return Ok(TransformResult {
            chunk_outcomes: Vec::new(),
            view_updates: Vec::new(),
            total_rows_deleted: 0,
            total_rows_updated: 0,
            total_bytes_written: 0,
        });
    }
    let snap_hash16 = parse_snap_hash16(&plan.base_snap_hash_hex)?;

    let mut all_specs: HashMap<String, &ColSchemaSpec> = HashMap::new();
    let mut output_col_names: HashSet<&str> = HashSet::new();
    for s in &plan.base_cols {
        if !output_col_names.insert(s.name.as_str()) {
            return Err(Ldv2Error::InvalidArgument(format!(
                "duplicate output column '{}' in TransformPlan.base_cols",
                s.name
            )));
        }
        all_specs.insert(s.name.clone(), s);
    }
    for sl in &plan.sidecar_layers {
        for s in &sl.cols {
            if !sl.is_base_overlay && !output_col_names.insert(s.name.as_str()) {
                return Err(Ldv2Error::InvalidArgument(format!(
                    "duplicate output column '{}' in TransformPlan.sidecar_layers",
                    s.name
                )));
            }
            all_specs.entry(s.name.clone()).or_insert(s);
        }
    }

    let unique_del_rels: HashSet<String> = plan
        .chunks
        .iter()
        .filter_map(|c| c.del_page_rel.clone())
        .collect();
    let del_pages_cache = load_deletion_pages_batch(store, &unique_del_rels, None)?;
    let max_input_chunk_bytes = plan
        .chunks
        .iter()
        .map(|c| c.chunk_bytes)
        .max()
        .unwrap_or(64 * 1024 * 1024);
    let effective_workers = ram_capped_workers(plan.max_workers, max_input_chunk_bytes);

    let written_rels = Mutex::new(Vec::<String>::new());

    // Returns (outcome, keep_indices_for_view_remap)
    let results: Vec<TransformChunkResult> = run_in_pool(effective_workers, || {
        plan.chunks
            .par_iter()
            .map(|task| -> Ldv2Result<TransformChunkResult> {
                let n = task.num_rows as usize;
                let old_uuid = hex_to_uuid(&task.base_uuid_hex)?;
                let base_hint = BaseChunkHint {
                    rel: &task.base_rel,
                    uuid_hex: &task.base_uuid_hex,
                    footer_auth_hex: task.base_footer_auth_hex.as_deref(),
                    chunk_bytes: task.chunk_bytes,
                    footer_off: task.footer_off,
                    footer_len: task.footer_len,
                    spans: task.spans.as_deref(),
                };
                let existing_del = task
                    .del_page_rel
                    .as_ref()
                    .and_then(|rel| del_pages_cache.get(rel))
                    .and_then(|m| m.get(&old_uuid));
                if let Some(mx) = existing_del.and_then(|bm| bm.max()) {
                    if mx >= task.num_rows {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "LDSV deletion bitmap row {mx} >= base chunk num_rows {}",
                            task.num_rows
                        )));
                    }
                }

                let mut live_mask = vec![true; n];
                let mut del_in_bounds = 0usize;
                if let Some(dbm) = existing_del {
                    for r in dbm.iter() {
                        if (r as usize) < n {
                            live_mask[r as usize] = false;
                            del_in_bounds += 1;
                        }
                    }
                }
                let initial_live_count = n - del_in_bounds;

                let mut base_reader: Option<Arc<ChunkReaderV2>> = None;
                let mut sidecar_readers: HashMap<String, Arc<ChunkReaderV2>> = HashMap::new();
                let mut loaded_cols: HashMap<String, DecodedColumn> = HashMap::new();
                let mut mutated_cols: HashSet<String> = HashSet::new();
                let mut updated_rows_bm = RoaringBitmap::new();
                let mut newly_deleted = 0usize;
                let mut base_blob_merger = BlobRefTableMerger::default();
                let mut sc_blob_mergers: HashMap<u32, BlobRefTableMerger> = HashMap::new();
                let base_col_set: HashSet<&str> =
                    plan.base_cols.iter().map(|c| c.name.as_str()).collect();
                let mut col_to_sc_layer: HashMap<&str, u32> = HashMap::new();
                for sl in &plan.sidecar_layers {
                    if !sl.is_base_overlay {
                        for c in &sl.cols {
                            col_to_sc_layer.insert(c.name.as_str(), sl.layer_id);
                        }
                    }
                }

                let load_col = |cname: &str,
                                loaded: &mut HashMap<String, DecodedColumn>,
                                br: &mut Option<Arc<ChunkReaderV2>>,
                                sr: &mut HashMap<String, Arc<ChunkReaderV2>>,
                                base_bm: &mut BlobRefTableMerger,
                                sc_bms: &mut HashMap<u32, BlobRefTableMerger>|
                 -> Ldv2Result<()> {
                    if loaded.contains_key(cname) {
                        return Ok(());
                    }
                    let src = task.col_sources.get(cname).ok_or_else(|| {
                        Ldv2Error::InvalidArgument(format!("missing col_source for '{cname}'"))
                    })?;
                    let merger: Option<&mut BlobRefTableMerger> = if base_col_set.contains(cname) {
                        Some(base_bm)
                    } else if let Some(&lid) = col_to_sc_layer.get(cname) {
                        Some(sc_bms.entry(lid).or_default())
                    } else {
                        None
                    };
                    let col = read_resolved_col_ex(
                        store,
                        br,
                        &base_hint,
                        sr,
                        src,
                        all_specs.get(cname).copied(),
                        n,
                        key_ring,
                        require_encryption,
                        merger,
                    )?;
                    loaded.insert(cname.to_string(), col);
                    Ok(())
                };

                let all_ops = plan.ops.iter().chain(task.chunk_ops.iter());
                for op in all_ops {
                    match op {
                        TransformOp::UpdateBroadcast { pred, patches } => {
                            if patches.is_empty() {
                                continue;
                            }
                            let mut pcols = Vec::new();
                            pred.referenced_columns(&mut pcols);
                            let mut batch_reqs: Vec<(String, u32, Option<&ColSchemaSpec>)> =
                                Vec::new();
                            for pc in &pcols {
                                if !loaded_cols.contains_key(pc) {
                                    if let Some(ColReadSource::Base {
                                        file_local_column_id,
                                    }) = task.col_sources.get(pc)
                                    {
                                        batch_reqs.push((
                                            pc.clone(),
                                            *file_local_column_id,
                                            all_specs.get(pc).copied(),
                                        ));
                                    }
                                }
                            }
                            if batch_reqs.len() > 1 {
                                loaded_cols.extend(preload_base_cols_remote_batch(
                                    store,
                                    &base_reader,
                                    &base_hint,
                                    &batch_reqs,
                                    key_ring,
                                    require_encryption,
                                )?);
                            }
                            for pc in &pcols {
                                load_col(
                                    pc,
                                    &mut loaded_cols,
                                    &mut base_reader,
                                    &mut sidecar_readers,
                                    &mut base_blob_merger,
                                    &mut sc_blob_mergers,
                                )?;
                            }
                            let mut mask = evaluate_pred(pred, &loaded_cols, n)?;
                            let mut matched = 0usize;
                            for i in 0..n {
                                mask[i] = mask[i] && live_mask[i];
                                if mask[i] {
                                    matched += 1;
                                    updated_rows_bm.insert(i as u32);
                                }
                            }
                            if matched == 0 {
                                continue;
                            }
                            for (cname, val) in patches {
                                load_col(
                                    cname,
                                    &mut loaded_cols,
                                    &mut base_reader,
                                    &mut sidecar_readers,
                                    &mut base_blob_merger,
                                    &mut sc_blob_mergers,
                                )?;
                                patch_decoded_column_broadcast(
                                    loaded_cols.get_mut(cname).unwrap(),
                                    &mask,
                                    val,
                                )?;
                                mutated_cols.insert(cname.clone());
                            }
                        }
                        TransformOp::UpdateSparse { patches_by_col } => {
                            for (cname, pairs) in patches_by_col {
                                for (r, _) in pairs {
                                    if *r >= task.num_rows {
                                        return Err(Ldv2Error::InvalidArgument(format!(
                                            "UpdateSparse row {} >= num_rows {}",
                                            *r, task.num_rows
                                        )));
                                    }
                                }
                                let filtered: Vec<(u32, ScalarValue)> = pairs
                                    .iter()
                                    .filter(|(r, _)| live_mask[*r as usize])
                                    .cloned()
                                    .collect();
                                if filtered.is_empty() {
                                    continue;
                                }
                                for &(r, _) in &filtered {
                                    updated_rows_bm.insert(r);
                                }
                                load_col(
                                    cname,
                                    &mut loaded_cols,
                                    &mut base_reader,
                                    &mut sidecar_readers,
                                    &mut base_blob_merger,
                                    &mut sc_blob_mergers,
                                )?;
                                patch_decoded_column_sparse(
                                    loaded_cols.get_mut(cname).unwrap(),
                                    &filtered,
                                )?;
                                mutated_cols.insert(cname.clone());
                            }
                        }
                        TransformOp::DeletePred { pred } => {
                            let mut pcols = Vec::new();
                            pred.referenced_columns(&mut pcols);
                            let mut batch_reqs: Vec<(String, u32, Option<&ColSchemaSpec>)> =
                                Vec::new();
                            for pc in &pcols {
                                if !loaded_cols.contains_key(pc) {
                                    if let Some(ColReadSource::Base {
                                        file_local_column_id,
                                    }) = task.col_sources.get(pc)
                                    {
                                        batch_reqs.push((
                                            pc.clone(),
                                            *file_local_column_id,
                                            all_specs.get(pc).copied(),
                                        ));
                                    }
                                }
                            }
                            if batch_reqs.len() > 1 {
                                loaded_cols.extend(preload_base_cols_remote_batch(
                                    store,
                                    &base_reader,
                                    &base_hint,
                                    &batch_reqs,
                                    key_ring,
                                    require_encryption,
                                )?);
                            }
                            for pc in &pcols {
                                load_col(
                                    pc,
                                    &mut loaded_cols,
                                    &mut base_reader,
                                    &mut sidecar_readers,
                                    &mut base_blob_merger,
                                    &mut sc_blob_mergers,
                                )?;
                            }
                            let mask = evaluate_pred(pred, &loaded_cols, n)?;
                            for i in 0..n {
                                if mask[i] && live_mask[i] {
                                    live_mask[i] = false;
                                    newly_deleted += 1;
                                }
                            }
                        }
                        TransformOp::DeleteRows { local_rows } => {
                            for &r in local_rows {
                                let ri = r as usize;
                                if ri < n && live_mask[ri] {
                                    live_mask[ri] = false;
                                    newly_deleted += 1;
                                }
                            }
                        }
                    }
                }

                let rows_updated = updated_rows_bm.len() as usize;
                let had_prior_dels = initial_live_count < n;
                if newly_deleted == 0 && mutated_cols.is_empty() {
                    return Ok((
                        TransformChunkOutcome {
                            page_idx: task.page_idx,
                            slot_idx: task.slot_idx,
                            old_uuid_hex: task.base_uuid_hex.clone(),
                            status: "unchanged".into(),
                            new_base_entry: None,
                            new_sidecar_entries: HashMap::new(),
                            rows_deleted: 0,
                            rows_updated: 0,
                            bytes_written: 0,
                        },
                        None,
                    ));
                }

                let keep_indices: Vec<u32> = live_mask
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &keep)| if keep { Some(i as u32) } else { None })
                    .collect();

                if keep_indices.is_empty() {
                    return Ok((
                        TransformChunkOutcome {
                            page_idx: task.page_idx,
                            slot_idx: task.slot_idx,
                            old_uuid_hex: task.base_uuid_hex.clone(),
                            status: "dropped".into(),
                            new_base_entry: None,
                            new_sidecar_entries: HashMap::new(),
                            rows_deleted: newly_deleted,
                            rows_updated,
                            bytes_written: 0,
                        },
                        Some((Vec::new(), old_uuid)),
                    ));
                }

                // Ensure verified base_reader is open so we can preserve codecs/user_metadata/blob_ref_tables.
                let _ = ensure_base_reader(
                    store,
                    &mut base_reader,
                    &base_hint,
                    key_ring,
                    require_encryption,
                )?;

                // Load remaining base columns & build ColumnInputs for new base chunk;
                // BlobRef / VideoSegment columns are already remapped per owning reader in load_col!
                let mut base_inputs: Vec<ColumnInput> = Vec::with_capacity(plan.base_cols.len());
                let mut has_base_blob_cols = false;
                for spec in &plan.base_cols {
                    load_col(
                        &spec.name,
                        &mut loaded_cols,
                        &mut base_reader,
                        &mut sidecar_readers,
                        &mut base_blob_merger,
                        &mut sc_blob_mergers,
                    )?;
                    let col = loaded_cols.remove(&spec.name).ok_or_else(|| {
                        Ldv2Error::InvalidFormat(format!(
                            "missing loaded base column '{}' during transform rewrite",
                            spec.name
                        ))
                    })?;
                    let sliced = if keep_indices.len() == n && !had_prior_dels {
                        col
                    } else {
                        slice_decoded_column(&col, &keep_indices)?
                    };
                    if matches!(
                        sliced.values,
                        DecodedValues::BlobRef(_) | DecodedValues::VideoSegment(_)
                    ) {
                        has_base_blob_cols = true;
                    }
                    let (cid, cparam, align_4k) = match (spec.codec_id, spec.codec_param) {
                        (Some(c), p) => (c, p.unwrap_or(0), false),
                        _ => base_reader
                            .as_ref()
                            .and_then(|br| {
                                br.id_to_index
                                    .get(&spec.file_local_column_id)
                                    .map(|&idx| reader_codec_for_col(br, idx))
                            })
                            .unwrap_or((CODEC_NONE, 0, false)),
                    };
                    base_inputs.push(decoded_column_to_input(
                        sliced,
                        spec.file_local_column_id,
                        spec.name.clone(),
                        cid,
                        cparam,
                        align_4k,
                    )?);
                }

                let new_base_uuid = generate_uuid_v4()?;
                let new_base_hex = uuid_to_hex(&new_base_uuid);
                let new_base_rel = format!("chunks/{}/{new_base_hex}.ld2", &new_base_hex[0..2]);

                let mut bopts = ChunkWriteOptions::default();
                bopts.chunk_uuid = Some(new_base_uuid);
                bopts.file_kind = FILE_KIND_BASE_CHUNK;
                bopts.encryption = enc_opt;
                bopts.sync_file = false;
                bopts.pytree_spec = plan
                    .pytree_spec
                    .clone()
                    .or_else(|| base_reader.as_ref().and_then(|br| br.pytree_spec.clone()));
                if let Some(ref br) = base_reader {
                    bopts.user_metadata = br.user_metadata.clone();
                }
                if has_base_blob_cols || !base_blob_merger.is_empty() {
                    bopts.blob_ref_tables = Some(std::mem::take(&mut base_blob_merger).tables);
                }

                let b_written = write_chunk_to_vec(keep_indices.len() as u32, base_inputs, &bopts)?;
                let mut bytes_written = b_written.bytes.len() as u64;
                let b_dir = build_base_chunk_dir_entry(&b_written)?;
                let b_json = CrudBaseDirEntryJson::from_written(&b_dir, &b_written);
                store.put_nosync(&new_base_rel, b_written.bytes, false)?;
                written_rels
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(new_base_rel);

                // Update sidecar layers:
                // - Base overlay layers: values were just folded into new base -> set slot to None!
                // - Empty tombstoned sidecar layers: set slot to None (never write 0-column file!).
                // - Non-overlay sidecar layers: rewrite surviving rows bound to new_base_uuid!
                let present_set: HashSet<u32> =
                    task.present_sidecar_layers.iter().copied().collect();
                let mut new_sidecars: HashMap<u32, Option<CrudSidecarDirEntryJson>> =
                    HashMap::new();
                for sl in &plan.sidecar_layers {
                    if sl.is_base_overlay || sl.cols.is_empty() {
                        new_sidecars.insert(sl.layer_id, None);
                        continue;
                    }
                    let layer_mutated = sl.cols.iter().any(|c| mutated_cols.contains(&c.name));
                    let layer_has_present_source = sl.cols.iter().any(|c| {
                        matches!(
                            task.col_sources.get(&c.name),
                            Some(ColReadSource::Sidecar { layer_id, .. })
                                if present_set.contains(layer_id)
                        )
                    });
                    if !present_set.contains(&sl.layer_id)
                        && !layer_mutated
                        && !layer_has_present_source
                    {
                        continue;
                    }
                    let mut s_inputs: Vec<ColumnInput> = Vec::with_capacity(sl.cols.len());
                    let mut has_sc_blob_cols = false;
                    for spec in &sl.cols {
                        load_col(
                            &spec.name,
                            &mut loaded_cols,
                            &mut base_reader,
                            &mut sidecar_readers,
                            &mut base_blob_merger,
                            &mut sc_blob_mergers,
                        )?;
                        let col = loaded_cols.remove(&spec.name).ok_or_else(|| {
                            Ldv2Error::InvalidFormat(format!(
                                "missing loaded sidecar column '{}' during transform rewrite",
                                spec.name
                            ))
                        })?;
                        let sliced = if keep_indices.len() == n && !had_prior_dels {
                            col
                        } else {
                            slice_decoded_column(&col, &keep_indices)?
                        };
                        if matches!(
                            sliced.values,
                            DecodedValues::BlobRef(_) | DecodedValues::VideoSegment(_)
                        ) {
                            has_sc_blob_cols = true;
                        }
                        let cid = spec.codec_id.unwrap_or(CODEC_NONE);
                        let cparam = spec.codec_param.unwrap_or(0);
                        s_inputs.push(decoded_column_to_input(
                            sliced,
                            spec.file_local_column_id,
                            spec.name.clone(),
                            cid,
                            cparam,
                            false,
                        )?);
                    }
                    let s_uuid = generate_uuid_v4()?;
                    let s_hex = uuid_to_hex(&s_uuid);
                    let s_rel = format!("sidecars/{}/{s_hex}.col.ld2", &s_hex[0..2]);
                    let mut sopts = ChunkWriteOptions::default();
                    sopts.chunk_uuid = Some(s_uuid);
                    sopts.file_kind = FILE_KIND_SIDECAR_CHUNK;
                    sopts.encryption = enc_opt;
                    sopts.sync_file = false;
                    let sc_merger = sc_blob_mergers.remove(&sl.layer_id);
                    if has_sc_blob_cols || sc_merger.as_ref().is_some_and(|m| !m.is_empty()) {
                        sopts.blob_ref_tables = Some(sc_merger.unwrap_or_default().tables);
                    }
                    sopts.sidecar_provenance = Some(SidecarProvenance {
                        base_chunk_uuid: new_base_uuid,
                        base_snapshot_hash: snap_hash16,
                        base_schema_fp: b_dir.header.schema_fingerprint,
                        base_num_rows: keep_indices.len() as u32,
                        reserved: 0,
                    });
                    let s_written =
                        write_chunk_to_vec(keep_indices.len() as u32, s_inputs, &sopts)?;
                    bytes_written += s_written.bytes.len() as u64;
                    let s_dir = build_sidecar_chunk_dir_entry(&s_written, new_base_uuid)?;
                    let s_json = CrudSidecarDirEntryJson::from_written(&s_dir, &s_written);
                    store.put_nosync(&s_rel, s_written.bytes, false)?;
                    written_rels
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(s_rel);
                    new_sidecars.insert(sl.layer_id, Some(s_json));
                }

                Ok((
                    TransformChunkOutcome {
                        page_idx: task.page_idx,
                        slot_idx: task.slot_idx,
                        old_uuid_hex: task.base_uuid_hex.clone(),
                        status: "rewritten".into(),
                        new_base_entry: Some(b_json),
                        new_sidecar_entries: new_sidecars,
                        rows_deleted: newly_deleted,
                        rows_updated,
                        bytes_written,
                    },
                    Some((keep_indices, new_base_uuid)),
                ))
            })
            .collect::<Ldv2Result<Vec<_>>>()
    })??;

    // Build per-page view remap tables: page_idx -> old_uuid -> (Option<new_uuid>, keep_indices)
    let mut remap_by_page: PageChunkRemap = HashMap::new();
    let mut chunk_outcomes = Vec::with_capacity(results.len());
    let mut total_rows_deleted = 0usize;
    let mut total_rows_updated = 0usize;
    let mut total_bytes_written = 0u64;

    for (co, remap_opt) in results {
        total_rows_deleted += co.rows_deleted;
        total_rows_updated += co.rows_updated;
        total_bytes_written += co.bytes_written;
        if let Some((keep_indices, new_uuid)) = remap_opt {
            let old_uuid = hex_to_uuid(&co.old_uuid_hex)?;
            let target = if co.status == "dropped" {
                (None, Vec::new())
            } else {
                (Some(new_uuid), keep_indices)
            };
            remap_by_page
                .entry(co.page_idx)
                .or_default()
                .insert(old_uuid, target);
        }
        chunk_outcomes.push(co);
    }

    // Remap affected LDSV selection view pages directly in Rust!
    let affected_views: Vec<&DeleteDvViewPageRef> = plan
        .view_pages
        .iter()
        .filter(|vp| remap_by_page.contains_key(&vp.page_idx))
        .collect();
    let tx_vp_raw_map: HashMap<String, bytes::Bytes> = if affected_views.is_empty() {
        HashMap::new()
    } else {
        let unique_rels: Vec<String> = affected_views
            .iter()
            .map(|vp| vp.old_view_page_rel.clone())
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        let bufs = store.get_many(&unique_rels, 32)?;
        unique_rels.into_iter().zip(bufs).collect()
    };

    let view_updates: Vec<DeleteDvViewPageUpdate> = run_in_pool(plan.max_workers, || {
        affected_views
            .par_iter()
            .map(|vp| -> Ldv2Result<DeleteDvViewPageUpdate> {
                let raw = tx_vp_raw_map.get(&vp.old_view_page_rel).ok_or_else(|| {
                    Ldv2Error::NotFound(format!("missing view page {}", vp.old_view_page_rel))
                })?;
                verify_content_addressed_page(&vp.old_view_page_rel, raw)?;
                let decoded = decode_ldsv_page(raw, None)?;
                let has_weights = (decoded.header.flags & LDSV_FLAG_HAS_WEIGHTS) != 0;
                let pmap = &remap_by_page[&vp.page_idx];

                let mut out_chunks: Vec<ChunkSelectionInput> =
                    Vec::with_capacity(decoded.chunks.len());
                let mut page_selected = 0u64;
                let mut page_weight_sum = 0.0f64;

                for ch in decoded.chunks {
                    let Some((new_uuid_opt, keep_indices)) = pmap.get(&ch.chunk_uuid) else {
                        page_selected += ch.bitmap.len();
                        if let Some(ref ws) = ch.weights {
                            page_weight_sum += ws.iter().map(|&w| w as f64).sum::<f64>();
                        } else {
                            page_weight_sum += ch.bitmap.len() as f64;
                        }
                        out_chunks.push(ch);
                        continue;
                    };
                    let Some(new_uuid) = new_uuid_opt else {
                        continue; // Chunk dropped!
                    };
                    // Identity fast-path: since `keep_indices` is strictly increasing in `0..orig_n`,
                    // `keep_indices[0] == 0 && keep_indices[len-1] == len-1` implies `keep_indices == 0..orig_n`
                    // (no rows removed), so `old_r` maps 1:1 to `old_r` without any two-pointer merge!
                    let keep_len = keep_indices.len();
                    if keep_len > 0
                        && keep_indices[0] == 0
                        && keep_indices[keep_len - 1] == (keep_len - 1) as u32
                    {
                        page_selected += ch.bitmap.len();
                        if let Some(ref ws) = ch.weights {
                            page_weight_sum += ws.iter().map(|&w| w as f64).sum::<f64>();
                        } else {
                            page_weight_sum += ch.bitmap.len() as f64;
                        }
                        out_chunks.push(ChunkSelectionInput {
                            chunk_uuid: *new_uuid,
                            bitmap: ch.bitmap,
                            weights: ch.weights,
                        });
                        continue;
                    }
                    // Allocation-free two-pointer merge over sorted `ch.bitmap` and `keep_indices`
                    // (immune to i32 overflow and multi-GiB LUT allocations on large chunks).
                    let mut new_bm = RoaringBitmap::new();
                    let mut new_ws: Option<Vec<f32>> = if has_weights {
                        Some(Vec::with_capacity(
                            (ch.bitmap.len() as usize).min(keep_len),
                        ))
                    } else {
                        None
                    };
                    let mut keep_pos = 0usize;
                    for (pos, old_r) in ch.bitmap.iter().enumerate() {
                        while keep_pos < keep_len && keep_indices[keep_pos] < old_r {
                            keep_pos += 1;
                        }
                        if keep_pos >= keep_len {
                            break;
                        }
                        if keep_indices[keep_pos] == old_r {
                            let new_r = u32::try_from(keep_pos).map_err(|_| {
                                Ldv2Error::InvalidFormat(
                                    "remapped view row index exceeds u32".into(),
                                )
                            })?;
                            new_bm.insert(new_r);
                            if let (Some(ref mut out_w), Some(ref old_w)) =
                                (&mut new_ws, &ch.weights)
                            {
                                out_w.push(old_w[pos]);
                                page_weight_sum += old_w[pos] as f64;
                            } else {
                                page_weight_sum += 1.0;
                            }
                        }
                    }
                    if !new_bm.is_empty() {
                        page_selected += new_bm.len();
                        out_chunks.push(ChunkSelectionInput {
                            chunk_uuid: *new_uuid,
                            bitmap: new_bm,
                            weights: new_ws,
                        });
                    }
                }

                if out_chunks.is_empty() {
                    return Ok(DeleteDvViewPageUpdate {
                        view_name: vp.view_name.clone(),
                        page_idx: vp.page_idx,
                        new_page_hash_hex: "0".repeat(64),
                        page_selected_rows: 0,
                        page_weight_sum: 0.0,
                    });
                }

                let wcodec = choose_ldsv_weight_codec(&out_chunks, has_weights);
                let (vbytes, vhash) =
                    encode_ldsv_page_with_codec(&out_chunks, has_weights, wcodec)?;
                let vhash_hex = hex_hash32(&vhash);
                let vrel = format!("selections/{}/{vhash_hex}.lds", vp.view_name);
                store.put_nosync(&vrel, vbytes, false)?;
                written_rels
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(vrel);

                Ok(DeleteDvViewPageUpdate {
                    view_name: vp.view_name.clone(),
                    page_idx: vp.page_idx,
                    new_page_hash_hex: vhash_hex,
                    page_selected_rows: page_selected,
                    page_weight_sum,
                })
            })
            .collect::<Ldv2Result<Vec<_>>>()
    })??;

    let rels = written_rels.into_inner().unwrap_or_else(|e| e.into_inner());
    store.sync_local_paths(&rels)?;

    Ok(TransformResult {
        chunk_outcomes,
        view_updates,
        total_rows_deleted,
        total_rows_updated,
        total_bytes_written,
    })
}

// =============================================================================
// 4. Parallel Key-Column Lookup Engine (for `upsert(..., on=...)`)
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum HashableKey {
    Int(i128),
    F64Bits(u64),
    Utf8(String),
    Binary(Vec<u8>),
}

fn canonical_float_bits(f: f64, logical_type_id: u16) -> Option<u64> {
    if f.is_nan() {
        return None;
    }
    let quantized = match logical_type_id {
        TYPE_F32 => {
            let q32 = f as f32;
            if f.is_finite() && !q32.is_finite() {
                return None;
            }
            q32 as f64
        }
        TYPE_F16 => {
            let q16 = f64_to_f16_rne(f);
            if f.is_finite() && (q16 & 0x7FFF) >= 0x7C00 {
                return None;
            }
            f16_to_f32(q16) as f64
        }
        TYPE_BF16 => {
            let qbf = f64_to_bf16_rne(f);
            if f.is_finite() && (qbf & 0x7FFF) >= 0x7F80 {
                return None;
            }
            bf16_to_f32(qbf) as f64
        }
        _ => f,
    };
    Some(if quantized == 0.0 {
        0.0f64.to_bits()
    } else {
        quantized.to_bits()
    })
}

fn canonicalize_raw_fixed_float_key(bytes: &[u8], elem_dtype_id: u16) -> Option<Vec<u8>> {
    match elem_dtype_id {
        TYPE_F64 | TYPE_COMPLEX128 => {
            if !bytes.len().is_multiple_of(8) {
                return Some(bytes.to_vec());
            }
            let mut out = Vec::with_capacity(bytes.len());
            for chunk in bytes.as_chunks::<8>().0 {
                let f = f64::from_le_bytes(*chunk);
                if f.is_nan() {
                    return None;
                }
                if f == 0.0 {
                    out.extend_from_slice(&0.0f64.to_le_bytes());
                } else {
                    out.extend_from_slice(chunk);
                }
            }
            Some(out)
        }
        TYPE_F32 | TYPE_COMPLEX64 => {
            if !bytes.len().is_multiple_of(4) {
                return Some(bytes.to_vec());
            }
            let mut out = Vec::with_capacity(bytes.len());
            for chunk in bytes.as_chunks::<4>().0 {
                let f = f32::from_le_bytes(*chunk);
                if f.is_nan() {
                    return None;
                }
                if f == 0.0 {
                    out.extend_from_slice(&0.0f32.to_le_bytes());
                } else {
                    out.extend_from_slice(chunk);
                }
            }
            Some(out)
        }
        TYPE_F16 => {
            if !bytes.len().is_multiple_of(2) {
                return Some(bytes.to_vec());
            }
            let mut out = Vec::with_capacity(bytes.len());
            for chunk in bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(*chunk);
                if (bits & 0x7FFF) > 0x7C00 {
                    return None;
                }
                if (bits & 0x7FFF) == 0 {
                    out.extend_from_slice(&0u16.to_le_bytes());
                } else {
                    out.extend_from_slice(chunk);
                }
            }
            Some(out)
        }
        TYPE_BF16 => {
            if !bytes.len().is_multiple_of(2) {
                return Some(bytes.to_vec());
            }
            let mut out = Vec::with_capacity(bytes.len());
            for chunk in bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(*chunk);
                if (bits & 0x7FFF) > 0x7F80 {
                    return None;
                }
                if (bits & 0x7FFF) == 0 {
                    out.extend_from_slice(&0u16.to_le_bytes());
                } else {
                    out.extend_from_slice(chunk);
                }
            }
            Some(out)
        }
        TYPE_FP8_E4M3FN | TYPE_FP8_E5M2 | TYPE_FP8_E4M3FNUZ | TYPE_FP8_E5M2FNUZ | TYPE_FP8_E8M0 => {
            let mut out = Vec::with_capacity(bytes.len());
            for &b in bytes {
                let f = decode_float_to_f64(elem_dtype_id, &[b]);
                if f.is_nan() {
                    return None;
                }
                if f == 0.0 {
                    out.push(0u8);
                } else {
                    out.push(b);
                }
            }
            Some(out)
        }
        _ => Some(bytes.to_vec()),
    }
}

fn scalar_to_hashable_for_type(
    v: &ScalarValue,
    logical_type_id: u16,
    elem_dtype_id: u16,
) -> Option<HashableKey> {
    let is_fp8_scalar = matches!(
        logical_type_id,
        TYPE_FP8_E4M3FN | TYPE_FP8_E5M2 | TYPE_FP8_E4M3FNUZ | TYPE_FP8_E5M2FNUZ | TYPE_FP8_E8M0
    );
    let is_float_col =
        matches!(logical_type_id, TYPE_F16 | TYPE_BF16 | TYPE_F32 | TYPE_F64) || is_fp8_scalar;
    match v {
        ScalarValue::Null => None,
        ScalarValue::Bool(b) => {
            if is_float_col {
                canonical_float_bits(if *b { 1.0 } else { 0.0 }, logical_type_id)
                    .map(HashableKey::F64Bits)
            } else {
                Some(HashableKey::Int(if *b { 1 } else { 0 }))
            }
        }
        ScalarValue::I64(x) => {
            if is_float_col {
                let qbits = canonical_float_bits(*x as f64, logical_type_id)?;
                if !cmp_i128_f64(*x as i128, f64::from_bits(qbits), CmpOp::Eq) {
                    return None;
                }
                Some(HashableKey::F64Bits(qbits))
            } else {
                Some(HashableKey::Int(*x as i128))
            }
        }
        ScalarValue::U64(x) => {
            if is_float_col {
                let qbits = canonical_float_bits(*x as f64, logical_type_id)?;
                if !cmp_i128_f64(*x as i128, f64::from_bits(qbits), CmpOp::Eq) {
                    return None;
                }
                Some(HashableKey::F64Bits(qbits))
            } else {
                Some(HashableKey::Int(*x as i128))
            }
        }
        ScalarValue::F64(f) => {
            if is_float_col {
                canonical_float_bits(*f, logical_type_id).map(HashableKey::F64Bits)
            } else if f.is_finite()
                && f.fract() == 0.0
                && *f >= (i128::MIN as f64)
                && *f < 170_141_183_460_469_231_731_687_303_715_884_105_728.0
            {
                Some(HashableKey::Int(*f as i128))
            } else {
                canonical_float_bits(*f, TYPE_F64).map(HashableKey::F64Bits)
            }
        }
        ScalarValue::Utf8(s) => Some(HashableKey::Utf8(s.clone())),
        ScalarValue::Binary(b) => Some(HashableKey::Binary(b.clone())),
        ScalarValue::RawFixed(b) => {
            if logical_type_id == TYPE_FIXED_TENSOR {
                canonicalize_raw_fixed_float_key(b, elem_dtype_id).map(HashableKey::Binary)
            } else if matches!(logical_type_id, TYPE_COMPLEX64 | TYPE_COMPLEX128) {
                canonicalize_raw_fixed_float_key(b, logical_type_id).map(HashableKey::Binary)
            } else if is_fp8_scalar && b.len() == 1 {
                canonical_float_bits(decode_float_to_f64(logical_type_id, b), TYPE_F64)
                    .map(HashableKey::F64Bits)
            } else {
                Some(HashableKey::Binary(b.clone()))
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FindKeysChunkTask {
    pub page_idx: usize,
    pub slot_idx: usize,
    pub base_rel: String,
    pub base_uuid_hex: String,
    pub num_rows: u32,
    #[serde(default)]
    pub base_footer_auth_hex: Option<String>,
    #[serde(default)]
    pub chunk_bytes: u64,
    #[serde(default)]
    pub footer_off: u64,
    #[serde(default)]
    pub footer_len: u32,
    #[serde(default)]
    pub spans: Option<Vec<DirSpanEntry>>,
    #[serde(default)]
    pub del_page_rel: Option<String>,
    pub key_source: ColReadSource,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FindKeysPlan {
    pub chunks: Vec<FindKeysChunkTask>,
    pub key_spec: ColSchemaSpec,
    /// Ordered target keys; matched result returns the index `target_idx` in this vector.
    pub target_keys: Vec<ScalarValue>,
    #[serde(default)]
    pub max_workers: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KeyMatch {
    pub page_idx: usize,
    pub slot_idx: usize,
    pub local_row: u32,
    pub target_idx: usize,
}

pub fn execute_find_keys(
    store: &Ldv2Store,
    plan: FindKeysPlan,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<Vec<KeyMatch>> {
    if plan.chunks.is_empty() || plan.target_keys.is_empty() {
        return Ok(Vec::new());
    }

    let key_tid = plan.key_spec.logical_type_id;
    let key_elem_tid = plan.key_spec.elem_dtype_id;
    // Store all colliding target indices per canonical key so narrow-float quantization
    // collisions (e.g. two Python floats mapping to the same float32) report every target_idx
    // and the caller does not treat shadowed indices as unmatched inserts!
    let mut target_map: HashMap<HashableKey, Vec<usize>> =
        HashMap::with_capacity(plan.target_keys.len());
    let mut int_targets: HashMap<i128, Vec<usize>> = HashMap::new();
    let mut bytes_targets: HashMap<&[u8], Vec<usize>> = HashMap::new();
    let mut f32_targets: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut f64_targets: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut bool_targets: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    for (idx, k) in plan.target_keys.iter().enumerate() {
        if let Some(hk) = scalar_to_hashable_for_type(k, key_tid, key_elem_tid) {
            match &hk {
                HashableKey::Int(iv) => {
                    int_targets.entry(*iv).or_default().push(idx);
                }
                HashableKey::F64Bits(bits) => {
                    f64_targets.entry(*bits).or_default().push(idx);
                    if key_tid == TYPE_F32 {
                        f32_targets
                            .entry((f64::from_bits(*bits) as f32).to_bits())
                            .or_default()
                            .push(idx);
                    }
                }
                _ => {}
            }
            if key_tid == TYPE_BOOL {
                if let HashableKey::Int(iv) = hk {
                    if iv == 0 {
                        bool_targets[0].push(idx);
                    } else if iv == 1 {
                        bool_targets[1].push(idx);
                    }
                }
            }
            target_map.entry(hk).or_default().push(idx);
        }
        match k {
            ScalarValue::Utf8(s) if key_tid == TYPE_UTF8 => {
                bytes_targets.entry(s.as_bytes()).or_default().push(idx);
            }
            ScalarValue::Binary(b) if key_tid == TYPE_BINARY => {
                bytes_targets.entry(b.as_slice()).or_default().push(idx);
            }
            _ => {}
        }
    }
    if target_map.is_empty() {
        return Ok(Vec::new());
    }

    // Precompute bounds and single-key fast-path sentinels to skip hashing on 99.9% of rows.
    let single_int = if int_targets.len() == 1 {
        int_targets.iter().next().map(|(&k, v)| (k, v.as_slice()))
    } else {
        None
    };
    let int_bounds = if !int_targets.is_empty() {
        let mut mn = i128::MAX;
        let mut mx = i128::MIN;
        for &k in int_targets.keys() {
            if k < mn {
                mn = k;
            }
            if k > mx {
                mx = k;
            }
        }
        Some((mn, mx))
    } else {
        None
    };

    let single_bytes = if bytes_targets.len() == 1 {
        bytes_targets.iter().next().map(|(&k, v)| (k, v.as_slice()))
    } else {
        None
    };
    let bytes_len_bounds = if !bytes_targets.is_empty() {
        let mut mn = usize::MAX;
        let mut mx = 0usize;
        for &k in bytes_targets.keys() {
            let l = k.len();
            if l < mn {
                mn = l;
            }
            if l > mx {
                mx = l;
            }
        }
        Some((mn, mx))
    } else {
        None
    };

    let single_f32 = if f32_targets.len() == 1 {
        f32_targets.iter().next().map(|(&k, v)| (k, v.as_slice()))
    } else {
        None
    };
    let single_f64 = if f64_targets.len() == 1 {
        f64_targets.iter().next().map(|(&k, v)| (k, v.as_slice()))
    } else {
        None
    };

    let unique_del_rels: HashSet<String> = plan
        .chunks
        .iter()
        .filter_map(|c| c.del_page_rel.clone())
        .collect();
    let del_pages_cache = load_deletion_pages_batch(store, &unique_del_rels, None)?;

    let nested: Vec<Vec<KeyMatch>> = run_in_pool(plan.max_workers, || {
        plan.chunks
            .par_iter()
            .map(|task| -> Ldv2Result<Vec<KeyMatch>> {
                let n = task.num_rows as usize;
                let base_uuid = hex_to_uuid(&task.base_uuid_hex)?;
                let base_hint = BaseChunkHint {
                    rel: &task.base_rel,
                    uuid_hex: &task.base_uuid_hex,
                    footer_auth_hex: task.base_footer_auth_hex.as_deref(),
                    chunk_bytes: task.chunk_bytes,
                    footer_off: task.footer_off,
                    footer_len: task.footer_len,
                    spans: task.spans.as_deref(),
                };
                let del_bm = task
                    .del_page_rel
                    .as_ref()
                    .and_then(|rel| del_pages_cache.get(rel))
                    .and_then(|m| m.get(&base_uuid));
                if let Some(mx) = del_bm.and_then(|bm| bm.max()) {
                    if mx >= task.num_rows {
                        return Err(Ldv2Error::InvalidFormat(format!(
                            "LDSV deletion bitmap row {mx} >= base chunk num_rows {}",
                            task.num_rows
                        )));
                    }
                }

                let mut base_reader: Option<Arc<ChunkReaderV2>> = None;
                let mut sidecar_readers: HashMap<String, Arc<ChunkReaderV2>> = HashMap::new();
                let col = read_resolved_col(
                    store,
                    &mut base_reader,
                    &base_hint,
                    &mut sidecar_readers,
                    &task.key_source,
                    Some(&plan.key_spec),
                    n,
                    key_ring,
                    require_encryption,
                )?;

                let mut hits = Vec::new();
                let validity = col.validity.as_deref();
                let mut del_cur = DelCursor::new(del_bm);

                // Zero-allocation direct byte fast paths for UTF8/Binary, Bool, Int, and Float keys!
                match &col.values {
                    DecodedValues::VarLen {
                        is_utf8,
                        offsets,
                        data,
                    } if (*is_utf8 && key_tid == TYPE_UTF8)
                        || (!*is_utf8 && key_tid == TYPE_BINARY) =>
                    {
                        if let Some((target_slice, t_idxs)) = single_bytes {
                            for i in 0..n {
                                let r = i as u32;
                                if validity.is_some_and(|v| v[i] == 0)
                                    || del_cur.is_deleted(r)
                                {
                                    continue;
                                }
                                let lo = offsets[i] as usize;
                                let hi = offsets[i + 1] as usize;
                                if &data[lo..hi] == target_slice {
                                    for &t_idx in t_idxs {
                                        hits.push(KeyMatch {
                                            page_idx: task.page_idx,
                                            slot_idx: task.slot_idx,
                                            local_row: r,
                                            target_idx: t_idx,
                                        });
                                    }
                                }
                            }
                        } else if let Some((min_l, max_l)) = bytes_len_bounds {
                            for i in 0..n {
                                let r = i as u32;
                                if validity.is_some_and(|v| v[i] == 0)
                                    || del_cur.is_deleted(r)
                                {
                                    continue;
                                }
                                let lo = offsets[i] as usize;
                                let hi = offsets[i + 1] as usize;
                                let slen = hi - lo;
                                if slen < min_l || slen > max_l {
                                    continue;
                                }
                                if let Some(t_idxs) = bytes_targets.get(&data[lo..hi]) {
                                    for &t_idx in t_idxs {
                                        hits.push(KeyMatch {
                                            page_idx: task.page_idx,
                                            slot_idx: task.slot_idx,
                                            local_row: r,
                                            target_idx: t_idx,
                                        });
                                    }
                                }
                            }
                        }
                        return Ok(hits);
                    }
                    DecodedValues::Fixed { data, .. } if col.logical_type_id == TYPE_BOOL && key_tid == TYPE_BOOL => {
                        let has0 = !bool_targets[0].is_empty();
                        let has1 = !bool_targets[1].is_empty();
                        if has0 || has1 {
                            for i in 0..n {
                                let r = i as u32;
                                if validity.is_some_and(|v| v[i] == 0)
                                    || del_cur.is_deleted(r)
                                {
                                    continue;
                                }
                                let b_idx = usize::from(data[i] != 0);
                                for &t_idx in &bool_targets[b_idx] {
                                    hits.push(KeyMatch {
                                        page_idx: task.page_idx,
                                        slot_idx: task.slot_idx,
                                        local_row: r,
                                        target_idx: t_idx,
                                    });
                                }
                            }
                        }
                        return Ok(hits);
                    }
                    DecodedValues::Fixed { data, .. }
                        if matches!(
                            col.logical_type_id,
                            TYPE_I8
                                | TYPE_I16
                                | TYPE_I32
                                | TYPE_I64
                                | TYPE_TIMESTAMP_US
                                | TYPE_TIMESTAMP_NS
                                | TYPE_U8
                                | TYPE_U16
                                | TYPE_U32
                                | TYPE_U64
                        ) && !matches!(key_tid, TYPE_F16 | TYPE_BF16 | TYPE_F32 | TYPE_F64) =>
                    {
                        let Some((min_i, max_i)) = int_bounds else {
                            return Ok(hits);
                        };
                        macro_rules! scan_int_keys {
                            ($ty:ty, $w:expr) => {{
                                if let Some((target_iv, t_idxs)) = single_int {
                                    for i in 0..n {
                                        let r = i as u32;
                                        if validity.is_some_and(|v| v[i] == 0)
                                            || del_cur.is_deleted(r)
                                        {
                                            continue;
                                        }
                                        let iv = <$ty>::from_le_bytes(
                                            data[i * $w..(i + 1) * $w].try_into().unwrap(),
                                        ) as i128;
                                        if iv == target_iv {
                                            for &t_idx in t_idxs {
                                                hits.push(KeyMatch {
                                                    page_idx: task.page_idx,
                                                    slot_idx: task.slot_idx,
                                                    local_row: r,
                                                    target_idx: t_idx,
                                                });
                                            }
                                        }
                                    }
                                } else {
                                    for i in 0..n {
                                        let r = i as u32;
                                        if validity.is_some_and(|v| v[i] == 0)
                                            || del_cur.is_deleted(r)
                                        {
                                            continue;
                                        }
                                        let iv = <$ty>::from_le_bytes(
                                            data[i * $w..(i + 1) * $w].try_into().unwrap(),
                                        ) as i128;
                                        if iv < min_i || iv > max_i {
                                            continue;
                                        }
                                        if let Some(t_idxs) = int_targets.get(&iv) {
                                            for &t_idx in t_idxs {
                                                hits.push(KeyMatch {
                                                    page_idx: task.page_idx,
                                                    slot_idx: task.slot_idx,
                                                    local_row: r,
                                                    target_idx: t_idx,
                                                });
                                            }
                                        }
                                    }
                                }
                            }};
                        }
                        match col.logical_type_id {
                            TYPE_I8 => scan_int_keys!(i8, 1),
                            TYPE_I16 => scan_int_keys!(i16, 2),
                            TYPE_I32 => scan_int_keys!(i32, 4),
                            TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
                                scan_int_keys!(i64, 8)
                            }
                            TYPE_U8 => scan_int_keys!(u8, 1),
                            TYPE_U16 => scan_int_keys!(u16, 2),
                            TYPE_U32 => scan_int_keys!(u32, 4),
                            TYPE_U64 => scan_int_keys!(u64, 8),
                            _ => unreachable!(),
                        }
                        return Ok(hits);
                    }
                    DecodedValues::Fixed { data, .. }
                        if col.logical_type_id == TYPE_F32 && key_tid == TYPE_F32 =>
                    {
                        if let Some((target_bits, t_idxs)) = single_f32 {
                            for i in 0..n {
                                let r = i as u32;
                                if validity.is_some_and(|v| v[i] == 0)
                                    || del_cur.is_deleted(r)
                                {
                                    continue;
                                }
                                let raw = u32::from_le_bytes(
                                    data[i * 4..(i + 1) * 4].try_into().unwrap(),
                                );
                                if (raw & 0x7FFF_FFFF) > 0x7F80_0000 {
                                    continue;
                                }
                                let bits = if raw == 0x8000_0000 { 0 } else { raw };
                                if bits == target_bits {
                                    for &t_idx in t_idxs {
                                        hits.push(KeyMatch {
                                            page_idx: task.page_idx,
                                            slot_idx: task.slot_idx,
                                            local_row: r,
                                            target_idx: t_idx,
                                        });
                                    }
                                }
                            }
                        } else if !f32_targets.is_empty() {
                            for i in 0..n {
                                let r = i as u32;
                                if validity.is_some_and(|v| v[i] == 0)
                                    || del_cur.is_deleted(r)
                                {
                                    continue;
                                }
                                let raw = u32::from_le_bytes(
                                    data[i * 4..(i + 1) * 4].try_into().unwrap(),
                                );
                                if (raw & 0x7FFF_FFFF) > 0x7F80_0000 {
                                    continue;
                                }
                                let bits = if raw == 0x8000_0000 { 0 } else { raw };
                                if let Some(t_idxs) = f32_targets.get(&bits) {
                                    for &t_idx in t_idxs {
                                        hits.push(KeyMatch {
                                            page_idx: task.page_idx,
                                            slot_idx: task.slot_idx,
                                            local_row: r,
                                            target_idx: t_idx,
                                        });
                                    }
                                }
                            }
                        }
                        return Ok(hits);
                    }
                    DecodedValues::Fixed { data, .. }
                        if col.logical_type_id == TYPE_F64 && key_tid == TYPE_F64 =>
                    {
                        if let Some((target_bits, t_idxs)) = single_f64 {
                            for i in 0..n {
                                let r = i as u32;
                                if validity.is_some_and(|v| v[i] == 0)
                                    || del_cur.is_deleted(r)
                                {
                                    continue;
                                }
                                let raw = u64::from_le_bytes(
                                    data[i * 8..(i + 1) * 8].try_into().unwrap(),
                                );
                                if (raw & 0x7FFF_FFFF_FFFF_FFFF) > 0x7FF0_0000_0000_0000 {
                                    continue;
                                }
                                let bits = if raw == 0x8000_0000_0000_0000 {
                                    0
                                } else {
                                    raw
                                };
                                if bits == target_bits {
                                    for &t_idx in t_idxs {
                                        hits.push(KeyMatch {
                                            page_idx: task.page_idx,
                                            slot_idx: task.slot_idx,
                                            local_row: r,
                                            target_idx: t_idx,
                                        });
                                    }
                                }
                            }
                        } else if !f64_targets.is_empty() {
                            for i in 0..n {
                                let r = i as u32;
                                if validity.is_some_and(|v| v[i] == 0)
                                    || del_cur.is_deleted(r)
                                {
                                    continue;
                                }
                                let raw = u64::from_le_bytes(
                                    data[i * 8..(i + 1) * 8].try_into().unwrap(),
                                );
                                if (raw & 0x7FFF_FFFF_FFFF_FFFF) > 0x7FF0_0000_0000_0000 {
                                    continue;
                                }
                                let bits = if raw == 0x8000_0000_0000_0000 {
                                    0
                                } else {
                                    raw
                                };
                                if let Some(t_idxs) = f64_targets.get(&bits) {
                                    for &t_idx in t_idxs {
                                        hits.push(KeyMatch {
                                            page_idx: task.page_idx,
                                            slot_idx: task.slot_idx,
                                            local_row: r,
                                            target_idx: t_idx,
                                        });
                                    }
                                }
                            }
                        }
                        return Ok(hits);
                    }
                    DecodedValues::Fixed { data, .. }
                        if matches!(col.logical_type_id, TYPE_F16 | TYPE_BF16)
                            && col.logical_type_id == key_tid
                            && !f64_targets.is_empty() =>
                    {
                        let is_f16 = key_tid == TYPE_F16;
                        for i in 0..n {
                            let r = i as u32;
                            if validity.is_some_and(|v| v[i] == 0)
                                || del_cur.is_deleted(r)
                            {
                                continue;
                            }
                            let raw = u16::from_le_bytes(
                                data[i * 2..(i + 1) * 2].try_into().unwrap(),
                            );
                            let f = if is_f16 {
                                f16_to_f32(raw) as f64
                            } else {
                                bf16_to_f32(raw) as f64
                            };
                            if f.is_nan() {
                                continue;
                            }
                            let bits = if f == 0.0 { 0u64 } else { f.to_bits() };
                            if let Some(t_idxs) = f64_targets.get(&bits) {
                                for &t_idx in t_idxs {
                                    hits.push(KeyMatch {
                                        page_idx: task.page_idx,
                                        slot_idx: task.slot_idx,
                                        local_row: r,
                                        target_idx: t_idx,
                                    });
                                }
                            }
                        }
                        return Ok(hits);
                    }
                    _ => {}
                }

                for i in 0..n {
                    let r = i as u32;
                    if del_cur.is_deleted(r) {
                        continue;
                    }
                    let sv = read_cell_as_scalar(&col, i)?;
                    if let Some(hk) = scalar_to_hashable_for_type(&sv, key_tid, key_elem_tid) {
                        if let Some(t_idxs) = target_map.get(&hk) {
                            for &t_idx in t_idxs {
                                hits.push(KeyMatch {
                                    page_idx: task.page_idx,
                                    slot_idx: task.slot_idx,
                                    local_row: r,
                                    target_idx: t_idx,
                                });
                            }
                        }
                    }
                }
                Ok(hits)
            })
            .collect::<Ldv2Result<Vec<_>>>()
    })??;

    Ok(nested.into_iter().flatten().collect())
}

// =============================================================================
// 5. Parallel Zero-Copy Compaction Engine (`compact()`)
// =============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompactInputChunk {
    pub page_idx: usize,
    pub base_rel: String,
    pub base_uuid_hex: String,
    pub num_rows: u32,
    pub chunk_bytes: u64,
    #[serde(default)]
    pub base_footer_auth_hex: Option<String>,
    #[serde(default)]
    pub footer_off: u64,
    #[serde(default)]
    pub footer_len: u32,
    #[serde(default)]
    pub spans: Option<Vec<DirSpanEntry>>,
    #[serde(default)]
    pub del_page_rel: Option<String>,
    pub col_sources: HashMap<String, ColReadSource>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompactViewSpec {
    pub view_name: String,
    pub has_weights: bool,
    /// Per base page index: optional `views/<view>/<hash>.ldsv` rel path.
    pub page_rels: Vec<Option<String>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompactPlan {
    pub input_chunks: Vec<CompactInputChunk>,
    pub base_cols: Vec<ColSchemaSpec>,
    /// Non-folded sidecar layers to preserve (empty when `fold_sidecars=True`).
    #[serde(default)]
    pub sidecar_layers: Vec<SidecarLayerWriteSpec>,
    pub fold_sidecars: bool,
    #[serde(default)]
    pub target_chunk_size: Option<usize>,
    pub target_chunk_bytes: u64,
    /// Optional filter view: only rows surviving this view are written.
    #[serde(default)]
    pub filter_view: Option<CompactViewSpec>,
    /// Preserved selection views (when `filter_view` is None) remapped onto output chunks!
    #[serde(default)]
    pub preserved_views: Vec<CompactViewSpec>,
    /// When > 0, encode preserved views directly into `.lds` pages in Rust (avoiding massive
    /// JSON round-trips of millions of row IDs through Python).
    #[serde(default)]
    pub chunks_per_page: usize,
    pub base_snap_hash_hex: String,
    #[serde(default)]
    pub pytree_spec: Option<String>,
    #[serde(default)]
    pub key_id: Option<u32>,
    #[serde(default)]
    pub max_workers: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompactViewChunkOut {
    pub chunk_uuid_hex: String,
    pub rows: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<Vec<f32>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompactViewPageOut {
    pub page_idx: usize,
    pub page_hash_hex: String,
    pub page_selected_rows: u64,
    pub page_weight_sum: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompactResult {
    pub base_entries: Vec<CrudBaseDirEntryJson>,
    pub sidecar_entries_by_layer: HashMap<u32, Vec<Option<CrudSidecarDirEntryJson>>>,
    /// Per preserved view -> list of chunk selections (aligned 1:1 with `base_entries`),
    /// populated when `chunks_per_page == 0`.
    pub preserved_view_chunks: HashMap<String, Vec<Option<CompactViewChunkOut>>>,
    /// Per preserved view -> encoded `.lds` page summaries, populated when `chunks_per_page > 0`.
    #[serde(default)]
    pub preserved_view_pages: HashMap<String, Vec<CompactViewPageOut>>,
    /// Column names where at least one compacted output chunk contained null values.
    #[serde(default)]
    pub nullable_col_names: Vec<String>,
    pub total_rows: u64,
    pub total_bytes_written: u64,
}

struct InputChunkSlice {
    in_idx: usize,
    /// Indices into the input chunk's `live_rows` vector (`[start..end)`).
    live_start: usize,
    live_end: usize,
}

pub fn execute_compact(
    store: &Ldv2Store,
    plan: CompactPlan,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<CompactResult> {
    if plan.target_chunk_size == Some(0) {
        return Err(Ldv2Error::InvalidArgument(
            "compact target_chunk_size must be >= 1".into(),
        ));
    }
    if plan.target_chunk_bytes == 0 {
        return Err(Ldv2Error::InvalidArgument(
            "compact target_chunk_bytes must be >= 1".into(),
        ));
    }
    let enc_opt = resolve_write_encryption(plan.key_id, key_ring, require_encryption)?;
    if plan.input_chunks.is_empty() {
        return Ok(CompactResult {
            base_entries: Vec::new(),
            sidecar_entries_by_layer: HashMap::new(),
            preserved_view_chunks: HashMap::new(),
            preserved_view_pages: HashMap::new(),
            nullable_col_names: Vec::new(),
            total_rows: 0,
            total_bytes_written: 0,
        });
    }
    let snap_hash16 = parse_snap_hash16(&plan.base_snap_hash_hex)?;

    // Build chunk_uuid -> num_rows map to bound every LDSV page against OOB row IDs.
    let mut all_base_chunk_rows: HashMap<[u8; 16], u32> =
        HashMap::with_capacity(plan.input_chunks.len());
    for ic in &plan.input_chunks {
        all_base_chunk_rows.insert(hex_to_uuid(&ic.base_uuid_hex)?, ic.num_rows);
    }

    // Batch-load all unique deletion pages & filter/preserved view pages up front.
    let unique_del_rels: HashSet<String> = plan
        .input_chunks
        .iter()
        .filter_map(|c| c.del_page_rel.clone())
        .collect();
    let del_cache = load_deletion_pages_batch(store, &unique_del_rels, Some(&all_base_chunk_rows))?;

    let load_view_pages =
        |vspec: &CompactViewSpec| -> Ldv2Result<(ViewChunkSelectionMap, bool, bool)> {
            let rels: Vec<String> = vspec.page_rels.iter().flatten().cloned().collect();
            if rels.is_empty() {
                return Ok((HashMap::new(), false, false));
            }
            let bufs = store.get_many(&rels, 32)?;
            let mut out = HashMap::new();
            let mut any_weights = false;
            if rels.len() >= 4 {
                let pages: Vec<(bool, Vec<crate::ldv2::manifest::ChunkSelectionInput>)> =
                    ldv2_rayon_pool().install(|| {
                        rels.par_iter()
                            .zip(bufs.par_iter())
                            .map(|(rel, raw)| -> Ldv2Result<_> {
                                verify_content_addressed_page(rel, raw)?;
                                let dec = decode_ldsv_page(raw, Some(&all_base_chunk_rows))?;
                                let hw = (dec.header.flags & LDSV_FLAG_HAS_WEIGHTS) != 0;
                                Ok((hw, dec.chunks))
                            })
                            .collect::<Ldv2Result<Vec<_>>>()
                    })?;
                for (hw, chunks) in pages {
                    if hw {
                        any_weights = true;
                    }
                    for ch in chunks {
                        out.insert(ch.chunk_uuid, (ch.bitmap, ch.weights));
                    }
                }
            } else {
                for (rel, raw) in rels.iter().zip(bufs) {
                    verify_content_addressed_page(rel, &raw)?;
                    let dec = decode_ldsv_page(&raw, Some(&all_base_chunk_rows))?;
                    if (dec.header.flags & LDSV_FLAG_HAS_WEIGHTS) != 0 {
                        any_weights = true;
                    }
                    for ch in dec.chunks {
                        out.insert(ch.chunk_uuid, (ch.bitmap, ch.weights));
                    }
                }
            }
            Ok((out, any_weights, true))
        };

    let filter_view_map = match &plan.filter_view {
        Some(fv) => Some(load_view_pages(fv)?.0),
        None => None,
    };
    let mut preserved_view_maps: HashMap<String, ViewChunkSelectionMap> = HashMap::new();
    let mut preserved_view_has_weights: HashMap<String, bool> = HashMap::new();
    for pv in &plan.preserved_views {
        let (vmap, any_w, saw_page) = load_view_pages(pv)?;
        preserved_view_maps.insert(pv.view_name.clone(), vmap);
        preserved_view_has_weights.insert(
            pv.view_name.clone(),
            if saw_page { any_w } else { pv.has_weights },
        );
    }

    // Phase 1: Compute exact surviving physical row lists & plan output bins deterministically.
    struct LiveInputInfo {
        /// None means ALL rows `0..num_rows` survive (fast zero-slice path!).
        live_rows: Option<Vec<u32>>,
        live_count: usize,
        est_bytes_per_row: f64,
    }

    let mut live_infos: Vec<LiveInputInfo> = Vec::with_capacity(plan.input_chunks.len());
    for ic in &plan.input_chunks {
        let n = ic.num_rows as usize;
        let uuid = hex_to_uuid(&ic.base_uuid_hex)?;
        let del_bm = ic
            .del_page_rel
            .as_ref()
            .and_then(|rel| del_cache.get(rel))
            .and_then(|m| m.get(&uuid));
        let filt_bm = filter_view_map
            .as_ref()
            .and_then(|m| m.get(&uuid))
            .map(|(bm, _)| bm);

        let est_bpr = if n > 0 {
            (ic.chunk_bytes as f64) / (n as f64)
        } else {
            0.0
        };

        if filter_view_map.is_some() {
            let Some(fbm) = filt_bm else {
                live_infos.push(LiveInputInfo {
                    live_rows: Some(Vec::new()),
                    live_count: 0,
                    est_bytes_per_row: est_bpr,
                });
                continue;
            };
            let rows: Vec<u32> = match del_bm {
                Some(dbm) if !dbm.is_empty() => {
                    let mut out = Vec::with_capacity(fbm.len() as usize);
                    let mut d_iter = dbm.iter();
                    let mut next_d = d_iter.next().unwrap_or(u32::MAX);
                    for r in fbm.iter() {
                        while next_d < r {
                            next_d = d_iter.next().unwrap_or(u32::MAX);
                        }
                        if next_d != r {
                            out.push(r);
                        } else {
                            next_d = d_iter.next().unwrap_or(u32::MAX);
                        }
                    }
                    out
                }
                _ => fbm.iter().collect(),
            };
            let lc = rows.len();
            live_infos.push(LiveInputInfo {
                live_rows: if lc == n { None } else { Some(rows) },
                live_count: lc,
                est_bytes_per_row: est_bpr,
            });
        } else if let Some(dbm) = del_bm {
            if dbm.is_empty() {
                live_infos.push(LiveInputInfo {
                    live_rows: None,
                    live_count: n,
                    est_bytes_per_row: est_bpr,
                });
            } else {
                let rows = surviving_rows_excluding(ic.num_rows, dbm);
                let lc = rows.len();
                live_infos.push(LiveInputInfo {
                    live_rows: Some(rows),
                    live_count: lc,
                    est_bytes_per_row: est_bpr,
                });
            }
        } else {
            live_infos.push(LiveInputInfo {
                live_rows: None,
                live_count: n,
                est_bytes_per_row: est_bpr,
            });
        }
    }

    // Partition live rows into independent output chunk bins!
    if plan.target_chunk_size == Some(0) {
        return Err(Ldv2Error::InvalidArgument(
            "target_chunk_size must be >= 1 when specified".into(),
        ));
    }
    let mut bins: Vec<Vec<InputChunkSlice>> = Vec::new();
    let mut cur_bin: Vec<InputChunkSlice> = Vec::new();
    let mut cur_rows = 0usize;
    let mut cur_bytes = 0.0f64;

    const MAX_CHUNK_ROWS: usize = (u32::MAX as usize) - 1;
    let max_rows = plan
        .target_chunk_size
        .unwrap_or(MAX_CHUNK_ROWS)
        .min(MAX_CHUNK_ROWS);
    let max_bytes = plan.target_chunk_bytes.max(1) as f64;

    for (in_idx, info) in live_infos.iter().enumerate() {
        let mut offset = 0usize;
        while offset < info.live_count {
            let rem = info.live_count - offset;
            let room_rows = max_rows.saturating_sub(cur_rows);
            let room_bytes_rows = if info.est_bytes_per_row > 0.0 {
                let rb = ((max_bytes - cur_bytes) / info.est_bytes_per_row).floor() as usize;
                if rb == 0 && cur_rows == 0 {
                    1
                } else {
                    rb
                }
            } else {
                usize::MAX
            };
            let take = rem.min(room_rows).min(room_bytes_rows);
            if take == 0 {
                if !cur_bin.is_empty() {
                    bins.push(std::mem::take(&mut cur_bin));
                    cur_rows = 0;
                    cur_bytes = 0.0;
                }
                continue;
            }
            cur_bin.push(InputChunkSlice {
                in_idx,
                live_start: offset,
                live_end: offset + take,
            });
            cur_rows += take;
            cur_bytes += (take as f64) * info.est_bytes_per_row;
            offset += take;

            if cur_rows >= max_rows || cur_bytes >= max_bytes {
                bins.push(std::mem::take(&mut cur_bin));
                cur_rows = 0;
                cur_bytes = 0.0;
            }
        }
    }
    if !cur_bin.is_empty() {
        bins.push(cur_bin);
    }

    if bins.is_empty() {
        return Ok(CompactResult {
            base_entries: Vec::new(),
            sidecar_entries_by_layer: HashMap::new(),
            preserved_view_chunks: HashMap::new(),
            preserved_view_pages: HashMap::new(),
            nullable_col_names: Vec::new(),
            total_rows: 0,
            total_bytes_written: 0,
        });
    }

    // Phase 2: Materialize, concatenate & write every output chunk IN PARALLEL on Rayon!
    let max_input_chunk_bytes = plan
        .input_chunks
        .iter()
        .map(|ic| ic.chunk_bytes)
        .max()
        .unwrap_or(0);
    let effective_workers = ram_capped_workers(
        plan.max_workers,
        plan.target_chunk_bytes.max(max_input_chunk_bytes),
    );
    let written_rels = Mutex::new(Vec::<String>::new());

    // Share opened Arc<ChunkReaderV2> across bins ONLY for input chunks split across >1 bin
    // so splitting a large chunk into K bins downloads & parses it once instead of K times,
    // releasing the cached Arc as soon as the final bin referencing that chunk has taken it.
    let mut in_idx_use_count = vec![0usize; plan.input_chunks.len()];
    for b in &bins {
        for s in b {
            in_idx_use_count[s.in_idx] += 1;
        }
    }
    type SharedBaseReaderSlot = Mutex<(Option<Arc<ChunkReaderV2>>, usize)>;
    let shared_base_readers: Vec<Option<SharedBaseReaderSlot>> = in_idx_use_count
        .iter()
        .map(|&cnt| {
            if cnt > 1 {
                Some(Mutex::new((None, cnt)))
            } else {
                None
            }
        })
        .collect();

    struct BinOutput {
        base_entry: CrudBaseDirEntryJson,
        sidecars: HashMap<u32, Option<CrudSidecarDirEntryJson>>,
        view_outs: HashMap<String, Option<CompactViewChunkOut>>,
        nullable_cols: HashSet<String>,
        num_rows: u64,
        bytes_written: u64,
    }

    let base_col_set: HashSet<&str> = plan.base_cols.iter().map(|c| c.name.as_str()).collect();
    let has_base_blob_cols = plan
        .base_cols
        .iter()
        .any(|c| matches!(c.logical_type_id, TYPE_BLOB_REF | TYPE_VIDEO_SEGMENT));
    let mut col_to_sc_layer: HashMap<&str, u32> = HashMap::new();
    if !plan.fold_sidecars {
        for sl in &plan.sidecar_layers {
            if sl.is_base_overlay {
                continue;
            }
            for c in &sl.cols {
                col_to_sc_layer.insert(c.name.as_str(), sl.layer_id);
            }
        }
    }

    let bin_outputs: Vec<BinOutput> = run_in_pool(effective_workers, || {
        bins.par_iter()
            .map(|slices| -> Ldv2Result<BinOutput> {
                let mut per_col_parts: HashMap<String, Vec<DecodedColumn>> = HashMap::new();
                let mut out_view_rows: HashMap<String, Vec<u32>> = HashMap::new();
                let mut out_view_weights: HashMap<String, Vec<f32>> = HashMap::new();
                let mut base_blob_merger = BlobRefTableMerger::default();
                let mut sc_blob_mergers: HashMap<u32, BlobRefTableMerger> = HashMap::new();
                let mut out_row_offset = 0u32;

                // Collect all specs needed for this output chunk.
                let mut all_write_specs: Vec<&ColSchemaSpec> = plan.base_cols.iter().collect();
                if !plan.fold_sidecars {
                    for sl in &plan.sidecar_layers {
                        if sl.is_base_overlay {
                            continue;
                        }
                        for c in &sl.cols {
                            all_write_specs.push(c);
                        }
                    }
                }

                for sl in slices {
                    let ic = &plan.input_chunks[sl.in_idx];
                    let info = &live_infos[sl.in_idx];
                    let n_in = ic.num_rows as usize;
                    let slice_len = sl.live_end - sl.live_start;
                    let full_chunk_unfiltered =
                        info.live_rows.is_none() && sl.live_start == 0 && sl.live_end == n_in;

                    let phys_indices: Option<Vec<u32>> = if full_chunk_unfiltered {
                        None
                    } else if let Some(ref lr) = info.live_rows {
                        Some(lr[sl.live_start..sl.live_end].to_vec())
                    } else {
                        Some((sl.live_start as u32..sl.live_end as u32).collect())
                    };

                    let base_hint = BaseChunkHint {
                        rel: &ic.base_rel,
                        uuid_hex: &ic.base_uuid_hex,
                        footer_auth_hex: ic.base_footer_auth_hex.as_deref(),
                        chunk_bytes: ic.chunk_bytes,
                        footer_off: ic.footer_off,
                        footer_len: ic.footer_len,
                        spans: ic.spans.as_deref(),
                    };

                    // Pre-open verified base reader once per input slice (shared across bins when split!).
                    let mut base_reader: Option<Arc<ChunkReaderV2>> = None;
                    if !plan.base_cols.is_empty() {
                        if let Some(ref cell) = shared_base_readers[sl.in_idx] {
                            let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
                            if guard.0.is_none() {
                                let expected_id = parse_expected_identity(
                                    Some(base_hint.uuid_hex),
                                    base_hint.footer_auth_hex,
                                )?;
                                let r = open_verified_reader(
                                    store,
                                    base_hint.rel,
                                    &format!("chunk:{}", base_hint.uuid_hex),
                                    Some(base_hint.chunk_bytes),
                                    key_ring,
                                    require_encryption,
                                    expected_id,
                                )?;
                                guard.0 = Some(Arc::new(r));
                            }
                            guard.1 = guard.1.saturating_sub(1);
                            base_reader = if guard.1 == 0 {
                                guard.0.take()
                            } else {
                                guard.0.as_ref().map(Arc::clone)
                            };
                        } else {
                            let _ = ensure_base_reader(
                                store,
                                &mut base_reader,
                                &base_hint,
                                key_ring,
                                require_encryption,
                            )?;
                        }
                    }
                    let mut sidecar_readers: HashMap<String, Arc<ChunkReaderV2>> = HashMap::new();

                    for spec in &all_write_specs {
                        let src = ic
                            .col_sources
                            .get(&spec.name)
                            .unwrap_or(&ColReadSource::Default);
                        let merger: Option<&mut BlobRefTableMerger> =
                            if base_col_set.contains(spec.name.as_str()) {
                                Some(&mut base_blob_merger)
                            } else if let Some(&lid) = col_to_sc_layer.get(spec.name.as_str()) {
                                Some(sc_blob_mergers.entry(lid).or_default())
                            } else {
                                None
                            };
                        // Fast selective take path: when reading <25% of rows directly
                        // from an open base chunk, take only those rows instead of decoding all rows.
                        let part = if let (
                            Some(idxs),
                            ColReadSource::Base {
                                file_local_column_id,
                            },
                            Some(br),
                        ) = (&phys_indices, src, base_reader.as_deref())
                        {
                            if idxs.len() * 4 < n_in {
                                if let Some(&c_idx) = br.id_to_index.get(file_local_column_id) {
                                    let cname = br.column_names[c_idx].clone();
                                    let sub = br.take_column_rows(&cname, idxs)?;
                                    let mut widened = widen_decoded_column(sub, spec)?;
                                    if let Some(m) = merger {
                                        if matches!(
                                            widened.values,
                                            DecodedValues::BlobRef(_)
                                                | DecodedValues::VideoSegment(_)
                                        ) {
                                            m.remap_column(
                                                &mut widened,
                                                br.blob_ref_tables.as_ref(),
                                            )?;
                                        }
                                    }
                                    widened
                                } else {
                                    synthesize_default_column(spec, idxs.len())?
                                }
                            } else {
                                let col = read_resolved_col_ex(
                                    store,
                                    &mut base_reader,
                                    &base_hint,
                                    &mut sidecar_readers,
                                    src,
                                    Some(spec),
                                    n_in,
                                    key_ring,
                                    require_encryption,
                                    merger,
                                )?;
                                slice_decoded_column(&col, idxs)?
                            }
                        } else {
                            let col = read_resolved_col_ex(
                                store,
                                &mut base_reader,
                                &base_hint,
                                &mut sidecar_readers,
                                src,
                                Some(spec),
                                n_in,
                                key_ring,
                                require_encryption,
                                merger,
                            )?;
                            match &phys_indices {
                                None => col,
                                Some(idxs) => slice_decoded_column(&col, idxs)?,
                            }
                        };
                        per_col_parts
                            .entry(spec.name.clone())
                            .or_default()
                            .push(part);
                    }

                    // Merge preserved views for this slice!
                    // Whenever `view_has_w` is true, always populate `out_view_weights` (defaulting
                    // missing weights to 1.0) so mixed weighted/unweighted view pages never drop weights
                    // on a bin and crash `encode_ldsv_page`.
                    if !plan.preserved_views.is_empty() {
                        let in_uuid = hex_to_uuid(&ic.base_uuid_hex)?;
                        for pv in &plan.preserved_views {
                            let view_has_w = preserved_view_has_weights
                                .get(&pv.view_name)
                                .copied()
                                .unwrap_or(pv.has_weights);
                            let Some((vbm, vweights)) = preserved_view_maps
                                .get(&pv.view_name)
                                .and_then(|m| m.get(&in_uuid))
                            else {
                                continue;
                            };
                            let out_r = out_view_rows.entry(pv.view_name.clone()).or_default();
                            let prev_len = out_r.len();
                            if full_chunk_unfiltered {
                                for r in vbm.iter() {
                                    out_r.push(out_row_offset + r);
                                }
                                let added = out_r.len() - prev_len;
                                if view_has_w && added > 0 {
                                    let ow =
                                        out_view_weights.entry(pv.view_name.clone()).or_default();
                                    if ow.len() < prev_len {
                                        ow.resize(prev_len, 1.0f32);
                                    }
                                    if let Some(vw) = vweights {
                                        ow.extend_from_slice(vw);
                                    } else {
                                        ow.resize(prev_len + added, 1.0f32);
                                    }
                                }
                            } else if info.live_rows.is_none() {
                                // Contiguous physical range `live_start..live_end`: scan ONLY the
                                // view rows inside that range directly (zero `contains()` / `rank()`!).
                                let lo = sl.live_start as u32;
                                let hi = sl.live_end as u32;
                                let start_rank = vbm.range(0..lo).count();
                                let mut rank = start_rank;
                                if let Some(ref vw) = vweights {
                                    if view_has_w {
                                        let ow = out_view_weights
                                            .entry(pv.view_name.clone())
                                            .or_default();
                                        if ow.len() < prev_len {
                                            ow.resize(prev_len, 1.0f32);
                                        }
                                        for phys_r in vbm.range(lo..hi) {
                                            out_r.push(out_row_offset + (phys_r - lo));
                                            ow.push(vw[rank]);
                                            rank += 1;
                                        }
                                    } else {
                                        for phys_r in vbm.range(lo..hi) {
                                            out_r.push(out_row_offset + (phys_r - lo));
                                        }
                                    }
                                } else {
                                    for phys_r in vbm.range(lo..hi) {
                                        out_r.push(out_row_offset + (phys_r - lo));
                                    }
                                    let added = out_r.len() - prev_len;
                                    if view_has_w && added > 0 {
                                        out_view_weights
                                            .entry(pv.view_name.clone())
                                            .or_default()
                                            .resize(prev_len + added, 1.0f32);
                                    }
                                }
                            } else if let Some(ref idxs) = phys_indices {
                                // Both `idxs` and `vbm` are strictly ascending: use linear two-pointer
                                // scan when view cardinality is within 8x of slice size (eliminates
                                // O(log V) `contains` + `rank` binary searches per row!).
                                let use_two_pointer =
                                    (vbm.len() as usize) <= idxs.len().saturating_mul(8).max(64);
                                if use_two_pointer {
                                    let mut v_iter = vbm.iter();
                                    let mut cur_v = v_iter.next();
                                    let mut rank = 0usize;
                                    if let Some(ref vw) = vweights {
                                        if view_has_w {
                                            let ow = out_view_weights
                                                .entry(pv.view_name.clone())
                                                .or_default();
                                            if ow.len() < prev_len {
                                                ow.resize(prev_len, 1.0f32);
                                            }
                                            for (local_out, &phys_r) in idxs.iter().enumerate() {
                                                while let Some(vr) = cur_v {
                                                    if vr < phys_r {
                                                        rank += 1;
                                                        cur_v = v_iter.next();
                                                    } else {
                                                        break;
                                                    }
                                                }
                                                if cur_v == Some(phys_r) {
                                                    out_r.push(out_row_offset + local_out as u32);
                                                    ow.push(vw[rank]);
                                                    rank += 1;
                                                    cur_v = v_iter.next();
                                                }
                                            }
                                        } else {
                                            for (local_out, &phys_r) in idxs.iter().enumerate() {
                                                while let Some(vr) = cur_v {
                                                    if vr < phys_r {
                                                        cur_v = v_iter.next();
                                                    } else {
                                                        break;
                                                    }
                                                }
                                                if cur_v == Some(phys_r) {
                                                    out_r.push(out_row_offset + local_out as u32);
                                                    cur_v = v_iter.next();
                                                }
                                            }
                                        }
                                    } else {
                                        for (local_out, &phys_r) in idxs.iter().enumerate() {
                                            while let Some(vr) = cur_v {
                                                if vr < phys_r {
                                                    cur_v = v_iter.next();
                                                } else {
                                                    break;
                                                }
                                            }
                                            if cur_v == Some(phys_r) {
                                                out_r.push(out_row_offset + local_out as u32);
                                                cur_v = v_iter.next();
                                            }
                                        }
                                        let added = out_r.len() - prev_len;
                                        if view_has_w && added > 0 {
                                            out_view_weights
                                                .entry(pv.view_name.clone())
                                                .or_default()
                                                .resize(prev_len + added, 1.0f32);
                                        }
                                    }
                                } else if let Some(ref vw) = vweights {
                                    if view_has_w {
                                        let ow = out_view_weights
                                            .entry(pv.view_name.clone())
                                            .or_default();
                                        if ow.len() < prev_len {
                                            ow.resize(prev_len, 1.0f32);
                                        }
                                        for (local_out, &phys_r) in idxs.iter().enumerate() {
                                            if vbm.contains(phys_r) {
                                                let rank = (vbm.rank(phys_r) - 1) as usize;
                                                out_r.push(out_row_offset + local_out as u32);
                                                ow.push(vw[rank]);
                                            }
                                        }
                                    } else {
                                        for (local_out, &phys_r) in idxs.iter().enumerate() {
                                            if vbm.contains(phys_r) {
                                                out_r.push(out_row_offset + local_out as u32);
                                            }
                                        }
                                    }
                                } else {
                                    for (local_out, &phys_r) in idxs.iter().enumerate() {
                                        if vbm.contains(phys_r) {
                                            out_r.push(out_row_offset + local_out as u32);
                                        }
                                    }
                                    let added = out_r.len() - prev_len;
                                    if view_has_w && added > 0 {
                                        out_view_weights
                                            .entry(pv.view_name.clone())
                                            .or_default()
                                            .resize(prev_len + added, 1.0f32);
                                    }
                                }
                            }
                        }
                    }

                    let slice_u32 = u32::try_from(slice_len).map_err(|_| {
                        Ldv2Error::InvalidArgument("compacted slice exceeds u32::MAX rows".into())
                    })?;
                    out_row_offset = out_row_offset
                        .checked_add(slice_u32)
                        .filter(|&n| n < u32::MAX)
                        .ok_or_else(|| {
                            Ldv2Error::InvalidArgument(
                                "compacted output chunk exceeds u32::MAX - 1 rows".into(),
                            )
                        })?;
                }

                let out_n = out_row_offset;
                let mut nullable_cols: HashSet<String> = HashSet::new();

                // Build base ColumnInputs
                let mut base_inputs: Vec<ColumnInput> = Vec::with_capacity(plan.base_cols.len());
                for spec in &plan.base_cols {
                    let parts = per_col_parts.remove(&spec.name).ok_or_else(|| {
                        Ldv2Error::InvalidFormat(format!("missing parts for '{}'", spec.name))
                    })?;
                    let merged = concat_decoded_columns(parts)?;
                    if merged.validity.as_ref().is_some_and(|v| v.contains(&0)) {
                        nullable_cols.insert(spec.name.clone());
                    }
                    base_inputs.push(decoded_column_to_input(
                        merged,
                        spec.file_local_column_id,
                        spec.name.clone(),
                        spec.codec_id.unwrap_or(CODEC_NONE),
                        spec.codec_param.unwrap_or(0),
                        false,
                    )?);
                }

                let new_base_uuid = generate_uuid_v4()?;
                let new_base_hex = uuid_to_hex(&new_base_uuid);
                let new_base_rel = format!("chunks/{}/{new_base_hex}.ld2", &new_base_hex[0..2]);
                let mut bopts = ChunkWriteOptions::default();
                bopts.chunk_uuid = Some(new_base_uuid);
                bopts.file_kind = FILE_KIND_BASE_CHUNK;
                bopts.encryption = enc_opt;
                bopts.sync_file = false;
                bopts.pytree_spec = plan.pytree_spec.clone();
                if has_base_blob_cols || !base_blob_merger.is_empty() {
                    bopts.blob_ref_tables = Some(std::mem::take(&mut base_blob_merger).tables);
                }

                let b_written = write_chunk_to_vec(out_n, base_inputs, &bopts)?;
                let mut bytes_written = b_written.bytes.len() as u64;
                let b_dir = build_base_chunk_dir_entry(&b_written)?;
                let b_json = CrudBaseDirEntryJson::from_written(&b_dir, &b_written);
                store.put_nosync(&new_base_rel, b_written.bytes, false)?;
                written_rels
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(new_base_rel);

                // Write non-folded sidecar layers if requested
                let mut sidecars: HashMap<u32, Option<CrudSidecarDirEntryJson>> = HashMap::new();
                if !plan.fold_sidecars {
                    for sl in &plan.sidecar_layers {
                        if sl.is_base_overlay || sl.cols.is_empty() {
                            sidecars.insert(sl.layer_id, None);
                            continue;
                        }
                        let has_sc_blob_cols = sl.cols.iter().any(|c| {
                            matches!(c.logical_type_id, TYPE_BLOB_REF | TYPE_VIDEO_SEGMENT)
                        });
                        let mut s_inputs: Vec<ColumnInput> = Vec::with_capacity(sl.cols.len());
                        for spec in &sl.cols {
                            let parts = per_col_parts.remove(&spec.name).ok_or_else(|| {
                                Ldv2Error::InvalidFormat(format!(
                                    "missing sidecar parts for '{}'",
                                    spec.name
                                ))
                            })?;
                            let merged = concat_decoded_columns(parts)?;
                            if merged.validity.as_ref().is_some_and(|v| v.contains(&0)) {
                                nullable_cols.insert(spec.name.clone());
                            }
                            s_inputs.push(decoded_column_to_input(
                                merged,
                                spec.file_local_column_id,
                                spec.name.clone(),
                                spec.codec_id.unwrap_or(CODEC_NONE),
                                spec.codec_param.unwrap_or(0),
                                false,
                            )?);
                        }
                        let s_uuid = generate_uuid_v4()?;
                        let s_hex = uuid_to_hex(&s_uuid);
                        let s_rel = format!("sidecars/{}/{s_hex}.col.ld2", &s_hex[0..2]);
                        let mut sopts = ChunkWriteOptions::default();
                        sopts.chunk_uuid = Some(s_uuid);
                        sopts.file_kind = FILE_KIND_SIDECAR_CHUNK;
                        sopts.encryption = enc_opt;
                        sopts.sync_file = false;
                        let sc_merger = sc_blob_mergers.remove(&sl.layer_id);
                        if has_sc_blob_cols || sc_merger.as_ref().is_some_and(|m| !m.is_empty()) {
                            sopts.blob_ref_tables = Some(sc_merger.unwrap_or_default().tables);
                        }
                        sopts.sidecar_provenance = Some(SidecarProvenance {
                            base_chunk_uuid: new_base_uuid,
                            base_snapshot_hash: snap_hash16,
                            base_schema_fp: b_dir.header.schema_fingerprint,
                            base_num_rows: out_n,
                            reserved: 0,
                        });
                        let s_written = write_chunk_to_vec(out_n, s_inputs, &sopts)?;
                        bytes_written += s_written.bytes.len() as u64;
                        let s_dir = build_sidecar_chunk_dir_entry(&s_written, new_base_uuid)?;
                        let s_json = CrudSidecarDirEntryJson::from_written(&s_dir, &s_written);
                        store.put_nosync(&s_rel, s_written.bytes, false)?;
                        written_rels
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(s_rel);
                        sidecars.insert(sl.layer_id, Some(s_json));
                    }
                }

                let mut view_outs: HashMap<String, Option<CompactViewChunkOut>> = HashMap::new();
                for pv in &plan.preserved_views {
                    let view_has_w = preserved_view_has_weights
                        .get(&pv.view_name)
                        .copied()
                        .unwrap_or(pv.has_weights);
                    let rows = out_view_rows.remove(&pv.view_name).unwrap_or_default();
                    if rows.is_empty() {
                        view_outs.insert(pv.view_name.clone(), None);
                    } else {
                        let weights = if view_has_w {
                            let mut wv = out_view_weights.remove(&pv.view_name).unwrap_or_default();
                            if wv.len() < rows.len() {
                                wv.resize(rows.len(), 1.0f32);
                            }
                            Some(wv)
                        } else {
                            None
                        };
                        view_outs.insert(
                            pv.view_name.clone(),
                            Some(CompactViewChunkOut {
                                chunk_uuid_hex: new_base_hex.clone(),
                                rows,
                                weights,
                            }),
                        );
                    }
                }

                Ok(BinOutput {
                    base_entry: b_json,
                    sidecars,
                    view_outs,
                    nullable_cols,
                    num_rows: out_n as u64,
                    bytes_written,
                })
            })
            .collect::<Ldv2Result<Vec<_>>>()
    })??;

    let mut base_entries = Vec::with_capacity(bin_outputs.len());
    let mut sidecar_entries_by_layer: HashMap<u32, Vec<Option<CrudSidecarDirEntryJson>>> =
        HashMap::new();
    for sl in &plan.sidecar_layers {
        sidecar_entries_by_layer.insert(sl.layer_id, Vec::with_capacity(bin_outputs.len()));
    }
    let mut raw_view_chunks: HashMap<String, Vec<Option<CompactViewChunkOut>>> = HashMap::new();
    for pv in &plan.preserved_views {
        raw_view_chunks.insert(pv.view_name.clone(), Vec::with_capacity(bin_outputs.len()));
    }

    let mut total_rows = 0u64;
    let mut total_bytes_written = 0u64;
    let mut all_nullable_cols: HashSet<String> = HashSet::new();
    for mut bo in bin_outputs {
        total_rows += bo.num_rows;
        total_bytes_written += bo.bytes_written;
        all_nullable_cols.extend(bo.nullable_cols);
        base_entries.push(bo.base_entry);
        for sl in &plan.sidecar_layers {
            sidecar_entries_by_layer
                .get_mut(&sl.layer_id)
                .unwrap()
                .push(bo.sidecars.remove(&sl.layer_id).unwrap_or(None));
        }
        for pv in &plan.preserved_views {
            raw_view_chunks
                .get_mut(&pv.view_name)
                .unwrap()
                .push(bo.view_outs.remove(&pv.view_name).unwrap_or(None));
        }
    }

    // Optional native `.lds` page encoding in Rust: avoids serializing millions
    // of preserved-view row IDs & weights to JSON across the PyO3 boundary!
    let mut preserved_view_pages: HashMap<String, Vec<CompactViewPageOut>> = HashMap::new();
    let preserved_view_chunks = if plan.chunks_per_page > 0 && !plan.preserved_views.is_empty() {
        let cpp = plan.chunks_per_page;
        let num_pages = base_entries.len().div_ceil(cpp);
        for pv in &plan.preserved_views {
            let view_has_w = preserved_view_has_weights
                .get(&pv.view_name)
                .copied()
                .unwrap_or(pv.has_weights);
            let chunk_list = raw_view_chunks.remove(&pv.view_name).unwrap_or_default();
            let mut page_outs: Vec<CompactViewPageOut> = Vec::with_capacity(num_pages);
            for p_idx in 0..num_pages {
                let start = p_idx * cpp;
                let end = (start + cpp).min(chunk_list.len());
                let mut page_inputs: Vec<ChunkSelectionInput> = Vec::new();
                let mut page_sel = 0u64;
                let mut page_wsum = 0.0f64;
                for vc_opt in &chunk_list[start..end] {
                    let Some(vc) = vc_opt else { continue };
                    if vc.rows.is_empty() {
                        continue;
                    }
                    let cuuid = hex_to_uuid(&vc.chunk_uuid_hex)?;
                    let bm: RoaringBitmap = vc.rows.iter().copied().collect();
                    page_sel += bm.len();
                    let w_opt = if view_has_w {
                        let wv = vc
                            .weights
                            .clone()
                            .unwrap_or_else(|| vec![1.0f32; vc.rows.len()]);
                        page_wsum += wv.iter().map(|&w| w as f64).sum::<f64>();
                        Some(wv)
                    } else {
                        page_wsum += bm.len() as f64;
                        None
                    };
                    page_inputs.push(ChunkSelectionInput {
                        chunk_uuid: cuuid,
                        bitmap: bm,
                        weights: w_opt,
                    });
                }
                if page_inputs.is_empty() {
                    page_outs.push(CompactViewPageOut {
                        page_idx: p_idx,
                        page_hash_hex: "0".repeat(64),
                        page_selected_rows: 0,
                        page_weight_sum: 0.0,
                    });
                } else {
                    let wcodec = choose_ldsv_weight_codec(&page_inputs, view_has_w);
                    let (vbytes, vhash) =
                        encode_ldsv_page_with_codec(&page_inputs, view_has_w, wcodec)?;
                    let vhash_hex = hex_hash32(&vhash);
                    let vrel = format!("selections/{}/{vhash_hex}.lds", pv.view_name);
                    total_bytes_written += vbytes.len() as u64;
                    store.put_nosync(&vrel, vbytes, false)?;
                    written_rels
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(vrel);
                    page_outs.push(CompactViewPageOut {
                        page_idx: p_idx,
                        page_hash_hex: vhash_hex,
                        page_selected_rows: page_sel,
                        page_weight_sum: page_wsum,
                    });
                }
            }
            preserved_view_pages.insert(pv.view_name.clone(), page_outs);
        }
        HashMap::new()
    } else {
        raw_view_chunks
    };

    // Phase 3: Single batched durability barrier!
    let rels = written_rels.into_inner().unwrap_or_else(|e| e.into_inner());
    store.sync_local_paths(&rels)?;

    let mut nullable_col_names: Vec<String> = all_nullable_cols.into_iter().collect();
    nullable_col_names.sort();

    Ok(CompactResult {
        base_entries,
        sidecar_entries_by_layer,
        preserved_view_chunks,
        preserved_view_pages,
        nullable_col_names,
        total_rows,
        total_bytes_written,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ldv2::crud::CmpOp;
    use crate::ldv2::format::{FLAG_SPARSE_PATCH, TYPE_I64};
    use crate::ldv2::writer::ColumnPayload;

    #[test]
    fn test_sparse_overlay_roundtrip_and_dv_delete_and_compact() {
        let tmp = tempfile::tempdir().unwrap();
        let store =
            Ldv2Store::open(tmp.path().to_str().unwrap(), &HashMap::new(), true, None).unwrap();

        // Write a 100-row chunk with id (i64), label (i64), and blob (1 KiB each = 100 KiB).
        let n = 100u32;
        let mut ids = Vec::with_capacity(n as usize * 8);
        let mut labels = Vec::with_capacity(n as usize * 8);
        let mut blob_offs = vec![0u64];
        let mut blob_data = Vec::new();
        for i in 0..n as i64 {
            ids.extend_from_slice(&i.to_le_bytes());
            labels.extend_from_slice(&(i % 5).to_le_bytes());
            blob_data.extend_from_slice(&vec![(i & 0xFF) as u8; 1024]);
            blob_offs.push(blob_data.len() as u64);
        }
        let base_uuid = generate_uuid_v4().unwrap();
        let base_hex = uuid_to_hex(&base_uuid);
        let base_rel = format!("chunks/{}/{base_hex}.ld2", &base_hex[0..2]);
        let mut bopts = ChunkWriteOptions::default();
        bopts.chunk_uuid = Some(base_uuid);
        bopts.sync_file = false;
        let written = write_chunk_to_vec(
            n,
            vec![
                ColumnInput::scalar(0, "id", TYPE_I64, ids),
                ColumnInput::scalar(1, "label", TYPE_I64, labels),
                ColumnInput {
                    column_id: 2,
                    name: "blob".into(),
                    payload: ColumnPayload::VarLen {
                        is_utf8: false,
                        offsets: blob_offs,
                        data: blob_data,
                    },
                    validity: None,
                    codec_id: CODEC_NONE,
                    codec_param: 0,
                    force_standalone: false,
                    explicit_group_id: None,
                    align_4k: false,
                },
            ],
            &bopts,
        )
        .unwrap();
        let base_bytes = written.bytes.len() as u64;
        let base_fp = written.schema_fingerprint;
        store.put_nosync(&base_rel, written.bytes, false).unwrap();

        // 1. Sparse point update on row 42 -> must emit FLAG_SPARSE_PATCH & write < 2 KiB (vs 104 KiB base!)
        let mut col_sources = HashMap::new();
        col_sources.insert(
            "id".into(),
            ColReadSource::Base {
                file_local_column_id: 0,
            },
        );
        col_sources.insert(
            "label".into(),
            ColReadSource::Base {
                file_local_column_id: 1,
            },
        );
        col_sources.insert(
            "blob".into(),
            ColReadSource::Base {
                file_local_column_id: 2,
            },
        );

        let label_spec = ColSchemaSpec {
            name: "label".into(),
            file_local_column_id: 0,
            logical_type_id: TYPE_I64,
            elem_dtype_id: 0,
            list_depth: 0,
            shape: vec![],
            nullable: false,
            default_val: None,
            codec_id: None,
            codec_param: None,
        };
        let mut sparse_patches = HashMap::new();
        sparse_patches.insert("label".into(), vec![(42u32, ScalarValue::I64(999))]);

        let ov_res = execute_overlay_update(
            &store,
            OverlayUpdatePlan {
                chunks: vec![OverlayChunkTask {
                    page_idx: 0,
                    slot_idx: 0,
                    base_rel: base_rel.clone(),
                    base_uuid_hex: base_hex.clone(),
                    base_schema_fp: base_fp,
                    num_rows: n,
                    base_footer_auth_hex: None,
                    chunk_bytes: base_bytes,
                    footer_off: 0,
                    footer_len: 0,
                    spans: None,
                    del_page_rel: None,
                    col_sources: col_sources.clone(),
                    targets: vec![OverlayTargetCol {
                        spec: label_spec.clone(),
                        existing_overlay_rel: None,
                        existing_overlay_flid: None,
                        existing_overlay_uuid_hex: None,
                        existing_overlay_footer_auth_hex: None,
                        existing_overlay_chunk_bytes: 0,
                        fallback_base_flid: Some(1),
                        force_dense: false,
                    }],
                    chunk_sparse_ops: vec![OverlayOp::UpdateSparse {
                        patches_by_col: sparse_patches,
                    }],
                }],
                ops: vec![],
                col_specs: HashMap::new(),
                base_snap_hash_hex: "0".repeat(32),
                key_id: None,
                max_workers: Some(2),
            },
            None,
            false,
        )
        .unwrap();

        assert_eq!(ov_res.total_rows_updated, 1);
        let co = &ov_res.chunk_outcomes[0].col_outcomes[0];
        assert!(co.is_sparse);
        assert_ne!(co.sidecar_entry.file_flags & FLAG_SPARSE_PATCH, 0);
        assert_eq!(co.sidecar_entry.num_rows, n);
        assert!(
            co.bytes_written < 2048,
            "expected tiny sparse patch, got {}",
            co.bytes_written
        );

        // Verify sparse read + merge!
        let ov_hex = &co.sidecar_entry.sidecar_uuid_hex;
        let ov_rel = format!("sidecars/{}/{ov_hex}.col.ld2", &ov_hex[0..2]);
        let br = store
            .open_chunk_reader(&base_rel, "b", None, false)
            .unwrap();
        let sr = store.open_chunk_reader(&ov_rel, "s", None, false).unwrap();
        let taken =
            crate::ldv2::crud::ops::take_merged_sparse_overlay(&br, 1, &sr, 0, Some(&[41, 42, 43]))
                .unwrap();
        assert_eq!(read_cell_as_scalar(&taken, 0).unwrap(), ScalarValue::I64(1));
        assert_eq!(
            read_cell_as_scalar(&taken, 1).unwrap(),
            ScalarValue::I64(999)
        );
        assert_eq!(read_cell_as_scalar(&taken, 2).unwrap(), ScalarValue::I64(3));

        // 2. Deletion Vector delete where id < 10 -> tiny LDSV tombstone file!
        col_sources.insert(
            "label".into(),
            ColReadSource::Sidecar {
                layer_id: 1,
                rel_path: ov_rel.clone(),
                file_local_column_id: 0,
                fallback_base_flid: Some(1),
                expected_uuid_hex: None,
                expected_footer_auth_hex: None,
                chunk_bytes: 0,
            },
        );
        let dv_res = execute_delete_dv(
            &store,
            DeleteDvPlan {
                chunks: vec![DeleteDvChunkTask {
                    page_idx: 0,
                    slot_idx: 0,
                    base_rel: base_rel.clone(),
                    base_uuid_hex: base_hex.clone(),
                    num_rows: n,
                    base_footer_auth_hex: None,
                    chunk_bytes: base_bytes,
                    footer_off: 0,
                    footer_len: 0,
                    spans: None,
                    col_sources: col_sources.clone(),
                    explicit_local_rows: vec![],
                }],
                pred: Some(CrudPred::Cmp {
                    col: "id".into(),
                    cmp: CmpOp::Lt,
                    val: ScalarValue::I64(10),
                }),
                col_specs: HashMap::new(),
                existing_del_pages: HashMap::new(),
                view_pages: vec![],
                max_workers: Some(2),
            },
            None,
            false,
        )
        .unwrap();
        assert_eq!(dv_res.total_newly_deleted, 10);
        assert!(dv_res.total_bytes_written < 1024);
        let del_rel = format!(
            "deletions/{}.ldsv",
            dv_res.page_outcomes[0].new_del_page_hash_hex
        );

        // 3. Compact -> strips 10 tombstones & folds sparse overlay into pristine 90-row base chunk!
        let cmp_res = execute_compact(
            &store,
            CompactPlan {
                input_chunks: vec![CompactInputChunk {
                    page_idx: 0,
                    base_rel,
                    base_uuid_hex: base_hex,
                    num_rows: n,
                    chunk_bytes: base_bytes,
                    base_footer_auth_hex: None,
                    footer_off: 0,
                    footer_len: 0,
                    spans: None,
                    del_page_rel: Some(del_rel),
                    col_sources,
                }],
                base_cols: vec![
                    ColSchemaSpec {
                        name: "id".into(),
                        file_local_column_id: 0,
                        logical_type_id: TYPE_I64,
                        elem_dtype_id: 0,
                        list_depth: 0,
                        shape: vec![],
                        nullable: false,
                        default_val: None,
                        codec_id: None,
                        codec_param: None,
                    },
                    ColSchemaSpec {
                        name: "label".into(),
                        file_local_column_id: 1,
                        logical_type_id: TYPE_I64,
                        elem_dtype_id: 0,
                        list_depth: 0,
                        shape: vec![],
                        nullable: false,
                        default_val: None,
                        codec_id: None,
                        codec_param: None,
                    },
                    ColSchemaSpec {
                        name: "blob".into(),
                        file_local_column_id: 2,
                        logical_type_id: TYPE_BINARY,
                        elem_dtype_id: 0,
                        list_depth: 0,
                        shape: vec![],
                        nullable: false,
                        default_val: None,
                        codec_id: None,
                        codec_param: None,
                    },
                ],
                sidecar_layers: vec![],
                fold_sidecars: true,
                target_chunk_size: Some(100),
                target_chunk_bytes: 64 * 1024 * 1024,
                filter_view: None,
                preserved_views: vec![],
                chunks_per_page: 0,
                base_snap_hash_hex: "0".repeat(32),
                pytree_spec: None,
                key_id: None,
                max_workers: Some(2),
            },
            None,
            false,
        )
        .unwrap();
        assert_eq!(cmp_res.total_rows, 90);
        assert_eq!(cmp_res.base_entries.len(), 1);
        let new_hex = &cmp_res.base_entries[0].chunk_uuid_hex;
        let new_rel = format!("chunks/{}/{new_hex}.ld2", &new_hex[0..2]);
        let nr = store.open_chunk_reader(&new_rel, "n", None, false).unwrap();
        assert_eq!(nr.header.num_rows, 90);
        let lbl = nr.read_column("label").unwrap();
        // Original row 42 is now at index 32 (since 0..10 were deleted)!
        assert_eq!(
            read_cell_as_scalar(&lbl, 32).unwrap(),
            ScalarValue::I64(999)
        );
    }

    #[test]
    fn blob_ref_table_merger_preserves_ns_zero_and_remaps_collisions() {
        let mut merger = BlobRefTableMerger::default();
        // Table 1: standalone ns_id 0 + namespace ns_id 1 -> s3://bucket-a/
        let t1 = BlobRefTables {
            ns_table: vec![(1, "s3://bucket-a/".into())],
            uri_table: vec![(0, "s3://full/standalone.bin".into()), (1, "a.bin".into())],
            version_id_table: vec![],
            init_segment_table: vec![],
        };
        let (u1, _, _) = merger.merge_table(&t1).unwrap();
        assert_eq!(u1, vec![0, 1]);
        assert_eq!(
            merger.tables.uri_table[0],
            (0, "s3://full/standalone.bin".into())
        );
        assert_eq!(merger.tables.uri_table[1], (1, "a.bin".into()));

        // Table 2 reuses ns_id 1 for a different prefix -> must remap to >= 2, never 0.
        let t2 = BlobRefTables {
            ns_table: vec![(1, "s3://bucket-b/".into())],
            uri_table: vec![(1, "b.bin".into()), (0, "s3://full/other.bin".into())],
            version_id_table: vec![],
            init_segment_table: vec![],
        };
        let (u2, _, _) = merger.merge_table(&t2).unwrap();
        let (remapped_ns, path_b) = &merger.tables.uri_table[u2[0] as usize];
        assert!(*remapped_ns >= 2);
        assert_ne!(*remapped_ns, 0);
        assert_eq!(path_b, "b.bin");
        // Standalone ns_id 0 in chunk 2 must stay ns_id 0.
        assert_eq!(
            merger.tables.uri_table[u2[1] as usize],
            (0, "s3://full/other.bin".into())
        );
    }

    #[test]
    fn blob_ref_table_merger_protects_manifest_passthrough_ns_ids_in_both_orders() {
        // Order A: passthrough ns_id=1 arrives first, then local ns_id=1 -> local must relocate.
        let mut m_a = BlobRefTableMerger::default();
        let passthrough = BlobRefTables {
            ns_table: vec![],
            uri_table: vec![(1, "manifest/a.bin".into())],
            version_id_table: vec![],
            init_segment_table: vec![],
        };
        let local = BlobRefTables {
            ns_table: vec![(1, "s3://local/".into())],
            uri_table: vec![(1, "local/b.bin".into())],
            version_id_table: vec![],
            init_segment_table: vec![],
        };
        let (ua1, _, _) = m_a.merge_table(&passthrough).unwrap();
        let (ua2, _, _) = m_a.merge_table(&local).unwrap();
        assert_eq!(
            m_a.tables.uri_table[ua1[0] as usize],
            (1, "manifest/a.bin".into())
        );
        let (local_ns_a, local_p_a) = &m_a.tables.uri_table[ua2[0] as usize];
        assert_ne!(*local_ns_a, 1);
        assert_eq!(local_p_a, "local/b.bin");
        assert!(m_a.tables.ns_table.iter().all(|&(id, _)| id != 1));

        // Order B: local ns_id=1 arrives first, then passthrough ns_id=1 -> local must be relocated.
        let mut m_b = BlobRefTableMerger::default();
        let (ub1, _, _) = m_b.merge_table(&local).unwrap();
        let (ub2, _, _) = m_b.merge_table(&passthrough).unwrap();
        assert_eq!(
            m_b.tables.uri_table[ub2[0] as usize],
            (1, "manifest/a.bin".into())
        );
        let (local_ns_b, local_p_b) = &m_b.tables.uri_table[ub1[0] as usize];
        assert_ne!(*local_ns_b, 1);
        assert_eq!(local_p_b, "local/b.bin");
        assert!(m_b.tables.ns_table.iter().all(|&(id, _)| id != 1));
        assert!(m_b
            .tables
            .ns_table
            .iter()
            .any(|(id, p)| id == local_ns_b && p == "s3://local/"));
    }

    #[test]
    fn verify_content_addressed_page_rejects_corrupted_bytes() {
        let payload = b"authentic-ldsv-page-bytes";
        let digest = blake3::hash(payload).to_hex().to_string();
        let rel = format!("del/{}/{}.ldsv", &digest[0..2], digest);
        verify_content_addressed_page(&rel, payload).unwrap();

        let mut corrupted = payload.to_vec();
        corrupted[0] ^= 0xff;
        assert!(verify_content_addressed_page(&rel, &corrupted).is_err());
    }

    #[test]
    fn canonical_float_bits_rejects_half_ulp_overflow_and_hashes_fp8() {
        // f32::MAX is ~3.4028234663852886e38; 3.4028235677973366e38 rounds to f32::INFINITY.
        assert!(canonical_float_bits(3.4028235677973366e38, TYPE_F32).is_none());
        assert!(canonical_float_bits(65520.0, TYPE_F16).is_none());

        // -0.0 and +0.0 hash identically; NaN is rejected; FP8 scalars hash canonically.
        let neg0 = scalar_to_hashable_for_type(&ScalarValue::F64(-0.0), TYPE_F32, 0).unwrap();
        let pos0 = scalar_to_hashable_for_type(&ScalarValue::F64(0.0), TYPE_F32, 0).unwrap();
        assert_eq!(neg0, pos0);
        assert!(scalar_to_hashable_for_type(&ScalarValue::F64(f64::NAN), TYPE_F64, 0).is_none());
        let fp8 = scalar_to_hashable_for_type(&ScalarValue::F64(1.0), TYPE_FP8_E4M3FN, 0).unwrap();
        assert_eq!(fp8, HashableKey::F64Bits(1.0f64.to_bits()));
    }

    #[test]
    fn test_find_keys_fast_paths_float_bool_int_utf8_and_del_cursor() {
        let tmp = tempfile::tempdir().unwrap();
        let store =
            Ldv2Store::open(tmp.path().to_str().unwrap(), &HashMap::new(), true, None).unwrap();

        let n = 64u32;
        let mut i64_data = Vec::with_capacity(n as usize * 8);
        let mut f32_data = Vec::with_capacity(n as usize * 4);
        let mut f64_data = Vec::with_capacity(n as usize * 8);
        let mut f16_data = Vec::with_capacity(n as usize * 2);
        let mut bool_data = Vec::with_capacity(n as usize);
        let mut str_offs = vec![0u64];
        let mut str_data = Vec::new();

        for i in 0..n {
            i64_data.extend_from_slice(&((i as i64) * 10).to_le_bytes());
            let f32_val = match i {
                0 => 0.0f32,
                1 => -0.0f32,
                2 => f32::NAN,
                _ => (i as f32) * 1.5,
            };
            f32_data.extend_from_slice(&f32_val.to_le_bytes());
            let f64_val = match i {
                0 => 0.0f64,
                1 => -0.0f64,
                2 => f64::NAN,
                _ => (i as f64) * 2.25,
            };
            f64_data.extend_from_slice(&f64_val.to_le_bytes());
            let f16_bits = f64_to_f16_rne((i % 8) as f64);
            f16_data.extend_from_slice(&f16_bits.to_le_bytes());
            bool_data.push(u8::from(i % 2 == 0));
            let s = if i % 3 == 0 {
                format!("key-hit-{i}")
            } else {
                format!("other-{i}")
            };
            str_data.extend_from_slice(s.as_bytes());
            str_offs.push(str_data.len() as u64);
        }

        let base_uuid = generate_uuid_v4().unwrap();
        let base_hex = uuid_to_hex(&base_uuid);
        let base_rel = format!("chunks/{}/{base_hex}.ld2", &base_hex[0..2]);
        let mut bopts = ChunkWriteOptions::default();
        bopts.chunk_uuid = Some(base_uuid);
        bopts.sync_file = false;
        let mut written = write_chunk_to_vec(
            n,
            vec![
                ColumnInput::scalar(0, "k_i64", TYPE_I64, i64_data),
                ColumnInput::scalar(1, "k_f32", TYPE_F32, f32_data),
                ColumnInput::scalar(2, "k_f64", TYPE_F64, f64_data),
                ColumnInput::scalar(3, "k_f16", TYPE_F16, f16_data),
                ColumnInput::scalar(4, "k_bool", TYPE_BOOL, bool_data),
                ColumnInput {
                    column_id: 5,
                    name: "k_str".into(),
                    payload: ColumnPayload::VarLen {
                        is_utf8: true,
                        offsets: str_offs,
                        data: str_data,
                    },
                    validity: None,
                    codec_id: CODEC_NONE,
                    codec_param: 0,
                    force_standalone: false,
                    explicit_group_id: None,
                    align_4k: false,
                },
            ],
            &bopts,
        )
        .unwrap();
        let _dir = build_base_chunk_dir_entry(&written).unwrap();
        let chunk_bytes = written.bytes.len() as u64;
        let footer_off = written.footer_off;
        let footer_len = written.footer_len;
        store.put(&base_rel, std::mem::take(&mut written.bytes), true).unwrap();

        // Build a deletion page deleting rows 0, 3, 6, 10, 63!
        let del_uuid = base_uuid;
        let mut del_bm = RoaringBitmap::new();
        for r in [0u32, 3, 6, 10, 63] {
            del_bm.insert(r);
        }
        let (ldsv_bytes, ldsv_hash) = encode_ldsv_page_with_codec(
            &[ChunkSelectionInput {
                chunk_uuid: del_uuid,
                bitmap: del_bm,
                weights: None,
            }],
            false,
            LDSV_WEIGHTS_F32,
        )
        .unwrap();
        let del_rel = format!("deletions/{}.ldsv", hex_hash32(&ldsv_hash));
        store.put(&del_rel, ldsv_bytes, true).unwrap();

        let make_task = |flid: u32, with_del: bool| FindKeysChunkTask {
            page_idx: 0,
            slot_idx: flid as usize,
            base_rel: base_rel.clone(),
            base_uuid_hex: base_hex.clone(),
            num_rows: n,
            base_footer_auth_hex: None,
            chunk_bytes,
            footer_off,
            footer_len,
            spans: None,
            del_page_rel: with_del.then(|| del_rel.clone()),
            key_source: ColReadSource::Base {
                file_local_column_id: flid,
            },
        };
        let spec = |flid: u32, tid: u16| ColSchemaSpec {
            name: format!("c{flid}"),
            file_local_column_id: flid,
            logical_type_id: tid,
            elem_dtype_id: 0,
            nullable: true,
            codec_id: None,
            codec_param: None,
            default_val: None,
            list_depth: 0,
            shape: Vec::new(),
        };

        // 1. Single-key F32 with -0.0 == +0.0 (row 0 deleted, row 1 survives -> hits row 1!),
        // plus colliding float32 target keys!
        let res_f32_single = execute_find_keys(
            &store,
            FindKeysPlan {
                chunks: vec![make_task(1, true)],
                key_spec: spec(1, TYPE_F32),
                target_keys: vec![ScalarValue::F64(0.0)],
                max_workers: Some(2),
            },
            None,
            false,
        )
        .unwrap();
        assert_eq!(res_f32_single.len(), 1);
        assert_eq!(res_f32_single[0].local_row, 1);
        assert_eq!(res_f32_single[0].target_idx, 0);

        // Multi-key F32 with NaN (must NOT match row 2!) and collision (1.0 vs 1.0 + 1e-12 -> same f32)
        let res_f32_multi = execute_find_keys(
            &store,
            FindKeysPlan {
                chunks: vec![make_task(1, false)],
                key_spec: spec(1, TYPE_F32),
                target_keys: vec![
                    ScalarValue::F64(f64::NAN),
                    ScalarValue::F64(3.0 * 1.5),
                    ScalarValue::F64(3.0 * 1.5 + 1e-12),
                ],
                max_workers: Some(2),
            },
            None,
            false,
        )
        .unwrap();
        // Row 3 has value 3 * 1.5 = 4.5 -> must emit BOTH target_idx 1 and 2, and NEVER row 2 (NaN)!
        assert_eq!(res_f32_multi.len(), 2, "got={res_f32_multi:?}");
        assert!(
            res_f32_multi
                .iter()
                .all(|m| m.local_row == 3 && (m.target_idx == 1 || m.target_idx == 2)),
            "got={res_f32_multi:?}"
        );

        // 2. Multi-key F64 (-0.0 == +0.0, NaN rejected)
        let res_f64 = execute_find_keys(
            &store,
            FindKeysPlan {
                chunks: vec![make_task(2, true)],
                key_spec: spec(2, TYPE_F64),
                target_keys: vec![
                    ScalarValue::F64(f64::NAN),
                    ScalarValue::F64(0.0),
                    ScalarValue::F64(5.0 * 2.25),
                ],
                max_workers: Some(2),
            },
            None,
            false,
        )
        .unwrap();
        let f64_pairs: Vec<(u32, usize)> = res_f64
            .iter()
            .map(|m| (m.local_row, m.target_idx))
            .collect();
        // Row 0 deleted, row 1 (-0.0 == 0.0) survives -> target 1; row 5 -> target 2.
        assert_eq!(f64_pairs, vec![(1, 1), (5, 2)]);

        // 3. F16 fast path
        let res_f16 = execute_find_keys(
            &store,
            FindKeysPlan {
                chunks: vec![make_task(3, true)],
                key_spec: spec(3, TYPE_F16),
                target_keys: vec![ScalarValue::F64(3.0)],
                max_workers: Some(2),
            },
            None,
            false,
        )
        .unwrap();
        let f16_rows: Vec<u32> = res_f16.iter().map(|m| m.local_row).collect();
        // Rows with i % 8 == 3 in 0..64 excluding deleted 0,3,6,10,63:
        assert_eq!(f16_rows, vec![11, 19, 27, 35, 43, 51, 59]);

        // 4. Bool fast path
        let res_bool = execute_find_keys(
            &store,
            FindKeysPlan {
                chunks: vec![make_task(4, true)],
                key_spec: spec(4, TYPE_BOOL),
                target_keys: vec![ScalarValue::Bool(true), ScalarValue::Bool(false)],
                max_workers: Some(2),
            },
            None,
            false,
        )
        .unwrap();
        assert_eq!(res_bool.len(), (n - 5) as usize);

        // 5. Single-key & multi-key I64 + UTF8
        let res_i64 = execute_find_keys(
            &store,
            FindKeysPlan {
                chunks: vec![make_task(0, true)],
                key_spec: spec(0, TYPE_I64),
                target_keys: vec![ScalarValue::I64(100), ScalarValue::I64(630)],
                max_workers: Some(2),
            },
            None,
            false,
        )
        .unwrap();
        let i64_pairs: Vec<(u32, usize)> =
            res_i64.iter().map(|m| (m.local_row, m.target_idx)).collect();
        // Row 10 deleted, row 63 deleted -> empty!
        assert!(i64_pairs.is_empty());

        let res_str_single = execute_find_keys(
            &store,
            FindKeysPlan {
                chunks: vec![make_task(5, true)],
                key_spec: spec(5, TYPE_UTF8),
                target_keys: vec![ScalarValue::Utf8("key-hit-9".into())],
                max_workers: Some(2),
            },
            None,
            false,
        )
        .unwrap();
        assert_eq!(res_str_single.len(), 1);
        assert_eq!(res_str_single[0].local_row, 9);
    }

    #[test]
    fn test_blob_ref_table_merger_zero_clone_dedup_and_ns_relocation() {
        let mut merger = BlobRefTableMerger::default();
        let chunk1 = BlobRefTables {
            ns_table: vec![(1, "s3://bucket-a/".into()), (2, "s3://bucket-b/".into())],
            uri_table: vec![
                (0, "https://standalone.example/a.bin".into()),
                (1, "shard_001.tar".into()),
                (2, "shard_002.tar".into()),
            ],
            version_id_table: vec!["v1".into(), "v2".into()],
            init_segment_table: vec![InitSegmentEntry {
                uri_id: 2,
                version_id_idx: 0,
                etag_hint64: 0xAA,
                ftyp_off: 0,
                ftyp_len: 32,
                moov_off: 32,
                moov_len: 128,
                width: 1920,
                height: 1080,
                timescale: 90000,
                track_id: 1,
                extradata: vec![1, 2, 3, 4, 5, 6, 7, 8],
            }],
        };
        let (u1, v1, i1) = merger.merge_table(&chunk1).unwrap();
        assert_eq!(u1, vec![0, 1, 2]);
        assert_eq!(v1, vec![0, 1]);
        assert_eq!(i1, vec![0]);

        // Chunk 1b repeats exact URIs & init segment -> zero-clone deduplication to existing IDs!
        let (u1b, v1b, i1b) = merger.merge_table(&chunk1).unwrap();
        assert_eq!(u1b, u1);
        assert_eq!(v1b, v1);
        assert_eq!(i1b, i1);
        assert_eq!(merger.tables.uri_table.len(), 3);
        assert_eq!(merger.tables.init_segment_table.len(), 1);

        // Chunk 2 introduces ns_id=1 as an immutable manifest-passthrough ns_id -> relocates local ns 1!
        let chunk2 = BlobRefTables {
            ns_table: vec![(2, "s3://bucket-b/".into())],
            uri_table: vec![
                (1, "passthrough/immutable.bin".into()),
                (0, "https://standalone.example/a.bin".into()),
                (2, "shard_002.tar".into()),
            ],
            version_id_table: vec!["v1".into(), "v3".into()],
            init_segment_table: vec![InitSegmentEntry {
                uri_id: 2,
                version_id_idx: 0,
                etag_hint64: 0xAA,
                ftyp_off: 0,
                ftyp_len: 32,
                moov_off: 32,
                moov_len: 128,
                width: 1920,
                height: 1080,
                timescale: 90000,
                track_id: 1,
                extradata: vec![1, 2, 3, 4, 5, 6, 7, 8],
            }],
        };
        let (u2, v2, i2) = merger.merge_table(&chunk2).unwrap();
        assert_eq!(v2, vec![0, 2]);
        assert_eq!(u2[1], 0);
        assert_eq!(u2[2], 2);
        assert_eq!(i2, vec![0]);
        let init0 = &merger.tables.init_segment_table[0];
        let (init_ns, init_path) = &merger.tables.uri_table[init0.uri_id as usize];
        assert_ne!(*init_ns, 1, "local bucket-a must have been relocated off ns_id 1");
        assert_eq!(init_path, "shard_002.tar");
        assert_eq!(
            merger.tables.uri_table[u2[0] as usize],
            (1, "passthrough/immutable.bin".into())
        );
    }

    #[test]
    fn test_surviving_rows_and_del_cursor_exact_parity() {
        let mut bm = RoaringBitmap::new();
        for r in [0u32, 1, 5, 6, 7, 15, 99] {
            bm.insert(r);
        }
        let got = surviving_rows_excluding(20, &bm);
        let expected: Vec<u32> = (0..20).filter(|r| !bm.contains(*r)).collect();
        assert_eq!(got, expected);

        // All deleted
        let mut all_bm = RoaringBitmap::new();
        for r in 0..10u32 {
            all_bm.insert(r);
        }
        assert!(surviving_rows_excluding(10, &all_bm).is_empty());

        // DelCursor exact parity on ascending scan
        let mut cur = DelCursor::new(Some(&bm));
        for r in 0..25u32 {
            assert_eq!(cur.is_deleted(r), bm.contains(r), "row {r}");
        }
    }
}
