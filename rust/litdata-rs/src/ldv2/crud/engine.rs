//! Parallel Rust CRUD Execution Engines built on `Ldv2Store`, `ChunkReaderV2`, `writer`, and
//! `ldv2_rayon_pool()`:
//! 1. `execute_overlay_update` — Xet-style adaptive Sparse Row-Patch / Dense Column-Overlay engine
//! 2. `execute_delete_dv` — Iceberg/Lance-style RoaringBitmap Deletion Vector engine
//! 3. `execute_transform_chunks` — Parallel single-pass fused CoW rewrite / transaction engine
//! 4. `execute_find_keys` — Parallel key-column lookup engine for `upsert(..., on=...)`
//! 5. `execute_compact` — Parallel zero-copy compaction engine (strips DVs, folds overlays/sidecars)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Mutex;

use rayon::prelude::*;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::ldv2::codecs::{f16_to_f32, f32_to_bf16_rne, f32_to_f16_rne};
use crate::ldv2::crud::ops::{
    bf16_to_f32, build_sparse_patch_column, concat_decoded_columns, decoded_column_to_input,
    evaluate_pred, merge_sparse_overlay_column, patch_decoded_column_broadcast,
    patch_decoded_column_sparse, read_cell_as_scalar, synthesize_default_column,
    widen_decoded_column,
};
use crate::ldv2::crud::{
    parse_snap_hash16, run_in_pool, ColReadSource, ColSchemaSpec, CrudBaseDirEntryJson, CrudPred,
    CrudSidecarDirEntryJson, ScalarValue,
};
use crate::ldv2::crypto::KeyRing;
use crate::ldv2::format::{
    generate_uuid_v4, hex_to_uuid, uuid_to_hex, BlobRefTables, InitSegmentEntry, Ldv2Error,
    Ldv2Result, SidecarProvenance, CODEC_NONE, COL_FLAG_ALIGN_4K, ENC_PACKED_GROUP_MEMBER,
    FILE_KIND_BASE_CHUNK, FILE_KIND_SIDECAR_CHUNK, TYPE_BF16, TYPE_BINARY, TYPE_F16, TYPE_F32,
    TYPE_F64, TYPE_I16, TYPE_I32, TYPE_I64, TYPE_I8, TYPE_TIMESTAMP_NS, TYPE_TIMESTAMP_US,
    TYPE_U16, TYPE_U32, TYPE_U64, TYPE_U8, TYPE_UTF8,
};
use crate::ldv2::manifest::{
    build_base_chunk_dir_entry, build_sidecar_chunk_dir_entry, decode_ldsv_page,
    encode_ldsv_page_with_codec, hex_hash32, ChunkSelectionInput, LDSV_FLAG_HAS_WEIGHTS,
    LDSV_WEIGHTS_F32, LDSV_WEIGHTS_UNIFORM_F32,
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

/// Computes RAM-safe worker cap for memory-heavy full-chunk rewrite / compaction ops.
fn ram_capped_workers(requested: Option<usize>, target_chunk_bytes: u64) -> Option<usize> {
    let budget = ResourceBudget::detect();
    let ram = budget.node_ram_bytes.unwrap_or(4 * 1024 * 1024 * 1024);
    let per_worker = target_chunk_bytes.max(32 * 1024 * 1024).saturating_mul(3);
    let safe_max = ((ram / 2) / per_worker).clamp(1, budget.node_cpus as u64) as usize;
    match requested {
        Some(n) => Some(n.clamp(1, safe_max.max(1))),
        None => Some(safe_max.max(1)),
    }
}

/// Batch-loads a set of unique `.ldsv` deletion pages concurrently via `store.get_many`.
fn load_deletion_pages_batch(
    store: &Ldv2Store,
    rels: &HashSet<String>,
) -> Ldv2Result<HashMap<String, HashMap<[u8; 16], RoaringBitmap>>> {
    if rels.is_empty() {
        return Ok(HashMap::new());
    }
    let rel_vec: Vec<String> = rels.iter().cloned().collect();
    let bufs = store.get_many(&rel_vec, 32)?;
    let mut out = HashMap::with_capacity(rel_vec.len());
    for (rel, bytes) in rel_vec.into_iter().zip(bufs) {
        let decoded = decode_ldsv_page(&bytes, None)?;
        let mut map = HashMap::with_capacity(decoded.chunks.len());
        for ch in decoded.chunks {
            map.insert(ch.chunk_uuid, ch.bitmap);
        }
        out.insert(rel, map);
    }
    Ok(out)
}

type InitSegKey = (u32, u32, u64, u64, u32, u64, u32);

/// Deduplicating merger for `BlobRefTables` across compacted chunks (remaps `uri_id`,
/// `version_id_idx`, and `init_segment_id` cleanly on `BlobRefRow` / `VideoSegmentRow`).
#[derive(Default)]
struct BlobRefTableMerger {
    tables: BlobRefTables,
    ns_map: HashMap<String, u32>,
    uri_map: HashMap<(u32, String), u32>,
    ver_map: HashMap<String, u32>,
    init_map: HashMap<InitSegKey, u32>,
}

impl BlobRefTableMerger {
    fn is_empty(&self) -> bool {
        self.tables.ns_table.is_empty()
            && self.tables.uri_table.is_empty()
            && self.tables.version_id_table.is_empty()
            && self.tables.init_segment_table.is_empty()
    }

    fn merge_table(&mut self, src: &BlobRefTables) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let mut ns_remap: HashMap<u32, u32> = HashMap::with_capacity(src.ns_table.len());
        for (old_ns, prefix) in &src.ns_table {
            let new_ns = if let Some(&id) = self.ns_map.get(prefix) {
                id
            } else {
                let id = self.tables.ns_table.len() as u32;
                self.tables.ns_table.push((id, prefix.clone()));
                self.ns_map.insert(prefix.clone(), id);
                id
            };
            ns_remap.insert(*old_ns, new_ns);
        }

        let mut uri_remap = Vec::with_capacity(src.uri_table.len());
        for (old_ns, path) in &src.uri_table {
            let new_ns = ns_remap.get(old_ns).copied().unwrap_or(*old_ns);
            let key = (new_ns, path.clone());
            let new_uid = if let Some(&id) = self.uri_map.get(&key) {
                id
            } else {
                let id = self.tables.uri_table.len() as u32;
                self.tables.uri_table.push((new_ns, path.clone()));
                self.uri_map.insert(key, id);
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
        for e in &src.init_segment_table {
            let new_uri = uri_remap
                .get(e.uri_id as usize)
                .copied()
                .unwrap_or(e.uri_id);
            let new_ver = if e.version_id_idx == u32::MAX {
                u32::MAX
            } else {
                ver_remap
                    .get(e.version_id_idx as usize)
                    .copied()
                    .unwrap_or(e.version_id_idx)
            };
            let key = (
                new_uri,
                new_ver,
                e.etag_hint64,
                e.ftyp_off,
                e.ftyp_len,
                e.moov_off,
                e.moov_len,
            );
            let new_id = if let Some(&id) = self.init_map.get(&key) {
                id
            } else {
                let id = self.tables.init_segment_table.len() as u32;
                self.tables.init_segment_table.push(InitSegmentEntry {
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
                    extradata: e.extradata.clone(),
                });
                self.init_map.insert(key, id);
                id
            };
            init_remap.push(new_id);
        }

        (uri_remap, ver_remap, init_remap)
    }

    fn remap_column(&mut self, col: &mut DecodedColumn, src_tables: Option<&BlobRefTables>) {
        let Some(src) = src_tables else {
            return;
        };
        match &mut col.values {
            DecodedValues::BlobRef(rows) => {
                let (uri_remap, ver_remap, _) = self.merge_table(src);
                for r in rows.iter_mut() {
                    if let Some(&u) = uri_remap.get(r.uri_id as usize) {
                        r.uri_id = u;
                    }
                    if r.version_id_idx != u32::MAX {
                        if let Some(&v) = ver_remap.get(r.version_id_idx as usize) {
                            r.version_id_idx = v;
                        }
                    }
                }
            }
            DecodedValues::VideoSegment(rows) => {
                let (uri_remap, ver_remap, init_remap) = self.merge_table(src);
                for r in rows.iter_mut() {
                    if let Some(&u) = uri_remap.get(r.uri_id as usize) {
                        r.uri_id = u;
                    }
                    if let Some(&init_id) = init_remap.get(r.init_segment_id as usize) {
                        r.init_segment_id = init_id;
                    }
                    if r.version_id_idx != u32::MAX {
                        if let Some(&v) = ver_remap.get(r.version_id_idx as usize) {
                            r.version_id_idx = v;
                        }
                    }
                }
            }
            _ => {}
        }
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
    slot: &'a mut Option<ChunkReaderV2>,
    base_rel: &str,
    base_uuid_hex: &str,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<&'a ChunkReaderV2> {
    if slot.is_none() {
        let r = store.open_chunk_reader(
            base_rel,
            &format!("chunk:{base_uuid_hex}"),
            key_ring,
            require_encryption,
        )?;
        *slot = Some(r);
    }
    Ok(slot.as_ref().unwrap())
}

/// Reads a single column from a base chunk, using remote HTTP range projection when on a cloud
/// store and no full-chunk `ChunkReaderV2` is already open (avoids 64 MB full-chunk download!).
#[allow(clippy::too_many_arguments)]
fn read_base_col_projected(
    store: &Ldv2Store,
    base_reader_slot: &mut Option<ChunkReaderV2>,
    base_rel: &str,
    base_uuid_hex: &str,
    flid: u32,
    spec: Option<&ColSchemaSpec>,
    num_rows: usize,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<DecodedColumn> {
    if let Some(br) = base_reader_slot.as_ref() {
        if let Some(&idx) = br.id_to_index.get(&flid) {
            return br.read_column_by_index(idx);
        } else if let Some(sp) = spec {
            return synthesize_default_column(sp, num_rows);
        } else {
            return Err(Ldv2Error::InvalidArgument(format!(
                "base column_id {flid} missing from {base_rel}"
            )));
        }
    }
    if !store.is_local() {
        let fallback_names = spec
            .map(|s| vec![s.name.clone()])
            .unwrap_or_else(|| vec![String::new()]);
        match store.read_chunk_columns_remote_with_spans(
            base_rel,
            &format!("chunk:{base_uuid_hex}"),
            0,
            &[flid as usize],
            &fallback_names,
            None,
            None,
            0,
            0,
            key_ring,
            require_encryption,
        ) {
            Ok((mut cols, _, _)) if !cols.is_empty() => return Ok(cols.remove(0)),
            Err(Ldv2Error::InvalidArgument(_)) if spec.is_some() => {
                return synthesize_default_column(spec.unwrap(), num_rows);
            }
            Err(e) => return Err(e),
            _ => {}
        }
    }
    let br = ensure_base_reader(
        store,
        base_reader_slot,
        base_rel,
        base_uuid_hex,
        key_ring,
        require_encryption,
    )?;
    if let Some(&idx) = br.id_to_index.get(&flid) {
        br.read_column_by_index(idx)
    } else if let Some(sp) = spec {
        synthesize_default_column(sp, num_rows)
    } else {
        Err(Ldv2Error::InvalidArgument(format!(
            "base column_id {flid} missing from {base_rel}"
        )))
    }
}

/// Resolves a logical column for a chunk across base, dense overlay, sparse overlay, or schema default,
/// and widens it to `spec` (if provided) so post-`cast_columns` / widened chunks stay consistent.
#[allow(clippy::too_many_arguments)]
fn read_resolved_col(
    store: &Ldv2Store,
    base_reader_slot: &mut Option<ChunkReaderV2>,
    base_rel: &str,
    base_uuid_hex: &str,
    sidecar_readers: &mut HashMap<String, ChunkReaderV2>,
    src: &ColReadSource,
    spec: Option<&ColSchemaSpec>,
    num_rows: usize,
    key_ring: Option<&KeyRing>,
    require_encryption: bool,
) -> Ldv2Result<DecodedColumn> {
    let raw_col = match src {
        ColReadSource::Base {
            file_local_column_id,
        } => read_base_col_projected(
            store,
            base_reader_slot,
            base_rel,
            base_uuid_hex,
            *file_local_column_id,
            spec,
            num_rows,
            key_ring,
            require_encryption,
        )?,
        ColReadSource::Sidecar {
            rel_path,
            file_local_column_id,
            fallback_base_flid,
            ..
        } => {
            if !sidecar_readers.contains_key(rel_path) {
                let r = store.open_chunk_reader(
                    rel_path,
                    &sidecar_cache_key(rel_path),
                    key_ring,
                    require_encryption,
                )?;
                sidecar_readers.insert(rel_path.clone(), r);
            }
            let sr = &sidecar_readers[rel_path];
            let Some(&s_idx) = sr.id_to_index.get(file_local_column_id) else {
                if let Some(fb) = fallback_base_flid {
                    let c = read_base_col_projected(
                        store,
                        base_reader_slot,
                        base_rel,
                        base_uuid_hex,
                        *fb,
                        spec,
                        num_rows,
                        key_ring,
                        require_encryption,
                    )?;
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
            let patch_col = sr.read_column_by_index(s_idx)?;
            if let Some(ref smap) = sr.sparse_row_map {
                let fb = fallback_base_flid.ok_or_else(|| {
                    Ldv2Error::InvalidFormat(format!(
                        "sparse sidecar {rel_path} requires fallback_base_flid"
                    ))
                })?;
                let base_col = read_base_col_projected(
                    store,
                    base_reader_slot,
                    base_rel,
                    base_uuid_hex,
                    fb,
                    spec,
                    num_rows,
                    key_ring,
                    require_encryption,
                )?;
                merge_sparse_overlay_column(&base_col, &patch_col, smap)?
            } else {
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
    if plan.chunks.is_empty() {
        return Ok(OverlayUpdateResult {
            chunk_outcomes: Vec::new(),
            total_rows_updated: 0,
            total_bytes_written: 0,
        });
    }
    let enc_opt: Option<(u32, [u8; 32])> = match (plan.key_id, key_ring) {
        (Some(kid), Some(kr)) if kid != 0 => Some((kid, *kr.get(kid)?)),
        _ => None,
    };
    let snap_hash16 = parse_snap_hash16(&plan.base_snap_hash_hex)?;

    // Pre-load unique deletion pages concurrently once to avoid re-reading per chunk.
    let unique_del_rels: HashSet<String> = plan
        .chunks
        .iter()
        .filter_map(|c| c.del_page_rel.clone())
        .collect();
    let del_pages_cache = load_deletion_pages_batch(store, &unique_del_rels)?;

    let written_rels = Mutex::new(Vec::<String>::new());

    let chunk_results: Vec<Option<OverlayChunkOutcome>> = run_in_pool(plan.max_workers, || {
        plan.chunks
            .par_iter()
            .map(|task| -> Ldv2Result<Option<OverlayChunkOutcome>> {
                let n = task.num_rows as usize;
                let base_uuid = hex_to_uuid(&task.base_uuid_hex)?;
                let del_bm = task
                    .del_page_rel
                    .as_ref()
                    .and_then(|rel| del_pages_cache.get(rel))
                    .and_then(|m| m.get(&base_uuid));

                let mut base_reader: Option<ChunkReaderV2> = None;
                let mut sidecar_readers: HashMap<String, ChunkReaderV2> = HashMap::new();
                let mut loaded_cols: HashMap<String, DecodedColumn> = HashMap::new();
                let target_names: HashSet<&str> =
                    task.targets.iter().map(|t| t.spec.name.as_str()).collect();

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
                            for pc in &pcols {
                                if !loaded_cols.contains_key(pc) {
                                    let src = task.col_sources.get(pc).ok_or_else(|| {
                                        Ldv2Error::InvalidArgument(format!(
                                            "missing col_source for predicate col '{pc}'"
                                        ))
                                    })?;
                                    let mut col = read_resolved_col(
                                        store,
                                        &mut base_reader,
                                        &task.base_rel,
                                        &task.base_uuid_hex,
                                        &mut sidecar_readers,
                                        src,
                                        plan.col_specs.get(pc),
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

                    // Check existing overlay slot (anti-fragmentation merge!).
                    let mut existing_sparse_reader: Option<&ChunkReaderV2> = None;
                    let mut existing_is_dense = false;
                    if let Some(ref ov_rel) = tgt.existing_overlay_rel {
                        if !sidecar_readers.contains_key(ov_rel) {
                            let r = store.open_chunk_reader(
                                ov_rel,
                                &sidecar_cache_key(ov_rel),
                                key_ring,
                                require_encryption,
                            )?;
                            sidecar_readers.insert(ov_rel.clone(), r);
                        }
                        let sr = &sidecar_readers[ov_rel];
                        if sr.sparse_row_map.is_some() {
                            existing_sparse_reader = Some(sr);
                        } else {
                            existing_is_dense = true;
                        }
                    }

                    // Decide sparse vs dense!
                    let mut merged_sparse: Option<(Vec<u32>, Vec<ScalarValue>)> = None;
                    if !tgt.force_dense && !existing_is_dense {
                        if let Some(sr) = existing_sparse_reader {
                            let old_map = sr.sparse_row_map.as_ref().unwrap();
                            let combined_card = {
                                let mut u = old_map.clone();
                                for &r in new_map.keys() {
                                    u.insert(r);
                                }
                                u.len() as usize
                            };
                            if should_use_sparse_overlay(combined_card, n, tgt.spec.logical_type_id)
                            {
                                // Merge old sparse patch rows + new patch rows WITHOUT reading base!
                                let ov_flid = tgt
                                    .existing_overlay_flid
                                    .unwrap_or(tgt.spec.file_local_column_id);
                                let &s_idx = sr.id_to_index.get(&ov_flid).ok_or_else(|| {
                                    Ldv2Error::InvalidFormat(format!(
                                        "existing sparse overlay missing col_id {ov_flid}"
                                    ))
                                })?;
                                let old_col = sr.read_column_by_index(s_idx)?;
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
                            // 100% dense overwrite fast path: ZERO base read needed!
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
                                c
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
                                    &task.base_rel,
                                    &task.base_uuid_hex,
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
                    written_rels.lock().unwrap().push(sidecar_rel);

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

    let rels = written_rels.into_inner().unwrap();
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
    let del_by_rel = load_deletion_pages_batch(store, &del_rel_set)?;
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
                    let existing_bm = existing_del_by_page
                        .get(&task.page_idx)
                        .and_then(|m| m.get(&base_uuid));

                    let mut newly_del = RoaringBitmap::new();
                    for &r in &task.explicit_local_rows {
                        if r < task.num_rows && existing_bm.is_none_or(|bm| !bm.contains(r)) {
                            newly_del.insert(r);
                        }
                    }

                    if let Some(ref pred) = plan.pred {
                        let mut base_reader: Option<ChunkReaderV2> = None;
                        let mut sidecar_readers: HashMap<String, ChunkReaderV2> = HashMap::new();
                        let mut cols: HashMap<String, DecodedColumn> =
                            HashMap::with_capacity(pred_cols.len());
                        for pc in &pred_cols {
                            let src = task.col_sources.get(pc).ok_or_else(|| {
                                Ldv2Error::InvalidArgument(format!(
                                    "missing col_source for delete pred col '{pc}'"
                                ))
                            })?;
                            let col = read_resolved_col(
                                store,
                                &mut base_reader,
                                &task.base_rel,
                                &task.base_uuid_hex,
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
                        for (i, &m) in mask.iter().enumerate() {
                            if m {
                                let r = i as u32;
                                if existing_bm.is_none_or(|bm| !bm.contains(r)) {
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
                written_rels.lock().unwrap().push(rel);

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

    let view_updates: Vec<DeleteDvViewPageUpdate> = run_in_pool(plan.max_workers, || {
        affected_view_pages
            .par_iter()
            .map(|vp| -> Ldv2Result<DeleteDvViewPageUpdate> {
                let raw = store.get(&vp.old_view_page_rel)?.data;
                let decoded = decode_ldsv_page(&raw, None)?;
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
                written_rels.lock().unwrap().push(vrel);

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

    let rels = written_rels.into_inner().unwrap();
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
    if plan.chunks.is_empty() {
        return Ok(TransformResult {
            chunk_outcomes: Vec::new(),
            view_updates: Vec::new(),
            total_rows_deleted: 0,
            total_rows_updated: 0,
            total_bytes_written: 0,
        });
    }

    let enc_opt: Option<(u32, [u8; 32])> = match (plan.key_id, key_ring) {
        (Some(kid), Some(kr)) if kid != 0 => Some((kid, *kr.get(kid)?)),
        _ => None,
    };
    let snap_hash16 = parse_snap_hash16(&plan.base_snap_hash_hex)?;

    let mut all_specs: HashMap<String, &ColSchemaSpec> = HashMap::new();
    for s in &plan.base_cols {
        all_specs.insert(s.name.clone(), s);
    }
    for sl in &plan.sidecar_layers {
        for s in &sl.cols {
            all_specs.entry(s.name.clone()).or_insert(s);
        }
    }

    let unique_del_rels: HashSet<String> = plan
        .chunks
        .iter()
        .filter_map(|c| c.del_page_rel.clone())
        .collect();
    let del_pages_cache = load_deletion_pages_batch(store, &unique_del_rels)?;
    let effective_workers = ram_capped_workers(plan.max_workers, 64 * 1024 * 1024);

    let written_rels = Mutex::new(Vec::<String>::new());

    // Returns (outcome, keep_indices_for_view_remap)
    let results: Vec<TransformChunkResult> = run_in_pool(effective_workers, || {
        plan.chunks
            .par_iter()
            .map(|task| -> Ldv2Result<TransformChunkResult> {
                let n = task.num_rows as usize;
                let old_uuid = hex_to_uuid(&task.base_uuid_hex)?;
                let existing_del = task
                    .del_page_rel
                    .as_ref()
                    .and_then(|rel| del_pages_cache.get(rel))
                    .and_then(|m| m.get(&old_uuid));

                let mut live_mask = vec![true; n];
                if let Some(dbm) = existing_del {
                    for r in dbm.iter() {
                        if (r as usize) < n {
                            live_mask[r as usize] = false;
                        }
                    }
                }
                let initial_live_count = live_mask.iter().filter(|&&b| b).count();

                let mut base_reader: Option<ChunkReaderV2> = None;
                let mut sidecar_readers: HashMap<String, ChunkReaderV2> = HashMap::new();
                let mut loaded_cols: HashMap<String, DecodedColumn> = HashMap::new();
                let mut mutated_cols: HashSet<String> = HashSet::new();
                let mut updated_rows_bm = RoaringBitmap::new();
                let mut newly_deleted = 0usize;

                let load_col = |cname: &str,
                                loaded: &mut HashMap<String, DecodedColumn>,
                                br: &mut Option<ChunkReaderV2>,
                                sr: &mut HashMap<String, ChunkReaderV2>|
                 -> Ldv2Result<()> {
                    if loaded.contains_key(cname) {
                        return Ok(());
                    }
                    let src = task.col_sources.get(cname).ok_or_else(|| {
                        Ldv2Error::InvalidArgument(format!("missing col_source for '{cname}'"))
                    })?;
                    let col = read_resolved_col(
                        store,
                        br,
                        &task.base_rel,
                        &task.base_uuid_hex,
                        sr,
                        src,
                        all_specs.get(cname).copied(),
                        n,
                        key_ring,
                        require_encryption,
                    )?;
                    loaded.insert(cname.to_string(), col);
                    Ok(())
                };

                let all_ops = plan.ops.iter().chain(task.chunk_ops.iter());
                for op in all_ops {
                    match op {
                        TransformOp::UpdateBroadcast { pred, patches } => {
                            let mut pcols = Vec::new();
                            pred.referenced_columns(&mut pcols);
                            for pc in &pcols {
                                load_col(
                                    pc,
                                    &mut loaded_cols,
                                    &mut base_reader,
                                    &mut sidecar_readers,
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
                                let filtered: Vec<(u32, ScalarValue)> = pairs
                                    .iter()
                                    .filter(|(r, _)| (*r as usize) < n && live_mask[*r as usize])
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
                            for pc in &pcols {
                                load_col(
                                    pc,
                                    &mut loaded_cols,
                                    &mut base_reader,
                                    &mut sidecar_readers,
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

                // Ensure base_reader is open so we can preserve codecs/user_metadata/blob_ref_tables.
                if base_reader.is_none() {
                    let r = store.open_chunk_reader(
                        &task.base_rel,
                        &format!("chunk:{}", task.base_uuid_hex),
                        key_ring,
                        require_encryption,
                    )?;
                    base_reader = Some(r);
                }

                // Load remaining base columns & build ColumnInputs for new base chunk!
                let mut base_inputs: Vec<ColumnInput> = Vec::with_capacity(plan.base_cols.len());
                for spec in &plan.base_cols {
                    load_col(
                        &spec.name,
                        &mut loaded_cols,
                        &mut base_reader,
                        &mut sidecar_readers,
                    )?;
                    let sliced = if keep_indices.len() == n && !had_prior_dels {
                        loaded_cols.remove(&spec.name).unwrap()
                    } else {
                        let col = loaded_cols.remove(&spec.name).unwrap();
                        slice_decoded_column(&col, &keep_indices)?
                    };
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
                    bopts.blob_ref_tables = br.blob_ref_tables.clone();
                }

                let b_written = write_chunk_to_vec(keep_indices.len() as u32, base_inputs, &bopts)?;
                let mut bytes_written = b_written.bytes.len() as u64;
                let b_dir = build_base_chunk_dir_entry(&b_written)?;
                let b_json = CrudBaseDirEntryJson::from_written(&b_dir, &b_written);
                store.put_nosync(&new_base_rel, b_written.bytes, false)?;
                written_rels.lock().unwrap().push(new_base_rel);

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
                    if !present_set.contains(&sl.layer_id) && !layer_mutated {
                        continue;
                    }
                    let mut s_inputs: Vec<ColumnInput> = Vec::with_capacity(sl.cols.len());
                    let mut sc_blob_tables: Option<BlobRefTables> = None;
                    for spec in &sl.cols {
                        load_col(
                            &spec.name,
                            &mut loaded_cols,
                            &mut base_reader,
                            &mut sidecar_readers,
                        )?;
                        if sc_blob_tables.is_none() {
                            if let Some(ColReadSource::Sidecar { rel_path, .. }) =
                                task.col_sources.get(&spec.name)
                            {
                                if let Some(sr) = sidecar_readers.get(rel_path) {
                                    if let Some(ref bt) = sr.blob_ref_tables {
                                        sc_blob_tables = Some(bt.clone());
                                    }
                                }
                            }
                        }
                        let sliced = if keep_indices.len() == n && !had_prior_dels {
                            loaded_cols.remove(&spec.name).unwrap()
                        } else {
                            let col = loaded_cols.remove(&spec.name).unwrap();
                            slice_decoded_column(&col, &keep_indices)?
                        };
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
                    sopts.blob_ref_tables = sc_blob_tables;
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
                    written_rels.lock().unwrap().push(s_rel);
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

    let view_updates: Vec<DeleteDvViewPageUpdate> = run_in_pool(plan.max_workers, || {
        affected_views
            .par_iter()
            .map(|vp| -> Ldv2Result<DeleteDvViewPageUpdate> {
                let raw = store.get(&vp.old_view_page_rel)?.data;
                let decoded = decode_ldsv_page(&raw, None)?;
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
                    let max_r = ch.bitmap.max().map(|m| m as usize + 1).unwrap_or(0);
                    let lut_len = keep_indices
                        .last()
                        .map(|&m| m as usize + 1)
                        .unwrap_or(0)
                        .max(max_r);
                    let mut lut = vec![-1i32; lut_len];
                    for (new_r, &old_r) in keep_indices.iter().enumerate() {
                        lut[old_r as usize] = new_r as i32;
                    }
                    let mut new_bm = RoaringBitmap::new();
                    let mut new_ws: Option<Vec<f32>> =
                        if has_weights { Some(Vec::new()) } else { None };
                    for (pos, old_r) in ch.bitmap.iter().enumerate() {
                        let mapped = lut.get(old_r as usize).copied().unwrap_or(-1);
                        if mapped >= 0 {
                            new_bm.insert(mapped as u32);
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
                written_rels.lock().unwrap().push(vrel);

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

    let rels = written_rels.into_inner().unwrap();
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
            if f.is_finite() && f.abs() > f32::MAX as f64 {
                return None;
            }
            (f as f32) as f64
        }
        TYPE_F16 => {
            if f.is_finite() && f.abs() > 65504.0 {
                return None;
            }
            f16_to_f32(f32_to_f16_rne(f as f32)) as f64
        }
        TYPE_BF16 => {
            if f.is_finite() && f.abs() > f32::MAX as f64 {
                return None;
            }
            bf16_to_f32(f32_to_bf16_rne(f as f32)) as f64
        }
        _ => f,
    };
    Some(if quantized == 0.0 {
        0.0f64.to_bits()
    } else {
        quantized.to_bits()
    })
}

fn scalar_to_hashable_for_type(v: &ScalarValue, logical_type_id: u16) -> Option<HashableKey> {
    let is_float_col = matches!(logical_type_id, TYPE_F16 | TYPE_BF16 | TYPE_F32 | TYPE_F64);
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
                canonical_float_bits(*x as f64, logical_type_id).map(HashableKey::F64Bits)
            } else {
                Some(HashableKey::Int(*x as i128))
            }
        }
        ScalarValue::U64(x) => {
            if is_float_col {
                canonical_float_bits(*x as f64, logical_type_id).map(HashableKey::F64Bits)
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
        ScalarValue::RawFixed(b) => Some(HashableKey::Binary(b.clone())),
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
    let mut target_map: HashMap<HashableKey, usize> =
        HashMap::with_capacity(plan.target_keys.len());
    let mut int_targets: HashMap<i128, usize> = HashMap::new();
    let mut bytes_targets: HashMap<&[u8], usize> = HashMap::new();
    for (idx, k) in plan.target_keys.iter().enumerate() {
        if let Some(hk) = scalar_to_hashable_for_type(k, key_tid) {
            if let HashableKey::Int(iv) = hk {
                int_targets.insert(iv, idx);
            }
            target_map.insert(hk, idx); // last-wins matching Python upsert semantics
        }
        match k {
            ScalarValue::Utf8(s) if key_tid == TYPE_UTF8 => {
                bytes_targets.insert(s.as_bytes(), idx);
            }
            ScalarValue::Binary(b) if key_tid == TYPE_BINARY => {
                bytes_targets.insert(b.as_slice(), idx);
            }
            _ => {}
        }
    }
    if target_map.is_empty() {
        return Ok(Vec::new());
    }

    let unique_del_rels: HashSet<String> = plan
        .chunks
        .iter()
        .filter_map(|c| c.del_page_rel.clone())
        .collect();
    let del_pages_cache = load_deletion_pages_batch(store, &unique_del_rels)?;

    let nested: Vec<Vec<KeyMatch>> = run_in_pool(plan.max_workers, || {
        plan.chunks
            .par_iter()
            .map(|task| -> Ldv2Result<Vec<KeyMatch>> {
                let n = task.num_rows as usize;
                let base_uuid = hex_to_uuid(&task.base_uuid_hex)?;
                let del_bm = task
                    .del_page_rel
                    .as_ref()
                    .and_then(|rel| del_pages_cache.get(rel))
                    .and_then(|m| m.get(&base_uuid));

                let mut base_reader: Option<ChunkReaderV2> = None;
                let mut sidecar_readers: HashMap<String, ChunkReaderV2> = HashMap::new();
                let col = read_resolved_col(
                    store,
                    &mut base_reader,
                    &task.base_rel,
                    &task.base_uuid_hex,
                    &mut sidecar_readers,
                    &task.key_source,
                    Some(&plan.key_spec),
                    n,
                    key_ring,
                    require_encryption,
                )?;

                let mut hits = Vec::new();
                let validity = col.validity.as_deref();

                // Zero-allocation fast paths for UTF8/Binary and integer key columns!
                match &col.values {
                    DecodedValues::VarLen {
                        is_utf8,
                        offsets,
                        data,
                    } if (*is_utf8 && key_tid == TYPE_UTF8)
                        || (!*is_utf8 && key_tid == TYPE_BINARY) =>
                    {
                        for i in 0..n {
                            let r = i as u32;
                            if validity.is_some_and(|v| v[i] == 0)
                                || del_bm.is_some_and(|bm| bm.contains(r))
                            {
                                continue;
                            }
                            let slice = &data[offsets[i] as usize..offsets[i + 1] as usize];
                            if let Some(&t_idx) = bytes_targets.get(slice) {
                                hits.push(KeyMatch {
                                    page_idx: task.page_idx,
                                    slot_idx: task.slot_idx,
                                    local_row: r,
                                    target_idx: t_idx,
                                });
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
                        macro_rules! scan_int_keys {
                            ($ty:ty, $w:expr) => {{
                                for i in 0..n {
                                    let r = i as u32;
                                    if validity.is_some_and(|v| v[i] == 0)
                                        || del_bm.is_some_and(|bm| bm.contains(r))
                                    {
                                        continue;
                                    }
                                    let iv = <$ty>::from_le_bytes(
                                        data[i * $w..(i + 1) * $w].try_into().unwrap(),
                                    ) as i128;
                                    if let Some(&t_idx) = int_targets.get(&iv) {
                                        hits.push(KeyMatch {
                                            page_idx: task.page_idx,
                                            slot_idx: task.slot_idx,
                                            local_row: r,
                                            target_idx: t_idx,
                                        });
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
                    _ => {}
                }

                for i in 0..n {
                    let r = i as u32;
                    if del_bm.is_some_and(|bm| bm.contains(r)) {
                        continue;
                    }
                    let sv = read_cell_as_scalar(&col, i)?;
                    if let Some(hk) = scalar_to_hashable_for_type(&sv, key_tid) {
                        if let Some(&t_idx) = target_map.get(&hk) {
                            hits.push(KeyMatch {
                                page_idx: task.page_idx,
                                slot_idx: task.slot_idx,
                                local_row: r,
                                target_idx: t_idx,
                            });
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
pub struct CompactResult {
    pub base_entries: Vec<CrudBaseDirEntryJson>,
    pub sidecar_entries_by_layer: HashMap<u32, Vec<Option<CrudSidecarDirEntryJson>>>,
    /// Per preserved view -> list of chunk selections (aligned 1:1 with `base_entries`).
    pub preserved_view_chunks: HashMap<String, Vec<Option<CompactViewChunkOut>>>,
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
    if plan.input_chunks.is_empty() {
        return Ok(CompactResult {
            base_entries: Vec::new(),
            sidecar_entries_by_layer: HashMap::new(),
            preserved_view_chunks: HashMap::new(),
            total_rows: 0,
            total_bytes_written: 0,
        });
    }

    let enc_opt: Option<(u32, [u8; 32])> = match (plan.key_id, key_ring) {
        (Some(kid), Some(kr)) if kid != 0 => Some((kid, *kr.get(kid)?)),
        _ => None,
    };
    let snap_hash16 = parse_snap_hash16(&plan.base_snap_hash_hex)?;

    // Batch-load all unique deletion pages & filter/preserved view pages up front.
    let unique_del_rels: HashSet<String> = plan
        .input_chunks
        .iter()
        .filter_map(|c| c.del_page_rel.clone())
        .collect();
    let del_cache = load_deletion_pages_batch(store, &unique_del_rels)?;

    let load_view_pages = |vspec: &CompactViewSpec| -> Ldv2Result<ViewChunkSelectionMap> {
        let rels: Vec<String> = vspec.page_rels.iter().flatten().cloned().collect();
        if rels.is_empty() {
            return Ok(HashMap::new());
        }
        let bufs = store.get_many(&rels, 32)?;
        let mut out = HashMap::new();
        for raw in bufs {
            let dec = decode_ldsv_page(&raw, None)?;
            for ch in dec.chunks {
                out.insert(ch.chunk_uuid, (ch.bitmap, ch.weights));
            }
        }
        Ok(out)
    };

    let filter_view_map = match &plan.filter_view {
        Some(fv) => Some(load_view_pages(fv)?),
        None => None,
    };
    let mut preserved_view_maps: HashMap<String, ViewChunkSelectionMap> = HashMap::new();
    for pv in &plan.preserved_views {
        preserved_view_maps.insert(pv.view_name.clone(), load_view_pages(pv)?);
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
            let rows: Vec<u32> = fbm
                .iter()
                .filter(|&r| del_bm.is_none_or(|db| !db.contains(r)))
                .collect();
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
                let rows: Vec<u32> = (0..ic.num_rows).filter(|r| !dbm.contains(*r)).collect();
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
    let mut bins: Vec<Vec<InputChunkSlice>> = Vec::new();
    let mut cur_bin: Vec<InputChunkSlice> = Vec::new();
    let mut cur_rows = 0usize;
    let mut cur_bytes = 0.0f64;

    let max_rows = plan.target_chunk_size.unwrap_or(usize::MAX);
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
            total_rows: 0,
            total_bytes_written: 0,
        });
    }

    // Phase 2: Materialize, concatenate & write every output chunk IN PARALLEL on Rayon!
    let effective_workers = ram_capped_workers(plan.max_workers, plan.target_chunk_bytes);
    let written_rels = Mutex::new(Vec::<String>::new());

    struct BinOutput {
        base_entry: CrudBaseDirEntryJson,
        sidecars: HashMap<u32, Option<CrudSidecarDirEntryJson>>,
        view_outs: HashMap<String, Option<CompactViewChunkOut>>,
        num_rows: u64,
        bytes_written: u64,
    }

    let base_col_set: HashSet<&str> = plan.base_cols.iter().map(|c| c.name.as_str()).collect();
    let mut col_to_sc_layer: HashMap<&str, u32> = HashMap::new();
    if !plan.fold_sidecars {
        for sl in &plan.sidecar_layers {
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
                let mut out_view_saw_weights: HashMap<String, bool> = HashMap::new();
                let mut base_blob_merger = BlobRefTableMerger::default();
                let mut sc_blob_mergers: HashMap<u32, BlobRefTableMerger> = HashMap::new();
                let mut out_row_offset = 0u32;

                // Collect all specs needed for this output chunk.
                let mut all_write_specs: Vec<&ColSchemaSpec> = plan.base_cols.iter().collect();
                if !plan.fold_sidecars {
                    for sl in &plan.sidecar_layers {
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

                    // Pre-open full base reader once per input slice (compact reads all base cols!).
                    let mut base_reader: Option<ChunkReaderV2> = None;
                    if !plan.base_cols.is_empty() {
                        let _ = ensure_base_reader(
                            store,
                            &mut base_reader,
                            &ic.base_rel,
                            &ic.base_uuid_hex,
                            key_ring,
                            require_encryption,
                        )?;
                    }
                    let mut sidecar_readers: HashMap<String, ChunkReaderV2> = HashMap::new();

                    for spec in &all_write_specs {
                        let src = ic
                            .col_sources
                            .get(&spec.name)
                            .unwrap_or(&ColReadSource::Default);
                        let col = read_resolved_col(
                            store,
                            &mut base_reader,
                            &ic.base_rel,
                            &ic.base_uuid_hex,
                            &mut sidecar_readers,
                            src,
                            Some(spec),
                            n_in,
                            key_ring,
                            require_encryption,
                        )?;
                        let mut part = match &phys_indices {
                            None => col,
                            Some(idxs) => slice_decoded_column(&col, idxs)?,
                        };
                        // Remap BlobRef / VideoSegment table indices into this output bin's merged BlobRefTables!
                        if matches!(
                            part.values,
                            DecodedValues::BlobRef(_) | DecodedValues::VideoSegment(_)
                        ) {
                            let src_tables: Option<&BlobRefTables> = match src {
                                ColReadSource::Sidecar { rel_path, .. } => sidecar_readers
                                    .get(rel_path)
                                    .and_then(|sr| sr.blob_ref_tables.as_ref())
                                    .or_else(|| {
                                        base_reader
                                            .as_ref()
                                            .and_then(|br| br.blob_ref_tables.as_ref())
                                    }),
                                _ => base_reader
                                    .as_ref()
                                    .and_then(|br| br.blob_ref_tables.as_ref()),
                            };
                            if base_col_set.contains(spec.name.as_str()) {
                                base_blob_merger.remap_column(&mut part, src_tables);
                            } else if let Some(&lid) = col_to_sc_layer.get(spec.name.as_str()) {
                                sc_blob_mergers
                                    .entry(lid)
                                    .or_default()
                                    .remap_column(&mut part, src_tables);
                            }
                        }
                        per_col_parts
                            .entry(spec.name.clone())
                            .or_default()
                            .push(part);
                    }

                    // Merge preserved views for this slice!
                    if !plan.preserved_views.is_empty() {
                        let in_uuid = hex_to_uuid(&ic.base_uuid_hex)?;
                        for pv in &plan.preserved_views {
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
                                if pv.has_weights && added > 0 {
                                    let ow =
                                        out_view_weights.entry(pv.view_name.clone()).or_default();
                                    if let Some(vw) = vweights {
                                        *out_view_saw_weights
                                            .entry(pv.view_name.clone())
                                            .or_insert(false) = true;
                                        if ow.len() < prev_len {
                                            ow.resize(prev_len, 1.0f32);
                                        }
                                        ow.extend_from_slice(vw);
                                    } else if *out_view_saw_weights
                                        .get(&pv.view_name)
                                        .unwrap_or(&false)
                                    {
                                        ow.resize(prev_len + added, 1.0f32);
                                    }
                                }
                            } else if let Some(ref idxs) = phys_indices {
                                if let Some(ref vw) = vweights {
                                    let ow = if pv.has_weights {
                                        *out_view_saw_weights
                                            .entry(pv.view_name.clone())
                                            .or_insert(false) = true;
                                        let wv = out_view_weights
                                            .entry(pv.view_name.clone())
                                            .or_default();
                                        if wv.len() < prev_len {
                                            wv.resize(prev_len, 1.0f32);
                                        }
                                        Some(wv)
                                    } else {
                                        None
                                    };
                                    if let Some(ow) = ow {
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
                                    if pv.has_weights
                                        && added > 0
                                        && *out_view_saw_weights
                                            .get(&pv.view_name)
                                            .unwrap_or(&false)
                                    {
                                        out_view_weights
                                            .entry(pv.view_name.clone())
                                            .or_default()
                                            .resize(prev_len + added, 1.0f32);
                                    }
                                }
                            }
                        }
                    }

                    out_row_offset += slice_len as u32;
                }

                let out_n = out_row_offset;

                // Build base ColumnInputs
                let mut base_inputs: Vec<ColumnInput> = Vec::with_capacity(plan.base_cols.len());
                for spec in &plan.base_cols {
                    let parts = per_col_parts.remove(&spec.name).ok_or_else(|| {
                        Ldv2Error::InvalidFormat(format!("missing parts for '{}'", spec.name))
                    })?;
                    let merged = concat_decoded_columns(parts)?;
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
                if !base_blob_merger.is_empty() {
                    bopts.blob_ref_tables = Some(base_blob_merger.tables);
                }

                let b_written = write_chunk_to_vec(out_n, base_inputs, &bopts)?;
                let mut bytes_written = b_written.bytes.len() as u64;
                let b_dir = build_base_chunk_dir_entry(&b_written)?;
                let b_json = CrudBaseDirEntryJson::from_written(&b_dir, &b_written);
                store.put_nosync(&new_base_rel, b_written.bytes, false)?;
                written_rels.lock().unwrap().push(new_base_rel);

                // Write non-folded sidecar layers if requested
                let mut sidecars: HashMap<u32, Option<CrudSidecarDirEntryJson>> = HashMap::new();
                if !plan.fold_sidecars {
                    for sl in &plan.sidecar_layers {
                        if sl.cols.is_empty() {
                            sidecars.insert(sl.layer_id, None);
                            continue;
                        }
                        let mut s_inputs: Vec<ColumnInput> = Vec::with_capacity(sl.cols.len());
                        for spec in &sl.cols {
                            let parts = per_col_parts.remove(&spec.name).ok_or_else(|| {
                                Ldv2Error::InvalidFormat(format!(
                                    "missing sidecar parts for '{}'",
                                    spec.name
                                ))
                            })?;
                            let merged = concat_decoded_columns(parts)?;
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
                        if let Some(m) = sc_blob_mergers.remove(&sl.layer_id) {
                            if !m.is_empty() {
                                sopts.blob_ref_tables = Some(m.tables);
                            }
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
                        written_rels.lock().unwrap().push(s_rel);
                        sidecars.insert(sl.layer_id, Some(s_json));
                    }
                }

                let mut view_outs: HashMap<String, Option<CompactViewChunkOut>> = HashMap::new();
                for pv in &plan.preserved_views {
                    let rows = out_view_rows.remove(&pv.view_name).unwrap_or_default();
                    if rows.is_empty() {
                        view_outs.insert(pv.view_name.clone(), None);
                    } else {
                        let weights = if pv.has_weights
                            && *out_view_saw_weights.get(&pv.view_name).unwrap_or(&false)
                        {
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
                    num_rows: out_n as u64,
                    bytes_written,
                })
            })
            .collect::<Ldv2Result<Vec<_>>>()
    })??;

    // Phase 3: Single batched durability barrier!
    let rels = written_rels.into_inner().unwrap();
    store.sync_local_paths(&rels)?;

    let mut base_entries = Vec::with_capacity(bin_outputs.len());
    let mut sidecar_entries_by_layer: HashMap<u32, Vec<Option<CrudSidecarDirEntryJson>>> =
        HashMap::new();
    for sl in &plan.sidecar_layers {
        sidecar_entries_by_layer.insert(sl.layer_id, Vec::with_capacity(bin_outputs.len()));
    }
    let mut preserved_view_chunks: HashMap<String, Vec<Option<CompactViewChunkOut>>> =
        HashMap::new();
    for pv in &plan.preserved_views {
        preserved_view_chunks.insert(pv.view_name.clone(), Vec::with_capacity(bin_outputs.len()));
    }

    let mut total_rows = 0u64;
    let mut total_bytes_written = 0u64;
    for mut bo in bin_outputs {
        total_rows += bo.num_rows;
        total_bytes_written += bo.bytes_written;
        base_entries.push(bo.base_entry);
        for sl in &plan.sidecar_layers {
            sidecar_entries_by_layer
                .get_mut(&sl.layer_id)
                .unwrap()
                .push(bo.sidecars.remove(&sl.layer_id).unwrap_or(None));
        }
        for pv in &plan.preserved_views {
            preserved_view_chunks
                .get_mut(&pv.view_name)
                .unwrap()
                .push(bo.view_outs.remove(&pv.view_name).unwrap_or(None));
        }
    }

    Ok(CompactResult {
        base_entries,
        sidecar_entries_by_layer,
        preserved_view_chunks,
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
                    del_page_rel: None,
                    col_sources: col_sources.clone(),
                    targets: vec![OverlayTargetCol {
                        spec: label_spec.clone(),
                        existing_overlay_rel: None,
                        existing_overlay_flid: None,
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
}
