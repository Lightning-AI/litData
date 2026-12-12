//! Component #2A: GIL-Free Online Sequence Packer (`RustSequencePacker`)
//!
//! Bit-for-bit compatible with `litdata.pipeline.packing.PackOp` (`flat=True`) and
//! `litdata.pipeline.packing.SequencePacker`:
//! - Strategies: `"wrap"`, `"first_fit"`, `"best_fit"`
//! - Homogeneity: `"none"` (domain = None) | `"full"` (domain = Some(source_id))
//! - Optional `eos_token_id` appending, `pad_token_id`, `num_bins`, `drop_remainder`, `truncate_long`
//! - Multi-lane state (`lane_id -> domain -> Vec<OpenBin>`)
//! - Full checkpoint serialization (`to_state` / `from_state`) cross-compatible with Python
//! - Single-doc `push` AND GIL-free high-throughput `push_batch` emitting contiguous `int64` arrays

use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    Wrap,
    FirstFit,
    BestFit,
}

impl Strategy {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "wrap" => Ok(Self::Wrap),
            "first_fit" => Ok(Self::FirstFit),
            "best_fit" => Ok(Self::BestFit),
            _ => Err(format!(
                "strategy must be 'wrap', 'first_fit', or 'best_fit'; got {s:?}"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Homogeneity {
    None,
    Full,
}

impl Homogeneity {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "none" => Ok(Self::None),
            "full" => Ok(Self::Full),
            _ => Err(format!("homogeneity must be 'none' or 'full'; got {s:?}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackSegment {
    pub tokens: Vec<i64>,
    pub source_id: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenBin {
    pub segments: Vec<PackSegment>,
    pub length: usize,
    pub last_tag: u64,
}

impl OpenBin {
    fn new() -> Self {
        Self {
            segments: Vec::new(),
            length: 0,
            last_tag: 0,
        }
    }

    #[inline]
    fn add(&mut self, tokens: Vec<i64>, source_id: i64, tag: u64) {
        self.length += tokens.len();
        self.segments.push(PackSegment { tokens, source_id });
        self.last_tag = tag;
    }
}

/// One finalized packed sequence matching `PackOp` (`flat=True`) + `SequencePacker`.
#[derive(Clone, Debug)]
pub struct PackedSequence {
    pub input_ids: Vec<i64>,
    pub position_ids: Vec<i64>,
    pub cu_seqlens: Vec<i32>,
    pub attention_mask: Vec<u8>, // 0 or 1 (maps directly to np.bool_)
    pub source_ids: Vec<i64>,    // -1 on padding
    pub num_docs: usize,
    pub component_weights: Vec<(i64, f64)>,
    pub last_tag: u64,
    pub lane_id: i64,
}

/// Contiguous batch of finalized packed sequences emitted by `push_batch`.
#[derive(Clone, Debug, Default)]
pub struct PackedBatch {
    pub num_emitted: usize,
    pub seq_len: usize,
    pub input_ids: Vec<i64>,       // len = num_emitted * seq_len
    pub position_ids: Vec<i64>,    // len = num_emitted * seq_len
    pub attention_mask: Vec<u8>,   // len = num_emitted * seq_len
    pub source_ids: Vec<i64>,      // len = num_emitted * seq_len
    pub cu_seqlens: Vec<i32>,      // concatenated cu_seqlens across emitted seqs
    pub cu_seqlens_lens: Vec<u32>, // length of each sequence's cu_seqlens (= num_docs + 1)
    pub num_docs: Vec<usize>,
    pub component_weights: Vec<Vec<(i64, f64)>>,
    pub last_tags: Vec<u64>,
    pub lane_ids: Vec<i64>,
}

#[derive(Clone, Copy, Debug)]
struct SliceSeg {
    /// 0 = slice in `tokens_concat`, 1 = slice in `carry_tokens`.
    buf_kind: u8,
    start: usize,
    tok_len: usize,
    append_eos: bool,
    source_id: i64,
}

impl SliceSeg {
    #[inline]
    fn total_len(&self) -> usize {
        self.tok_len + usize::from(self.append_eos)
    }
}

#[derive(Clone, Debug)]
struct SliceBin {
    segments: Vec<SliceSeg>,
    length: usize,
    last_tag: u64,
    lane_id: i64,
}

impl SliceBin {
    #[inline]
    fn new(lane_id: i64) -> Self {
        Self {
            segments: Vec::with_capacity(8),
            length: 0,
            last_tag: 0,
            lane_id,
        }
    }

    #[inline]
    fn add(&mut self, seg: SliceSeg, tag: u64) {
        self.length += seg.total_len();
        self.segments.push(seg);
        self.last_tag = tag;
    }
}

/// Phase-1 packing plan produced with zero per-document token copies.
pub struct BatchPlan {
    pub num_emitted: usize,
    pub seq_len: usize,
    pub pad_token_id: i64,
    pub eos_token_id: Option<i64>,
    carry_tokens: Vec<i64>,
    emitted: Vec<SliceBin>,
    cu_offsets: Vec<usize>,
    pub total_cu_elems: usize,
    pub cu_seqlens_lens: Vec<u32>,
    pub num_docs: Vec<usize>,
    pub component_weights: Vec<Vec<(i64, f64)>>,
    pub last_tags: Vec<u64>,
    pub lane_ids: Vec<i64>,
}

#[inline]
fn write_i64_slice_raw(dst: *mut u8, offset_elems: usize, src: &[i64]) {
    if src.is_empty() {
        return;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(
            src.as_ptr() as *const u8,
            dst.add(offset_elems * 8),
            src.len() * 8,
        );
    }
}

#[inline]
fn fill_i64_raw(dst: *mut u8, offset_elems: usize, count: usize, val: i64) {
    if count == 0 {
        return;
    }
    let bytes = val.to_ne_bytes();
    unsafe {
        let mut p = dst.add(offset_elems * 8);
        if (p as usize).is_multiple_of(std::mem::align_of::<i64>()) {
            std::slice::from_raw_parts_mut(p as *mut i64, count).fill(val);
        } else {
            for _ in 0..count {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, 8);
                p = p.add(8);
            }
        }
    }
}

#[inline]
fn write_i32_raw(dst: *mut u8, offset_elems: usize, val: i32) {
    let bytes = val.to_ne_bytes();
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(offset_elems * 4), 4);
    }
}

impl BatchPlan {
    /// Materialize all planned bins directly into caller-owned contiguous output byte buffers.
    ///
    /// # Safety
    /// Caller must ensure each pointer is valid and writable for:
    /// - `in_ptr`, `pos_ptr`, `sid_ptr`: `num_emitted * seq_len * 8` bytes
    /// - `mask_ptr`: `num_emitted * seq_len` bytes
    /// - `cu_ptr`: `total_cu_elems * 4` bytes
    ///
    /// None of the 5 output regions may overlap with each other or with `tokens_concat`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn materialize_into_raw(
        &self,
        tokens_concat: &[i64],
        in_ptr: *mut u8,
        pos_ptr: *mut u8,
        mask_ptr: *mut u8,
        sid_ptr: *mut u8,
        cu_ptr: *mut u8,
    ) {
        let n = self.num_emitted;
        if n == 0 {
            return;
        }
        let seq_len = self.seq_len;
        let pad_token_id = self.pad_token_id;
        let eos_tok = self.eos_token_id.unwrap_or(0);
        let pos_ramp: Vec<i64> = (0..seq_len as i64).collect();
        let carry = &self.carry_tokens;

        let in_addr = in_ptr as usize;
        let pos_addr = pos_ptr as usize;
        let mask_addr = mask_ptr as usize;
        let sid_addr = sid_ptr as usize;
        let cu_addr = cu_ptr as usize;

        let write_bin = |idx: usize| {
            let bin = &self.emitted[idx];
            assert!(
                bin.length <= seq_len,
                "planned bin length {} exceeds seq_len {}",
                bin.length,
                seq_len
            );
            let base = idx * seq_len;
            let cu_base = self.cu_offsets[idx];
            let in_p = in_addr as *mut u8;
            let pos_p = pos_addr as *mut u8;
            let mask_p = mask_addr as *mut u8;
            let sid_p = sid_addr as *mut u8;
            let cu_p = cu_addr as *mut u8;

            write_i32_raw(cu_p, cu_base, 0);
            let mut offset = 0usize;
            for (s_idx, seg) in bin.segments.iter().enumerate() {
                let seg_len = seg.total_len();
                assert!(
                    offset + seg_len <= seq_len,
                    "segment write exceeds seq_len {seq_len}"
                );
                let dst_start = base + offset;
                if seg.tok_len > 0 {
                    let src_slice = if seg.buf_kind == 0 {
                        &tokens_concat[seg.start..seg.start + seg.tok_len]
                    } else {
                        &carry[seg.start..seg.start + seg.tok_len]
                    };
                    write_i64_slice_raw(in_p, dst_start, src_slice);
                }
                if seg.append_eos {
                    fill_i64_raw(in_p, dst_start + seg.tok_len, 1, eos_tok);
                }
                write_i64_slice_raw(pos_p, dst_start, &pos_ramp[..seg_len]);
                unsafe {
                    std::ptr::write_bytes(mask_p.add(dst_start), 1u8, seg_len);
                }
                fill_i64_raw(sid_p, dst_start, seg_len, seg.source_id);
                offset += seg_len;
                write_i32_raw(cu_p, cu_base + s_idx + 1, offset as i32);
            }
            if offset < seq_len {
                let rem = seq_len - offset;
                let dst_pad = base + offset;
                fill_i64_raw(in_p, dst_pad, rem, pad_token_id);
                fill_i64_raw(pos_p, dst_pad, rem, 0);
                unsafe {
                    std::ptr::write_bytes(mask_p.add(dst_pad), 0u8, rem);
                }
                fill_i64_raw(sid_p, dst_pad, rem, -1);
            }
        };

        if n >= 128 {
            // Coarse chunks keep Rayon overhead minimal while saturating DDR5 bandwidth.
            crate::ldv2::ldv2_rayon_pool().install(|| {
                (0..n).into_par_iter().with_min_len(64).for_each(write_bin);
            });
        } else {
            for idx in 0..n {
                write_bin(idx);
            }
        }
    }
}

/// Core pure-Rust sequence packer engine (no Python dependency, `Send`).
#[derive(Clone, Debug)]
pub struct SequencePackerCore {
    pub seq_len: usize,
    pub strategy: Strategy,
    pub pad_token_id: i64,
    pub eos_token_id: Option<i64>,
    pub num_bins: usize,
    pub drop_remainder: bool,
    pub truncate_long: bool,
    pub homogeneity: Homogeneity,
    // lane_id -> (domain: Option<i64> -> Vec<OpenBin>)
    bins: HashMap<i64, BTreeMap<Option<i64>, Vec<OpenBin>>>,
}

impl SequencePackerCore {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        seq_len: usize,
        strategy: Strategy,
        pad_token_id: i64,
        eos_token_id: Option<i64>,
        num_bins: usize,
        drop_remainder: bool,
        truncate_long: bool,
        homogeneity: Homogeneity,
    ) -> Result<Self, String> {
        if seq_len < 1 {
            return Err(format!("seq_len must be >= 1, got {seq_len}"));
        }
        if seq_len > i32::MAX as usize {
            return Err(format!("seq_len must be <= i32::MAX, got {seq_len}"));
        }
        if num_bins < 1 {
            return Err(format!("num_bins must be >= 1, got {num_bins}"));
        }
        Ok(Self {
            seq_len,
            strategy,
            pad_token_id,
            eos_token_id,
            num_bins,
            drop_remainder,
            truncate_long,
            homogeneity,
            bins: HashMap::new(),
        })
    }

    #[inline]
    fn domain_key(&self, source_id: i64) -> Option<i64> {
        match self.homogeneity {
            Homogeneity::Full => Some(source_id),
            Homogeneity::None => None,
        }
    }

    /// Push a single document and collect emitted `OpenBin`s via a callback closure.
    fn push_raw_with_sink<F>(
        &mut self,
        lane_id: i64,
        raw_tokens: &[i64],
        source_id: i64,
        tag: u64,
        mut emit: F,
    ) where
        F: FnMut(&OpenBin, i64),
    {
        if raw_tokens.is_empty() {
            return;
        }

        // Optional EOS suffix (only when eos_token_id is configured)
        let owned_with_eos: Vec<i64>;
        let tokens: &[i64] = if let Some(eos) = self.eos_token_id {
            owned_with_eos = {
                let mut v = Vec::with_capacity(raw_tokens.len() + 1);
                v.extend_from_slice(raw_tokens);
                v.push(eos);
                v
            };
            &owned_with_eos
        } else {
            raw_tokens
        };

        let domain = self.domain_key(source_id);
        match self.strategy {
            Strategy::Wrap => {
                let domain_bins = self
                    .bins
                    .entry(lane_id)
                    .or_default()
                    .entry(domain)
                    .or_default();
                if domain_bins.is_empty() {
                    domain_bins.push(OpenBin::new());
                }

                let mut pos = 0usize;
                let n = tokens.len();
                while pos < n {
                    let cur = &mut domain_bins[0];
                    let space = self.seq_len - cur.length;
                    let take = space.min(n - pos);
                    cur.add(tokens[pos..pos + take].to_vec(), source_id, tag);
                    pos += take;
                    if cur.length >= self.seq_len {
                        let finished = std::mem::replace(cur, OpenBin::new());
                        emit(&finished, lane_id);
                    }
                }
                if domain_bins[0].length == 0 {
                    domain_bins.clear();
                }
            }
            Strategy::FirstFit | Strategy::BestFit => {
                let mut slice = tokens;
                if slice.len() > self.seq_len {
                    if !self.truncate_long {
                        return;
                    }
                    slice = &slice[..self.seq_len];
                }
                let n = slice.len();
                let bins = self
                    .bins
                    .entry(lane_id)
                    .or_default()
                    .entry(domain)
                    .or_default();

                let target_idx: Option<usize> = match self.strategy {
                    Strategy::FirstFit => bins.iter().position(|b| b.length + n <= self.seq_len),
                    Strategy::BestFit => {
                        let mut best_rem = self.seq_len + 1;
                        let mut best_idx = None;
                        for (idx, b) in bins.iter().enumerate() {
                            if b.length + n <= self.seq_len {
                                let rem = self.seq_len - (b.length + n);
                                if rem < best_rem {
                                    best_rem = rem;
                                    best_idx = Some(idx);
                                }
                            }
                        }
                        best_idx
                    }
                    Strategy::Wrap => unreachable!(),
                };

                if let Some(idx) = target_idx {
                    bins[idx].add(slice.to_vec(), source_id, tag);
                    if bins[idx].length == self.seq_len {
                        let finished = bins.remove(idx);
                        emit(&finished, lane_id);
                    }
                    return;
                }

                // Evict fullest bin (tie-break: earliest bin index, matching `(bins[i].length, -i)`).
                if bins.len() >= self.num_bins {
                    let mut evict_idx = 0usize;
                    let mut best_len = bins[0].length;
                    for (i, b) in bins.iter().enumerate().skip(1) {
                        if b.length > best_len {
                            best_len = b.length;
                            evict_idx = i;
                        }
                    }
                    let evicted = bins.remove(evict_idx);
                    emit(&evicted, lane_id);
                }

                let mut new_bin = OpenBin::new();
                new_bin.add(slice.to_vec(), source_id, tag);
                if new_bin.length == self.seq_len {
                    emit(&new_bin, lane_id);
                } else {
                    bins.push(new_bin);
                }
            }
        }
    }

    pub fn push(
        &mut self,
        lane_id: i64,
        tokens: &[i64],
        source_id: i64,
        tag: u64,
    ) -> Vec<PackedSequence> {
        let mut emitted = Vec::new();
        let seq_len = self.seq_len;
        let pad_token_id = self.pad_token_id;
        let mut finalized_bins = Vec::new();
        self.push_raw_with_sink(lane_id, tokens, source_id, tag, |b, lid| {
            finalized_bins.push((b.clone(), lid));
        });
        for (b, lid) in finalized_bins {
            emitted.push(finalize_bin_standalone(&b, lid, seq_len, pad_token_id));
        }
        emitted
    }

    /// Phase-1 zero-copy batch packing plan (runs completely GIL-free with zero per-doc allocations).
    pub fn plan_batch(
        &mut self,
        tokens_concat: &[i64],
        doc_offsets: &[usize],
        source_ids: Option<&[i64]>,
        lane_ids: Option<&[i64]>,
        tags: Option<&[u64]>,
    ) -> Result<BatchPlan, String> {
        let seq_len = self.seq_len;
        let pad_token_id = self.pad_token_id;
        let eos_token_id = self.eos_token_id;
        let has_eos = eos_token_id.is_some();

        if doc_offsets.len() <= 1 {
            if let Some(&o0) = doc_offsets.first() {
                if o0 > tokens_concat.len() {
                    return Err(format!(
                        "doc_offsets[0] ({o0}) exceeds tokens_concat len {}",
                        tokens_concat.len()
                    ));
                }
            }
            if let Some(sids) = source_ids {
                if !sids.is_empty() {
                    return Err(format!(
                        "source_ids length ({}) != num_docs (0)",
                        sids.len()
                    ));
                }
            }
            if let Some(lids) = lane_ids {
                if !lids.is_empty() {
                    return Err(format!("lane_ids length ({}) != num_docs (0)", lids.len()));
                }
            }
            if let Some(t) = tags {
                if !t.is_empty() {
                    return Err(format!("tags length ({}) != num_docs (0)", t.len()));
                }
            }
            return Ok(BatchPlan {
                num_emitted: 0,
                seq_len,
                pad_token_id,
                eos_token_id,
                carry_tokens: Vec::new(),
                emitted: Vec::new(),
                cu_offsets: Vec::new(),
                total_cu_elems: 0,
                cu_seqlens_lens: Vec::new(),
                num_docs: Vec::new(),
                component_weights: Vec::new(),
                last_tags: Vec::new(),
                lane_ids: Vec::new(),
            });
        }

        let num_docs = doc_offsets.len() - 1;
        if let Some(sids) = source_ids {
            if sids.len() != num_docs {
                return Err(format!(
                    "source_ids length ({}) != num_docs ({num_docs})",
                    sids.len()
                ));
            }
        }
        if let Some(lids) = lane_ids {
            if lids.len() != num_docs {
                return Err(format!(
                    "lane_ids length ({}) != num_docs ({num_docs})",
                    lids.len()
                ));
            }
        }
        if let Some(t) = tags {
            if t.len() != num_docs {
                return Err(format!(
                    "tags length ({}) != num_docs ({num_docs})",
                    t.len()
                ));
            }
        }
        for w in doc_offsets.windows(2) {
            if w[0] > w[1] || w[1] > tokens_concat.len() {
                return Err(format!(
                    "invalid doc_offsets slice [{}..{}] for tokens_concat len {}",
                    w[0],
                    w[1],
                    tokens_concat.len()
                ));
            }
        }

        // Convert any pre-existing open bins into lightweight `SliceBin`s referencing `carry_tokens`.
        let mut carry_tokens: Vec<i64> = Vec::new();
        let mut temp_bins: HashMap<i64, BTreeMap<Option<i64>, Vec<SliceBin>>> = HashMap::new();
        for (lid, dmap) in self.bins.drain() {
            let out_dmap = temp_bins.entry(lid).or_default();
            for (dom, obins) in dmap {
                let mut sbins = Vec::with_capacity(obins.len());
                for ob in obins {
                    let mut sb = SliceBin {
                        segments: Vec::with_capacity(ob.segments.len()),
                        length: ob.length,
                        last_tag: ob.last_tag,
                        lane_id: lid,
                    };
                    for seg in ob.segments {
                        let start = carry_tokens.len();
                        let tok_len = seg.tokens.len();
                        carry_tokens.extend_from_slice(&seg.tokens);
                        sb.segments.push(SliceSeg {
                            buf_kind: 1,
                            start,
                            tok_len,
                            append_eos: false,
                            source_id: seg.source_id,
                        });
                    }
                    sbins.push(sb);
                }
                out_dmap.insert(dom, sbins);
            }
        }

        let est_seqs = tokens_concat.len() / seq_len + 16;
        let mut emitted: Vec<SliceBin> = Vec::with_capacity(est_seqs);
        let strategy = self.strategy;
        let num_bins_cap = self.num_bins;
        let truncate_long = self.truncate_long;
        let homogeneity = self.homogeneity;

        for i in 0..num_docs {
            let raw_start = doc_offsets[i];
            let raw_end = doc_offsets[i + 1];
            let raw_len = raw_end - raw_start;
            if raw_len == 0 {
                continue;
            }
            let sid = source_ids.map_or(0, |s| s[i]);
            let lid = lane_ids.map_or(0, |l| l[i]);
            let tag = tags.map_or(i as u64, |t| t[i]);
            let domain = match homogeneity {
                Homogeneity::Full => Some(sid),
                Homogeneity::None => None,
            };
            let logical_len = raw_len + usize::from(has_eos);

            match strategy {
                Strategy::Wrap => {
                    let domain_bins = temp_bins.entry(lid).or_default().entry(domain).or_default();
                    if domain_bins.is_empty() {
                        domain_bins.push(SliceBin::new(lid));
                    }
                    let mut pos = 0usize;
                    while pos < logical_len {
                        let cur = &mut domain_bins[0];
                        let space = seq_len - cur.length;
                        let take = space.min(logical_len - pos);
                        let end_pos = pos + take;
                        let seg_append_eos = has_eos && end_pos == logical_len;
                        let seg_tok_len = take - usize::from(seg_append_eos);
                        let seg_start = raw_start + pos.min(raw_len);
                        cur.add(
                            SliceSeg {
                                buf_kind: 0,
                                start: seg_start,
                                tok_len: seg_tok_len,
                                append_eos: seg_append_eos,
                                source_id: sid,
                            },
                            tag,
                        );
                        pos = end_pos;
                        if cur.length >= seq_len {
                            let finished = std::mem::replace(cur, SliceBin::new(lid));
                            emitted.push(finished);
                        }
                    }
                    if domain_bins[0].length == 0 {
                        domain_bins.clear();
                    }
                }
                Strategy::FirstFit | Strategy::BestFit => {
                    let mut eff_len = logical_len;
                    if eff_len > seq_len {
                        if !truncate_long {
                            continue;
                        }
                        eff_len = seq_len;
                    }
                    let seg_append_eos = has_eos && eff_len == logical_len;
                    let seg_tok_len = eff_len - usize::from(seg_append_eos);
                    let seg = SliceSeg {
                        buf_kind: 0,
                        start: raw_start,
                        tok_len: seg_tok_len,
                        append_eos: seg_append_eos,
                        source_id: sid,
                    };

                    let bins = temp_bins.entry(lid).or_default().entry(domain).or_default();
                    let target_idx: Option<usize> = match strategy {
                        Strategy::FirstFit => {
                            bins.iter().position(|b| b.length + eff_len <= seq_len)
                        }
                        Strategy::BestFit => {
                            let mut best_rem = seq_len + 1;
                            let mut best_idx = None;
                            for (idx, b) in bins.iter().enumerate() {
                                if b.length + eff_len <= seq_len {
                                    let rem = seq_len - (b.length + eff_len);
                                    if rem < best_rem {
                                        best_rem = rem;
                                        best_idx = Some(idx);
                                    }
                                }
                            }
                            best_idx
                        }
                        Strategy::Wrap => unreachable!(),
                    };

                    if let Some(idx) = target_idx {
                        bins[idx].add(seg, tag);
                        if bins[idx].length == seq_len {
                            let finished = bins.remove(idx);
                            emitted.push(finished);
                        }
                        continue;
                    }

                    if bins.len() >= num_bins_cap {
                        let mut evict_idx = 0usize;
                        let mut best_len = bins[0].length;
                        for (idx, b) in bins.iter().enumerate().skip(1) {
                            if b.length > best_len {
                                best_len = b.length;
                                evict_idx = idx;
                            }
                        }
                        let evicted = bins.remove(evict_idx);
                        emitted.push(evicted);
                    }

                    let mut new_bin = SliceBin::new(lid);
                    new_bin.add(seg, tag);
                    if new_bin.length == seq_len {
                        emitted.push(new_bin);
                    } else {
                        bins.push(new_bin);
                    }
                }
            }
        }

        // Persist the small number of remaining open bins back into `self.bins`.
        let eos_val = eos_token_id.unwrap_or(0);
        for (lid, dmap) in temp_bins {
            let out_dmap = self.bins.entry(lid).or_default();
            for (dom, sbins) in dmap {
                if sbins.is_empty() {
                    continue;
                }
                let mut obins = Vec::with_capacity(sbins.len());
                for sb in sbins {
                    let mut ob = OpenBin {
                        segments: Vec::with_capacity(sb.segments.len()),
                        length: sb.length,
                        last_tag: sb.last_tag,
                    };
                    for seg in sb.segments {
                        let mut v = Vec::with_capacity(seg.total_len());
                        if seg.tok_len > 0 {
                            if seg.buf_kind == 0 {
                                v.extend_from_slice(
                                    &tokens_concat[seg.start..seg.start + seg.tok_len],
                                );
                            } else {
                                v.extend_from_slice(
                                    &carry_tokens[seg.start..seg.start + seg.tok_len],
                                );
                            }
                        }
                        if seg.append_eos {
                            v.push(eos_val);
                        }
                        ob.segments.push(PackSegment {
                            tokens: v,
                            source_id: seg.source_id,
                        });
                    }
                    obins.push(ob);
                }
                out_dmap.insert(dom, obins);
            }
        }

        // Compute compact metadata and prefix offsets for `cu_seqlens`.
        let num_emitted = emitted.len();
        let mut cu_offsets = Vec::with_capacity(num_emitted);
        let mut cu_seqlens_lens = Vec::with_capacity(num_emitted);
        let mut num_docs_out = Vec::with_capacity(num_emitted);
        let mut component_weights = Vec::with_capacity(num_emitted);
        let mut last_tags = Vec::with_capacity(num_emitted);
        let mut lane_ids_out = Vec::with_capacity(num_emitted);
        let mut total_cu_elems = 0usize;

        for bin in &emitted {
            let nseg = bin.segments.len();
            let cu_len = nseg + 1;
            cu_offsets.push(total_cu_elems);
            total_cu_elems = total_cu_elems
                .checked_add(cu_len)
                .ok_or_else(|| "cu_seqlens element count overflow".to_string())?;
            cu_seqlens_lens.push(cu_len as u32);
            num_docs_out.push(nseg);
            last_tags.push(bin.last_tag);
            lane_ids_out.push(bin.lane_id);

            let mut w: Vec<(i64, f64)> = Vec::with_capacity(4);
            for seg in &bin.segments {
                let sl = seg.total_len() as f64;
                if let Some(entry) = w.iter_mut().find(|(k, _)| *k == seg.source_id) {
                    entry.1 += sl;
                } else {
                    w.push((seg.source_id, sl));
                }
            }
            if w.len() > 1 {
                w.sort_unstable_by_key(|&(k, _)| k);
            }
            component_weights.push(w);
        }

        Ok(BatchPlan {
            num_emitted,
            seq_len,
            pad_token_id,
            eos_token_id,
            carry_tokens,
            emitted,
            cu_offsets,
            total_cu_elems,
            cu_seqlens_lens,
            num_docs: num_docs_out,
            component_weights,
            last_tags,
            lane_ids: lane_ids_out,
        })
    }

    /// High-throughput contiguous batch push (runs completely GIL-free).
    pub fn push_batch(
        &mut self,
        tokens_concat: &[i64],
        doc_offsets: &[usize],
        source_ids: Option<&[i64]>,
        lane_ids: Option<&[i64]>,
        tags: Option<&[u64]>,
    ) -> Result<PackedBatch, String> {
        let plan = self.plan_batch(tokens_concat, doc_offsets, source_ids, lane_ids, tags)?;
        let total_tok = plan
            .num_emitted
            .checked_mul(plan.seq_len)
            .ok_or_else(|| "packed batch token count overflow".to_string())?;
        let mut input_ids = vec![0i64; total_tok];
        let mut position_ids = vec![0i64; total_tok];
        let mut attention_mask = vec![0u8; total_tok];
        let mut source_ids_out = vec![0i64; total_tok];
        let mut cu_seqlens = vec![0i32; plan.total_cu_elems];
        unsafe {
            plan.materialize_into_raw(
                tokens_concat,
                input_ids.as_mut_ptr() as *mut u8,
                position_ids.as_mut_ptr() as *mut u8,
                attention_mask.as_mut_ptr(),
                source_ids_out.as_mut_ptr() as *mut u8,
                cu_seqlens.as_mut_ptr() as *mut u8,
            );
        }
        Ok(PackedBatch {
            num_emitted: plan.num_emitted,
            seq_len: plan.seq_len,
            input_ids,
            position_ids,
            attention_mask,
            source_ids: source_ids_out,
            cu_seqlens,
            cu_seqlens_lens: plan.cu_seqlens_lens,
            num_docs: plan.num_docs,
            component_weights: plan.component_weights,
            last_tags: plan.last_tags,
            lane_ids: plan.lane_ids,
        })
    }

    pub fn flush_lane(&mut self, lane_id: i64, is_lane_end: bool) -> Vec<PackedSequence> {
        let Some(domain_map) = self.bins.get_mut(&lane_id) else {
            return Vec::new();
        };
        let mut emitted = Vec::new();
        let seq_len = self.seq_len;
        let pad_token_id = self.pad_token_id;
        let drop_remainder = self.drop_remainder;
        let strategy = self.strategy;

        // Exact PackOp key order: None -> -1, Some(x) -> x (matches Python `sorted(..., key=...)`).
        let mut keys: Vec<Option<i64>> = domain_map.keys().copied().collect();
        keys.sort_by_key(|k| k.unwrap_or(-1));

        for domain in keys {
            if let Some(bins) = domain_map.get_mut(&domain) {
                let mut kept: Vec<OpenBin> = Vec::new();
                for b in bins.drain(..) {
                    if b.length == 0 {
                        continue;
                    }
                    if drop_remainder && b.length < seq_len {
                        if !is_lane_end && strategy == Strategy::Wrap {
                            kept.push(b);
                        }
                        continue;
                    }
                    emitted.push(finalize_bin_standalone(&b, lane_id, seq_len, pad_token_id));
                }
                if !kept.is_empty() {
                    bins.extend(kept);
                }
            }
        }
        if is_lane_end {
            domain_map.clear();
        }
        emitted
    }

    pub fn lane_bins(&self, lane_id: i64) -> Option<&BTreeMap<Option<i64>, Vec<OpenBin>>> {
        self.bins.get(&lane_id)
    }

    /// Validate and restore lane open bins. Rejects any bin whose total token length is `>= seq_len`
    /// so corrupt or mismatched checkpoints can never trigger underflow or OOB output writes.
    pub fn restore_lane_bins(
        &mut self,
        lane_id: i64,
        map: BTreeMap<Option<i64>, Vec<OpenBin>>,
    ) -> Result<(), String> {
        let mut validated: BTreeMap<Option<i64>, Vec<OpenBin>> = BTreeMap::new();
        for (domain, bins) in map {
            let mut clean_bins = Vec::with_capacity(bins.len());
            for bin in bins {
                let mut computed_len = 0usize;
                for seg in &bin.segments {
                    computed_len = computed_len
                        .checked_add(seg.tokens.len())
                        .ok_or_else(|| "restored bin token length overflow".to_string())?;
                }
                if computed_len == 0 {
                    continue;
                }
                if computed_len >= self.seq_len {
                    return Err(format!(
                        "restored open bin length ({computed_len}) must be < seq_len ({})",
                        self.seq_len
                    ));
                }
                clean_bins.push(OpenBin {
                    segments: bin.segments,
                    length: computed_len,
                    last_tag: bin.last_tag,
                });
            }
            if !clean_bins.is_empty() {
                validated.insert(domain, clean_bins);
            }
        }
        self.bins.insert(lane_id, validated);
        Ok(())
    }

    pub fn clear(&mut self) {
        self.bins.clear();
    }
}

fn finalize_bin_standalone(
    b: &OpenBin,
    lane_id: i64,
    seq_len: usize,
    pad_token_id: i64,
) -> PackedSequence {
    assert!(
        b.length <= seq_len,
        "bin length {} exceeds seq_len {}",
        b.length,
        seq_len
    );
    let mut input_ids = vec![pad_token_id; seq_len];
    let mut position_ids = vec![0i64; seq_len];
    let mut attention_mask = vec![0u8; seq_len];
    let mut source_ids = vec![-1i64; seq_len];
    let mut cu_seqlens = Vec::with_capacity(b.segments.len() + 1);
    cu_seqlens.push(0i32);

    let mut weights: BTreeMap<i64, f64> = BTreeMap::new();
    let mut offset = 0usize;
    for seg in &b.segments {
        let seg_len = seg.tokens.len();
        *weights.entry(seg.source_id).or_insert(0.0) += seg_len as f64;
        input_ids[offset..offset + seg_len].copy_from_slice(&seg.tokens);
        for j in 0..seg_len {
            position_ids[offset + j] = j as i64;
        }
        attention_mask[offset..offset + seg_len].fill(1);
        source_ids[offset..offset + seg_len].fill(seg.source_id);
        offset += seg_len;
        cu_seqlens.push(offset as i32);
    }

    PackedSequence {
        input_ids,
        position_ids,
        cu_seqlens,
        attention_mask,
        source_ids,
        num_docs: b.segments.len(),
        component_weights: weights.into_iter().collect(),
        last_tag: b.last_tag,
        lane_id,
    }
}

// ============================================================================
// Python bindings
// ============================================================================
#[cfg(feature = "python")]
pub mod py_bindings {
    use super::*;
    use crate::pybuf::{BufferIntKind, ReadOnlyPyBuf, WritablePyBuf};
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyByteArray, PyDict, PyList};
    use std::sync::Mutex;

    fn alloc_bytearray<'py>(py: Python<'py>, len: usize) -> PyResult<Bound<'py, PyByteArray>> {
        if len == 0 {
            return Ok(PyByteArray::new(py, &[]));
        }
        PyByteArray::new_with(py, len, |_buf| Ok(()))
    }

    fn i64_slice_to_bytearray<'py>(py: Python<'py>, data: &[i64]) -> Bound<'py, PyByteArray> {
        if data.is_empty() {
            return PyByteArray::new(py, &[]);
        }
        let raw = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8) };
        PyByteArray::new(py, raw)
    }

    fn i32_slice_to_bytearray<'py>(py: Python<'py>, data: &[i32]) -> Bound<'py, PyByteArray> {
        if data.is_empty() {
            return PyByteArray::new(py, &[]);
        }
        let raw = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        PyByteArray::new(py, raw)
    }

    fn packed_seq_to_pydict<'py>(
        py: Python<'py>,
        seq: &PackedSequence,
    ) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("input_ids_buf", i64_slice_to_bytearray(py, &seq.input_ids))?;
        d.set_item(
            "position_ids_buf",
            i64_slice_to_bytearray(py, &seq.position_ids),
        )?;
        d.set_item(
            "cu_seqlens_buf",
            i32_slice_to_bytearray(py, &seq.cu_seqlens),
        )?;
        d.set_item(
            "attention_mask_buf",
            PyByteArray::new(py, &seq.attention_mask),
        )?;
        d.set_item(
            "source_ids_buf",
            i64_slice_to_bytearray(py, &seq.source_ids),
        )?;
        d.set_item("num_docs", seq.num_docs)?;
        let weights = PyDict::new(py);
        for &(sid, w) in &seq.component_weights {
            weights.set_item(sid, w)?;
        }
        d.set_item("component_weights", weights)?;
        d.set_item("last_tag", seq.last_tag)?;
        d.set_item("lane_id", seq.lane_id)?;
        Ok(d)
    }

    fn read_i64_vec_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
        if let Ok(buf) = ReadOnlyPyBuf::acquire(obj) {
            let kind = buf.int_kind().ok_or_else(|| {
                PyValueError::new_err(format!(
                    "expected native-endian integer buffer, got format={:?} itemsize={}",
                    buf.format_str(),
                    buf.itemsize()
                ))
            })?;
            let slice = buf.as_send_slice();
            let raw = unsafe { slice.as_bytes() };
            return match kind {
                BufferIntKind::I64 => Ok(raw
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| i64::from_ne_bytes(c))
                    .collect()),
                BufferIntKind::U64 => raw
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| {
                        let v = u64::from_ne_bytes(c);
                        i64::try_from(v).map_err(|_| {
                            PyValueError::new_err(format!("uint64 value {v} exceeds i64::MAX"))
                        })
                    })
                    .collect(),
                BufferIntKind::I32 => Ok(raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| i32::from_ne_bytes(c) as i64)
                    .collect()),
                BufferIntKind::U32 => Ok(raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| u32::from_ne_bytes(c) as i64)
                    .collect()),
                BufferIntKind::I16 => Ok(raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| i16::from_ne_bytes(c) as i64)
                    .collect()),
                BufferIntKind::U16 => Ok(raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| u16::from_ne_bytes(c) as i64)
                    .collect()),
                BufferIntKind::I8 => Ok(raw.iter().map(|&b| (b as i8) as i64).collect()),
                BufferIntKind::U8 => Ok(raw.iter().map(|&b| b as i64).collect()),
            };
        }
        obj.extract::<Vec<i64>>()
    }

    fn read_u64_vec_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
        if let Ok(buf) = ReadOnlyPyBuf::acquire(obj) {
            let kind = buf.int_kind().ok_or_else(|| {
                PyValueError::new_err(format!(
                    "expected native-endian integer buffer for tags, got format={:?} itemsize={}",
                    buf.format_str(),
                    buf.itemsize()
                ))
            })?;
            let slice = buf.as_send_slice();
            let raw = unsafe { slice.as_bytes() };
            return match kind {
                BufferIntKind::U64 => Ok(raw
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| u64::from_ne_bytes(c))
                    .collect()),
                BufferIntKind::I64 => raw
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| {
                        let v = i64::from_ne_bytes(c);
                        u64::try_from(v)
                            .map_err(|_| PyValueError::new_err(format!("negative tag value {v}")))
                    })
                    .collect(),
                BufferIntKind::U32 => Ok(raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| u32::from_ne_bytes(c) as u64)
                    .collect()),
                BufferIntKind::I32 => raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| {
                        let v = i32::from_ne_bytes(c);
                        u64::try_from(v)
                            .map_err(|_| PyValueError::new_err(format!("negative tag value {v}")))
                    })
                    .collect(),
                _ => Err(PyValueError::new_err(
                    "tags buffer must have 32-bit or 64-bit native integer dtype",
                )),
            };
        }
        obj.extract::<Vec<u64>>()
    }

    #[pyclass(name = "RustSequencePacker", module = "litdata._litdata_rs")]
    pub struct RustSequencePacker {
        inner: Mutex<SequencePackerCore>,
    }

    #[pymethods]
    impl RustSequencePacker {
        #[new]
        #[pyo3(signature = (
            seq_len,
            *,
            strategy="wrap",
            pad_token_id=0,
            eos_token_id=None,
            num_bins=16,
            drop_remainder=false,
            truncate_long=false,
            homogeneity="none"
        ))]
        #[allow(clippy::too_many_arguments)]
        pub fn new(
            seq_len: usize,
            strategy: &str,
            pad_token_id: i64,
            eos_token_id: Option<i64>,
            num_bins: usize,
            drop_remainder: bool,
            truncate_long: bool,
            homogeneity: &str,
        ) -> PyResult<Self> {
            let parsed_strategy = Strategy::parse(strategy).map_err(PyValueError::new_err)?;
            let homog = Homogeneity::parse(homogeneity).map_err(PyValueError::new_err)?;
            let core = SequencePackerCore::new(
                seq_len,
                parsed_strategy,
                pad_token_id,
                eos_token_id,
                num_bins,
                drop_remainder,
                truncate_long,
                homog,
            )
            .map_err(PyValueError::new_err)?;
            Ok(Self {
                inner: Mutex::new(core),
            })
        }

        #[getter]
        pub fn seq_len(&self) -> PyResult<usize> {
            Ok(self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("packer lock poisoned"))?
                .seq_len)
        }

        /// Push a single document (1D integer buffer or list of ints) and return emitted packed dicts.
        #[pyo3(signature = (tokens, *, lane_id=0, source_id=0, tag=0))]
        pub fn push<'py>(
            &self,
            py: Python<'py>,
            tokens: &Bound<'py, PyAny>,
            lane_id: i64,
            source_id: i64,
            tag: u64,
        ) -> PyResult<Bound<'py, PyList>> {
            let tok_vec = read_i64_vec_from_py(tokens)?;
            let emitted = py.detach(|| -> PyResult<Vec<PackedSequence>> {
                let mut guard = self
                    .inner
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("packer lock poisoned"))?;
                Ok(guard.push(lane_id, &tok_vec, source_id, tag))
            })?;
            let list = PyList::empty(py);
            for seq in &emitted {
                list.append(packed_seq_to_pydict(py, seq)?)?;
            }
            Ok(list)
        }

        /// High-throughput GIL-free batch push from contiguous int64 `tokens_concat` + `doc_offsets`.
        ///
        /// Returns a dict containing contiguous buffers (`num_emitted`, `seq_len`,
        /// `input_ids_buf`, `position_ids_buf`, `attention_mask_buf`, `source_ids_buf`,
        /// `cu_seqlens_buf`, `cu_seqlens_lens`, `num_docs`, `component_weights`,
        /// `last_tags`, `lane_ids`).
        #[pyo3(signature = (tokens_concat, doc_offsets, *, source_ids=None, lane_ids=None, tags=None, include_weights=true))]
        #[allow(clippy::too_many_arguments)]
        pub fn push_batch<'py>(
            &self,
            py: Python<'py>,
            tokens_concat: &Bound<'py, PyAny>,
            doc_offsets: &Bound<'py, PyAny>,
            source_ids: Option<&Bound<'py, PyAny>>,
            lane_ids: Option<&Bound<'py, PyAny>>,
            tags: Option<&Bound<'py, PyAny>>,
            include_weights: bool,
        ) -> PyResult<Bound<'py, PyDict>> {
            let tok_buf = ReadOnlyPyBuf::acquire(tokens_concat)?;
            if !tok_buf.is_native_i64() || !tok_buf.len_bytes().is_multiple_of(8) {
                return Err(PyValueError::new_err(
                    "tokens_concat must be a contiguous native int64 buffer",
                ));
            }
            let off_buf = ReadOnlyPyBuf::acquire(doc_offsets)?;
            if !off_buf.is_native_i64_or_u64() || !off_buf.len_bytes().is_multiple_of(8) {
                return Err(PyValueError::new_err(
                    "doc_offsets must be a contiguous native int64/uint64 buffer",
                ));
            }
            let off_is_unsigned = off_buf.int_kind() == Some(BufferIntKind::U64);
            let sid_vec = match source_ids {
                Some(obj) => Some(read_i64_vec_from_py(obj)?),
                None => None,
            };
            let lid_vec = match lane_ids {
                Some(obj) => Some(read_i64_vec_from_py(obj)?),
                None => None,
            };
            let tag_vec = match tags {
                Some(obj) => Some(read_u64_vec_from_py(obj)?),
                None => None,
            };

            let tok_slice = tok_buf.as_send_slice();
            let off_slice = off_buf.as_send_slice();
            let tok_count = tok_buf.len_bytes() / 8;
            let off_count = off_buf.len_bytes() / 8;

            // Phase 1 (GIL-free): plan emitted bins with zero per-doc token allocations.
            let plan_res = py.detach(move || -> Result<(BatchPlan, Option<Vec<i64>>), String> {
                let raw_tok = unsafe { tok_slice.as_bytes() };
                let raw_off = unsafe { off_slice.as_bytes() };
                let mut offsets = Vec::with_capacity(off_count);
                if off_is_unsigned {
                    for &ch in raw_off.as_chunks::<8>().0 {
                        let v = u64::from_ne_bytes(ch);
                        let u = usize::try_from(v)
                            .map_err(|_| format!("doc_offset {v} exceeds usize::MAX"))?;
                        offsets.push(u);
                    }
                } else {
                    for &ch in raw_off.as_chunks::<8>().0 {
                        let v = i64::from_ne_bytes(ch);
                        if v < 0 {
                            return Err(format!("negative doc_offset: {v}"));
                        }
                        offsets.push(v as usize);
                    }
                }

                let mut guard = self
                    .inner
                    .lock()
                    .map_err(|_| "packer lock poisoned".to_string())?;

                if tok_count == 0 {
                    let plan = guard.plan_batch(
                        &[],
                        &offsets,
                        sid_vec.as_deref(),
                        lid_vec.as_deref(),
                        tag_vec.as_deref(),
                    )?;
                    Ok((plan, None))
                } else if (raw_tok.as_ptr() as usize).is_multiple_of(std::mem::align_of::<i64>()) {
                    let typed_tok = unsafe {
                        std::slice::from_raw_parts(raw_tok.as_ptr() as *const i64, tok_count)
                    };
                    let plan = guard.plan_batch(
                        typed_tok,
                        &offsets,
                        sid_vec.as_deref(),
                        lid_vec.as_deref(),
                        tag_vec.as_deref(),
                    )?;
                    Ok((plan, None))
                } else {
                    let mut tmp = Vec::with_capacity(tok_count);
                    for &ch in raw_tok.as_chunks::<8>().0 {
                        tmp.push(i64::from_ne_bytes(ch));
                    }
                    let plan = guard.plan_batch(
                        &tmp,
                        &offsets,
                        sid_vec.as_deref(),
                        lid_vec.as_deref(),
                        tag_vec.as_deref(),
                    )?;
                    Ok((plan, Some(tmp)))
                }
            });
            drop(off_buf);

            let (plan, aligned_tmp) = match plan_res {
                Ok(pair) => pair,
                Err(e) => {
                    drop(tok_buf);
                    return Err(PyValueError::new_err(e));
                }
            };

            // Phase 2: allocate exact-sized PyByteArrays ONCE and materialize in parallel
            // directly into their memory with zero intermediate Rust output Vecs!
            let total_tok = plan
                .num_emitted
                .checked_mul(plan.seq_len)
                .ok_or_else(|| PyValueError::new_err("packed batch token count overflow"))?;
            let total_i64_bytes = total_tok
                .checked_mul(8)
                .ok_or_else(|| PyValueError::new_err("packed batch byte size overflow"))?;
            let total_cu_bytes = plan
                .total_cu_elems
                .checked_mul(4)
                .ok_or_else(|| PyValueError::new_err("cu_seqlens byte size overflow"))?;

            let in_ba = alloc_bytearray(py, total_i64_bytes)?;
            let pos_ba = alloc_bytearray(py, total_i64_bytes)?;
            let mask_ba = alloc_bytearray(py, total_tok)?;
            let sid_ba = alloc_bytearray(py, total_i64_bytes)?;
            let cu_ba = alloc_bytearray(py, total_cu_bytes)?;

            if plan.num_emitted > 0 {
                let in_wbuf = WritablePyBuf::acquire(in_ba.as_any())?;
                let pos_wbuf = WritablePyBuf::acquire(pos_ba.as_any())?;
                let mask_wbuf = WritablePyBuf::acquire(mask_ba.as_any())?;
                let sid_wbuf = WritablePyBuf::acquire(sid_ba.as_any())?;
                let cu_wbuf = WritablePyBuf::acquire(cu_ba.as_any())?;

                let in_send = in_wbuf.as_send_slice();
                let pos_send = pos_wbuf.as_send_slice();
                let mask_send = mask_wbuf.as_send_slice();
                let sid_send = sid_wbuf.as_send_slice();
                let cu_send = cu_wbuf.as_send_slice();
                let tok_slice2 = tok_buf.as_send_slice();

                py.detach(|| {
                    let typed_tok: &[i64] = match aligned_tmp.as_deref() {
                        Some(v) => v,
                        None if tok_count == 0 => &[],
                        None => unsafe {
                            let raw = tok_slice2.as_bytes();
                            std::slice::from_raw_parts(raw.as_ptr() as *const i64, tok_count)
                        },
                    };
                    unsafe {
                        plan.materialize_into_raw(
                            typed_tok,
                            in_send.as_mut_ptr(),
                            pos_send.as_mut_ptr(),
                            mask_send.as_mut_ptr(),
                            sid_send.as_mut_ptr(),
                            cu_send.as_mut_ptr(),
                        );
                    }
                });

                drop(cu_wbuf);
                drop(sid_wbuf);
                drop(mask_wbuf);
                drop(pos_wbuf);
                drop(in_wbuf);
            }
            drop(tok_buf);

            let d = PyDict::new(py);
            d.set_item("num_emitted", plan.num_emitted)?;
            d.set_item("seq_len", plan.seq_len)?;
            d.set_item("input_ids_buf", in_ba)?;
            d.set_item("position_ids_buf", pos_ba)?;
            d.set_item("attention_mask_buf", mask_ba)?;
            d.set_item("source_ids_buf", sid_ba)?;
            d.set_item("cu_seqlens_buf", cu_ba)?;
            d.set_item("cu_seqlens_lens", plan.cu_seqlens_lens)?;
            d.set_item("num_docs", plan.num_docs)?;
            if include_weights {
                let weights_list = PyList::empty(py);
                for wvec in &plan.component_weights {
                    let wd = PyDict::new(py);
                    for &(sid, w) in wvec {
                        wd.set_item(sid, w)?;
                    }
                    weights_list.append(wd)?;
                }
                d.set_item("component_weights", weights_list)?;
            } else {
                d.set_item("component_weights", py.None())?;
            }
            d.set_item("last_tags", plan.last_tags)?;
            d.set_item("lane_ids", plan.lane_ids)?;
            Ok(d)
        }

        /// Flush a lane (periodic flush with `is_lane_end=False` or final flush with `is_lane_end=True`).
        #[pyo3(signature = (lane_id=0, *, is_lane_end=true))]
        pub fn flush_lane<'py>(
            &self,
            py: Python<'py>,
            lane_id: i64,
            is_lane_end: bool,
        ) -> PyResult<Bound<'py, PyList>> {
            let emitted = py.detach(|| -> PyResult<Vec<PackedSequence>> {
                let mut guard = self
                    .inner
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("packer lock poisoned"))?;
                Ok(guard.flush_lane(lane_id, is_lane_end))
            })?;
            let list = PyList::empty(py);
            for seq in &emitted {
                list.append(packed_seq_to_pydict(py, seq)?)?;
            }
            Ok(list)
        }

        /// Export lane state in exact `PackOp.lane_state` compatible schema.
        #[pyo3(signature = (lane_id=0))]
        pub fn to_state<'py>(&self, py: Python<'py>, lane_id: i64) -> PyResult<Bound<'py, PyDict>> {
            let guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("packer lock poisoned"))?;
            let domains_dict = PyDict::new(py);
            if let Some(domain_map) = guard.lane_bins(lane_id) {
                for (domain, bins) in domain_map {
                    let key = match domain {
                        None => "__none__".to_string(),
                        Some(sid) => sid.to_string(),
                    };
                    let bin_list = PyList::empty(py);
                    for b in bins {
                        if b.length == 0 {
                            continue;
                        }
                        let seg_list = PyList::empty(py);
                        for seg in &b.segments {
                            let sd = PyDict::new(py);
                            sd.set_item("tokens", &seg.tokens)?;
                            sd.set_item("source_id", seg.source_id)?;
                            sd.set_item("payload", py.None())?;
                            seg_list.append(sd)?;
                        }
                        let bd = PyDict::new(py);
                        bd.set_item("segments", seg_list)?;
                        bd.set_item("length", b.length)?;
                        bd.set_item("last_tag", b.last_tag)?;
                        bin_list.append(bd)?;
                    }
                    domains_dict.set_item(key, bin_list)?;
                }
            }
            let out = PyDict::new(py);
            out.set_item("domains", domains_dict)?;
            Ok(out)
        }

        /// Restore lane state from `PackOp.lane_state` or `SequencePacker.to_state` dict.
        #[pyo3(signature = (state, *, lane_id=0))]
        pub fn from_state(&self, state: &Bound<'_, PyAny>, lane_id: i64) -> PyResult<()> {
            let domains_any = state.get_item("domains")?;
            let domains_dict = domains_any.cast::<PyDict>()?;
            let mut restored: BTreeMap<Option<i64>, Vec<OpenBin>> = BTreeMap::new();
            for (k_any, v_any) in domains_dict.iter() {
                let k_str: String = k_any.extract()?;
                let domain = if k_str == "__none__" {
                    None
                } else {
                    Some(k_str.parse::<i64>().map_err(|e| {
                        PyValueError::new_err(format!("invalid domain key {k_str:?}: {e}"))
                    })?)
                };
                let mut bins = Vec::new();
                for bin_any in v_any.try_iter()? {
                    let bin_obj = bin_any?;
                    let segs_any = bin_obj.get_item("segments")?;
                    let mut segments = Vec::new();
                    let mut length = 0usize;
                    for seg_any in segs_any.try_iter()? {
                        let seg_obj = seg_any?;
                        let tokens: Vec<i64> = seg_obj.get_item("tokens")?.extract()?;
                        let source_id: i64 = seg_obj.get_item("source_id")?.extract()?;
                        length = length
                            .checked_add(tokens.len())
                            .ok_or_else(|| PyValueError::new_err("restored bin length overflow"))?;
                        segments.push(PackSegment { tokens, source_id });
                    }
                    let last_tag: u64 = match bin_obj.get_item("last_tag") {
                        Ok(v) if !v.is_none() => v.extract()?,
                        _ => 0,
                    };
                    bins.push(OpenBin {
                        segments,
                        length,
                        last_tag,
                    });
                }
                restored.insert(domain, bins);
            }
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("packer lock poisoned"))?;
            guard
                .restore_lane_bins(lane_id, restored)
                .map_err(PyValueError::new_err)?;
            Ok(())
        }

        pub fn clear(&self) -> PyResult<()> {
            self.inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("packer lock poisoned"))?
                .clear();
            Ok(())
        }

        pub fn active_tags(&self) -> PyResult<Vec<u64>> {
            let guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("packer lock poisoned"))?;
            let mut tags = Vec::new();
            for domain_map in guard.bins.values() {
                for bins in domain_map.values() {
                    for b in bins {
                        tags.push(b.last_tag);
                    }
                }
            }
            Ok(tags)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wrap_splitting_and_position_ids() {
        let mut p = SequencePackerCore::new(
            6,
            Strategy::Wrap,
            0,
            None,
            16,
            false,
            false,
            Homogeneity::None,
        )
        .unwrap();
        let e1 = p.push(0, &[10, 11, 12, 13], 1, 1);
        assert!(e1.is_empty());
        let e2 = p.push(0, &[20, 21, 22, 23, 24], 2, 2);
        assert_eq!(e2.len(), 1);
        assert_eq!(e2[0].input_ids, vec![10, 11, 12, 13, 20, 21]);
        assert_eq!(e2[0].position_ids, vec![0, 1, 2, 3, 0, 1]);
        assert_eq!(e2[0].cu_seqlens, vec![0, 4, 6]);
        assert_eq!(e2[0].attention_mask, vec![1, 1, 1, 1, 1, 1]);
        assert_eq!(e2[0].source_ids, vec![1, 1, 1, 1, 2, 2]);
        assert_eq!(e2[0].component_weights, vec![(1, 4.0), (2, 2.0)]);

        let flushed = p.flush_lane(0, true);
        assert_eq!(flushed.len(), 1);
        assert_eq!(flushed[0].input_ids, vec![22, 23, 24, 0, 0, 0]);
        assert_eq!(flushed[0].position_ids, vec![0, 1, 2, 0, 0, 0]);
        assert_eq!(flushed[0].cu_seqlens, vec![0, 3]);
        assert_eq!(flushed[0].attention_mask, vec![1, 1, 1, 0, 0, 0]);
        assert_eq!(flushed[0].source_ids, vec![2, 2, 2, -1, -1, -1]);
    }

    #[test]
    fn test_first_fit_vs_best_fit() {
        let mut ff = SequencePackerCore::new(
            10,
            Strategy::FirstFit,
            0,
            None,
            4,
            false,
            false,
            Homogeneity::None,
        )
        .unwrap();
        let mut bf = SequencePackerCore::new(
            10,
            Strategy::BestFit,
            0,
            None,
            4,
            false,
            false,
            Homogeneity::None,
        )
        .unwrap();

        assert!(ff.push(0, &[1, 2, 3, 4], 0, 0).is_empty());
        assert!(bf.push(0, &[1, 2, 3, 4], 0, 0).is_empty());

        assert!(ff.push(0, &[5, 6, 7, 8, 9, 10, 11], 0, 1).is_empty());
        assert!(bf.push(0, &[5, 6, 7, 8, 9, 10, 11], 0, 1).is_empty());

        let ff_e = ff.push(0, &[12, 13, 14], 0, 2);
        let bf_e = bf.push(0, &[12, 13, 14], 0, 2);
        assert!(ff_e.is_empty());
        assert_eq!(bf_e.len(), 1);
        assert_eq!(bf_e[0].input_ids, vec![5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
        assert_eq!(bf_e[0].cu_seqlens, vec![0, 7, 10]);
    }

    #[test]
    fn test_homogeneity_full_and_periodic_wrap_drop_remainder() {
        let mut p = SequencePackerCore::new(
            4,
            Strategy::Wrap,
            99,
            None,
            4,
            true,
            false,
            Homogeneity::Full,
        )
        .unwrap();
        assert!(p.push(0, &[1, 2], 10, 1).is_empty());
        assert!(p.push(0, &[3, 4], 20, 2).is_empty());
        // Periodic flush with wrap + drop_remainder keeps partial bins!
        assert!(p.flush_lane(0, false).is_empty());
        // Pushing 2 more tokens for source 10 completes source 10's bin!
        let e = p.push(0, &[5, 6], 10, 3);
        assert_eq!(e.len(), 1);
        assert_eq!(e[0].input_ids, vec![1, 2, 5, 6]);
        assert_eq!(e[0].source_ids, vec![10, 10, 10, 10]);
        // Lane end with drop_remainder drops source 20's partial bin
        assert!(p.flush_lane(0, true).is_empty());
    }

    #[test]
    fn test_push_batch_matches_single_push_edge_cases() {
        // Includes empty docs, exact seq_len docs, seq_len-1 docs, and oversized docs with EOS!
        let docs: Vec<Vec<i64>> = vec![
            vec![],
            vec![1, 2, 3],
            vec![4, 5, 6, 7, 8],
            vec![9, 10, 11, 12, 13, 14], // exact seq_len=6 -> 7 with EOS!
            vec![],
            vec![15, 16, 17, 18, 19, 20, 21, 22],
            vec![23],
        ];
        let sids = vec![0i64, 0, 1, 0, 2, 2, 1];
        for strategy_mode in [Strategy::Wrap, Strategy::FirstFit, Strategy::BestFit] {
            for trunc in [false, true] {
                for eos in [None, Some(999)] {
                    let mut single = SequencePackerCore::new(
                        6,
                        strategy_mode,
                        -1,
                        eos,
                        3,
                        false,
                        trunc,
                        Homogeneity::None,
                    )
                    .unwrap();
                    let mut batch_p = SequencePackerCore::new(
                        6,
                        strategy_mode,
                        -1,
                        eos,
                        3,
                        false,
                        trunc,
                        Homogeneity::None,
                    )
                    .unwrap();

                    let mut single_out = Vec::new();
                    for (i, d) in docs.iter().enumerate() {
                        single_out.extend(single.push(0, d, sids[i], i as u64));
                    }

                    let mut concat = Vec::new();
                    let mut offsets = vec![0usize];
                    for d in &docs {
                        concat.extend_from_slice(d);
                        offsets.push(concat.len());
                    }
                    let batch_out = batch_p
                        .push_batch(&concat, &offsets, Some(&sids), None, None)
                        .unwrap();

                    assert_eq!(batch_out.num_emitted, single_out.len());
                    for (i, s) in single_out.iter().enumerate() {
                        let lo = i * 6;
                        assert_eq!(&batch_out.input_ids[lo..lo + 6], &s.input_ids[..]);
                        assert_eq!(&batch_out.position_ids[lo..lo + 6], &s.position_ids[..]);
                        assert_eq!(&batch_out.attention_mask[lo..lo + 6], &s.attention_mask[..]);
                        assert_eq!(&batch_out.source_ids[lo..lo + 6], &s.source_ids[..]);
                    }
                    // Flushed remainders must also match!
                    let f1 = single.flush_lane(0, true);
                    let f2 = batch_p.flush_lane(0, true);
                    assert_eq!(f1.len(), f2.len());
                    for (a, b) in f1.iter().zip(f2.iter()) {
                        assert_eq!(a.input_ids, b.input_ids);
                        assert_eq!(a.position_ids, b.position_ids);
                        assert_eq!(a.cu_seqlens, b.cu_seqlens);
                        assert_eq!(a.attention_mask, b.attention_mask);
                        assert_eq!(a.source_ids, b.source_ids);
                    }
                }
            }
        }
    }

    #[test]
    fn test_restore_lane_bins_rejects_oversized_and_bounds_seq_len() {
        assert!(SequencePackerCore::new(
            0,
            Strategy::Wrap,
            0,
            None,
            4,
            false,
            false,
            Homogeneity::None
        )
        .is_err());
        assert!(SequencePackerCore::new(
            (i32::MAX as usize) + 1,
            Strategy::Wrap,
            0,
            None,
            4,
            false,
            false,
            Homogeneity::None
        )
        .is_err());

        let mut p = SequencePackerCore::new(
            4,
            Strategy::Wrap,
            0,
            None,
            4,
            false,
            false,
            Homogeneity::None,
        )
        .unwrap();

        // Reject bin with length == seq_len (would infinite-loop in Wrap)
        let mut bad_eq = BTreeMap::new();
        bad_eq.insert(
            None,
            vec![OpenBin {
                segments: vec![PackSegment {
                    tokens: vec![1, 2, 3, 4],
                    source_id: 0,
                }],
                length: 4,
                last_tag: 1,
            }],
        );
        assert!(p.restore_lane_bins(0, bad_eq).is_err());

        // Reject bin with length > seq_len (would overflow output buffer!)
        let mut bad_gt = BTreeMap::new();
        bad_gt.insert(
            None,
            vec![OpenBin {
                segments: vec![PackSegment {
                    tokens: vec![1, 2, 3, 4, 5],
                    source_id: 0,
                }],
                length: 5,
                last_tag: 1,
            }],
        );
        assert!(p.restore_lane_bins(0, bad_gt).is_err());
    }
}
