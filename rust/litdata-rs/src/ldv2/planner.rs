//! Contract 3 §1.2 Cloud Range Planner & Post-Coalescing Physical-Byte Collapse Ratio (`R`).
//!
//! Coalesces requested byte spans across gaps `<= coalesce_gap` (default `256 KiB` cloud / `64 KiB` NVMe) up to
//! `max_merged_range` (default `16 MiB`), computes post-coalescing `R = sum(merged_lens) / chunk_bytes`,
//! and collapses to a single full-object `GetObject` iff `merged.len() > 1 && R >= collapse_threshold`
//! (default `0.70`), strictly preserving single-range projections (`merged.len() == 1`).

use crate::ldv2::format::{stripe_size_for_shift, CODEC_NONE, STRIPE_SHIFT_INLINE, TYPE_BOOL};
use crate::ldv2::manifest::{
    DirSpanEntry, DIR_SPAN_ENCRYPTED, DIR_SPAN_HAS_FRAME_TABLE, DIR_SPAN_HAS_GLOBAL_OFFSETS,
    DIR_SPAN_HAS_STRIPE_CRCS, DIR_SPAN_NULLABLE,
};

pub const DEFAULT_COALESCE_GAP_CLOUD: u64 = 256 * 1024; // 256 KiB (S3/R2, Contract 3 §1.2)
pub const DEFAULT_COALESCE_GAP_NVME: u64 = 64 * 1024; // 64 KiB (NVMe, Contract 3 §1.2)
pub const DEFAULT_MAX_MERGED_RANGE: u64 = 16 * 1024 * 1024; // 16 MiB (Contract 3 §1.2)
pub const DEFAULT_COLLAPSE_THRESHOLD: f64 = 0.70;
pub const DEFAULT_MIN_RANGE_CHUNK_BYTES: u64 = 2 * 1024 * 1024; // 2 MiB (Contract 3 §1.2)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteRange {
    pub start: u64,
    pub end: u64, // exclusive
}

impl ByteRange {
    #[inline]
    pub const fn new(start: u64, end: u64) -> Self {
        Self { start, end }
    }

    #[inline]
    pub const fn len(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.end <= self.start
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RangePlannerConfig {
    pub coalesce_gap: u64,
    pub max_merged_range: u64,
    pub collapse_threshold: f64,
    pub min_range_chunk_bytes: u64,
}

impl Default for RangePlannerConfig {
    fn default() -> Self {
        Self {
            coalesce_gap: DEFAULT_COALESCE_GAP_NVME,
            max_merged_range: DEFAULT_MAX_MERGED_RANGE,
            collapse_threshold: DEFAULT_COLLAPSE_THRESHOLD,
            min_range_chunk_bytes: 0, // opt-in 2 MiB on cloud presets
        }
    }
}

impl RangePlannerConfig {
    pub fn cloud_default() -> Self {
        Self {
            coalesce_gap: DEFAULT_COALESCE_GAP_CLOUD,
            max_merged_range: DEFAULT_MAX_MERGED_RANGE,
            collapse_threshold: DEFAULT_COLLAPSE_THRESHOLD,
            min_range_chunk_bytes: DEFAULT_MIN_RANGE_CHUNK_BYTES,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RangePlan {
    pub ranges: Vec<ByteRange>,
    pub collapsed_to_full_object: bool,
    pub collapse_ratio: f64,
}

/// Coalesces `requested` byte spans and applies the Contract 3 §1.2 post-coalescing
/// `R >= collapse_threshold` multi-range-only whole-GET collapse rule.
pub fn plan_ranges(
    requested: &[ByteRange],
    chunk_bytes: u64,
    cfg: RangePlannerConfig,
) -> RangePlan {
    let mut spans: Vec<ByteRange> = requested
        .iter()
        .copied()
        .filter(|r| !r.is_empty())
        .map(|r| ByteRange::new(r.start.min(chunk_bytes), r.end.min(chunk_bytes)))
        .filter(|r| !r.is_empty())
        .collect();

    if spans.is_empty() || chunk_bytes == 0 {
        return RangePlan {
            ranges: Vec::new(),
            collapsed_to_full_object: false,
            collapse_ratio: 0.0,
        };
    }

    spans.sort_unstable_by_key(|r| (r.start, r.end));

    // Step 1: Merge overlapping spans and spans separated by <= coalesce_gap up to max_merged_range.
    let mut merged: Vec<ByteRange> = Vec::with_capacity(spans.len());
    for sp in spans {
        if let Some(last) = merged.last_mut() {
            let new_end = last.end.max(sp.end);
            let gap = sp.start.saturating_sub(last.end);
            let merged_len = new_end - last.start;
            if sp.start <= last.end
                || (gap <= cfg.coalesce_gap && merged_len <= cfg.max_merged_range)
            {
                last.end = new_end;
                continue;
            }
        }
        merged.push(sp);
    }

    // Step 2: Compute post-coalescing physical-byte collapse ratio R.
    let total_merged_bytes: u64 = merged.iter().map(|r| r.len()).sum();
    let r_ratio = (total_merged_bytes as f64) / (chunk_bytes as f64);

    // Step 3: Collapse to 1 full-object GET ONLY when num_coalesced_ranges > 1 AND
    // (R >= threshold || chunk_bytes <= min_range_chunk_bytes). Single-range projections NEVER collapse!
    if merged.len() > 1
        && (r_ratio >= cfg.collapse_threshold
            || (cfg.min_range_chunk_bytes > 0 && chunk_bytes <= cfg.min_range_chunk_bytes))
    {
        return RangePlan {
            ranges: vec![ByteRange::new(0, chunk_bytes)],
            collapsed_to_full_object: true,
            collapse_ratio: r_ratio,
        };
    }

    RangePlan {
        ranges: merged,
        collapsed_to_full_object: false,
        collapse_ratio: r_ratio,
    }
}

/// Plans 1-RTT full-column / group projection ranges directly from `DirSpanEntry` (zero Footer!).
pub fn plan_full_projection(
    spans: &[DirSpanEntry],
    chunk_bytes: u64,
    cfg: RangePlannerConfig,
) -> RangePlan {
    let req: Vec<ByteRange> = spans
        .iter()
        .filter(|s| s.region_len > 0)
        .map(|s| ByteRange::new(s.region_off, s.region_off.saturating_add(s.region_len)))
        .collect();
    plan_ranges(&req, chunk_bytes, cfg)
}

/// Plans RTT-1 byte ranges for targeted random row reads directly from `DirSpanEntry` (zero Footer!):
/// - Unframed, unencrypted fixed-width (`row_stride > 0` or standalone 1-bit `BOOL` with `row_stride == 0`
///   and no global offsets/frame table): directly requests exact row byte slices + validity (if nullable) -> **1 RTT**!
/// - Varlen / framed / encrypted: requests `[region_off .. region_off + data_rel_off]` (validity+offsets)
///   and/or `[region_off + frame_table_rel_off .. region_off + region_len]` (frame_table) in parallel -> **RTT 1 of 2**.
pub fn plan_random_rows_rtt1(
    span: &DirSpanEntry,
    row_indices: &[u32],
    chunk_bytes: u64,
    cfg: RangePlannerConfig,
) -> (RangePlan, bool /* needs_rtt2 */) {
    if span.region_len == 0 || row_indices.is_empty() {
        return (
            RangePlan {
                ranges: Vec::new(),
                collapsed_to_full_object: false,
                collapse_ratio: 0.0,
            },
            false,
        );
    }

    let is_nullable = (span.flags & DIR_SPAN_NULLABLE) != 0;
    let is_encrypted = (span.flags & DIR_SPAN_ENCRYPTED) != 0;
    let has_frame_table = (span.flags & DIR_SPAN_HAS_FRAME_TABLE) != 0;
    let has_global_offsets = (span.flags & DIR_SPAN_HAS_GLOBAL_OFFSETS) != 0;
    let has_stripe_crcs = (span.flags & DIR_SPAN_HAS_STRIPE_CRCS) != 0;
    let region_end = span
        .region_off
        .saturating_add(span.region_len)
        .min(chunk_bytes);
    let data_start = span
        .region_off
        .saturating_add(span.data_rel_off)
        .min(region_end);

    if !is_encrypted && !has_frame_table && !has_global_offsets {
        let is_standalone_bool = span.row_stride == 0
            && span.codec_id == CODEC_NONE
            && span.physical_elem_dtype_id == TYPE_BOOL;
        // Scalar BITPACK or other unframed column with row_stride == 0 (not 1-bit BOOL)
        // stores a single packed bitstream across the column: fetch its full region in 1 RTT.
        if span.row_stride == 0 && !is_standalone_bool {
            return (
                plan_ranges(
                    &[ByteRange::new(span.region_off, region_end)],
                    chunk_bytes,
                    cfg,
                ),
                false,
            );
        }

        if has_stripe_crcs {
            // Inline stripe CRC (`stripe_shift == 0`, payloads <= 256 KiB) covers the entire
            // payload with a single CRC32C, so fetch the full region in 1 RTT.
            // Multi-stripe columns (`stripe_shift` in `16..=22`) fetch ONLY validity (if any),
            // the tiny stripe CRC32C table, and the exact 2^stripe_shift stripe(s) covering the
            // requested rows — STILL in 1 single RTT (up to 196x less remote egress on 50 MiB cols)!
            let stripe_size = if span.stripe_shift == STRIPE_SHIFT_INLINE {
                None
            } else {
                stripe_size_for_shift(span.stripe_shift).map(|s| s as u64)
            };
            let data_end = data_start.saturating_add(span.data_len).min(region_end);
            let ft_start = span
                .region_off
                .saturating_add(span.frame_table_rel_off)
                .min(region_end);
            let ft_len = (span.frame_count as u64).saturating_mul(4);
            let ft_end = ft_start.saturating_add(ft_len).min(region_end);

            if let Some(stripe_sz) = stripe_size {
                if ft_len > 0 && ft_end > ft_start && data_end > data_start {
                    let mut req = Vec::with_capacity(
                        row_indices.len().min(65_536) + 1 + usize::from(is_nullable),
                    );
                    if is_nullable && data_start > span.region_off {
                        req.push(ByteRange::new(span.region_off, data_start));
                    }
                    req.push(ByteRange::new(ft_start, ft_end));
                    if span.row_stride > 0 {
                        let stride = span.row_stride as u64;
                        for &r in row_indices {
                            if let Some(rel_s) = (r as u64).checked_mul(stride) {
                                let rel_e = rel_s.saturating_add(stride).min(span.data_len);
                                if rel_s < rel_e {
                                    let first_st = rel_s >> span.stripe_shift;
                                    let last_st = (rel_e - 1) >> span.stripe_shift;
                                    for st in first_st..=last_st {
                                        let st_off = st << span.stripe_shift;
                                        let abs_s = data_start.saturating_add(st_off).min(data_end);
                                        let abs_e = data_start
                                            .saturating_add(st_off.saturating_add(stripe_sz))
                                            .min(data_end);
                                        if abs_s < abs_e {
                                            req.push(ByteRange::new(abs_s, abs_e));
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // Standalone 1-bit BOOL: byte = row_idx >> 3
                        for &r in row_indices {
                            let byte_rel = (r as u64) >> 3;
                            if byte_rel < span.data_len {
                                let st = byte_rel >> span.stripe_shift;
                                let st_off = st << span.stripe_shift;
                                let abs_s = data_start.saturating_add(st_off).min(data_end);
                                let abs_e = data_start
                                    .saturating_add(st_off.saturating_add(stripe_sz))
                                    .min(data_end);
                                if abs_s < abs_e {
                                    req.push(ByteRange::new(abs_s, abs_e));
                                }
                            }
                        }
                    }
                    return (plan_ranges(&req, chunk_bytes, cfg), false);
                }
            }
            // Fallback for inline stripe CRC or degenerate metadata: full region in 1 RTT.
            return (
                plan_ranges(
                    &[ByteRange::new(span.region_off, region_end)],
                    chunk_bytes,
                    cfg,
                ),
                false,
            );
        }
        // Direct 1-RTT fixed-width seek (unstriped)!
        let mut req = Vec::with_capacity(row_indices.len().min(65_536) + usize::from(is_nullable));
        if is_nullable && data_start > span.region_off {
            req.push(ByteRange::new(span.region_off, data_start));
        }
        if span.row_stride > 0 {
            let stride = span.row_stride as u64;
            for &r in row_indices {
                if let Some(off) = (r as u64)
                    .checked_mul(stride)
                    .and_then(|d| data_start.checked_add(d))
                {
                    let end = off.saturating_add(stride).min(region_end);
                    if off < end {
                        req.push(ByteRange::new(off, end));
                    }
                }
            }
        } else {
            // Standalone 1-bit BOOL: byte = row_idx >> 3
            for &r in row_indices {
                let off = data_start.saturating_add((r as u64) >> 3);
                let end = off.saturating_add(1).min(region_end);
                if off < end {
                    req.push(ByteRange::new(off, end));
                }
            }
        }
        return (plan_ranges(&req, chunk_bytes, cfg), false);
    }

    // 2-RTT path: RTT 1 fetches metadata sub-components (validity/offsets and/or frame_table)
    let mut req = Vec::with_capacity(2);
    if data_start > span.region_off && (is_nullable || has_global_offsets) {
        req.push(ByteRange::new(span.region_off, data_start));
    }
    if has_frame_table && span.frame_table_rel_off < span.region_len {
        let ft_start = span
            .region_off
            .saturating_add(span.frame_table_rel_off)
            .min(region_end);
        if ft_start < region_end {
            req.push(ByteRange::new(ft_start, region_end));
        }
    }
    (plan_ranges(&req, chunk_bytes, cfg), true)
}
