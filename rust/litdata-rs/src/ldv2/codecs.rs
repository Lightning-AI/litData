//! Contract 1 Codecs (`NONE`, `BITPACK` with SIMD-BP128 + FOR + `w=0`, `LZ4`, `ZSTD`),
//! Configurable Stripe CRCs (`stripe_shift`), and Scalar `ZoneMap` Construction & Sound Typed
//! Filter Pruning (Rev 10).

use crate::ldv2::format::{
    bitmap_bytes, is_integer_or_timestamp, is_signed_int_or_ts, is_unsigned_int,
    primitive_byte_width, stripe_size_for_shift, Ldv2Error, Ldv2Result, CODEC_BITPACK, CODEC_LZ4,
    CODEC_NONE, CODEC_ZSTD, COL_FLAG_HAS_ZONE_MAP, COL_FLAG_ZONE_ALL_NULL, COL_FLAG_ZONE_HAS_NAN,
    COL_FLAG_ZONE_HAS_NULLS, STRIPE_SHIFT_DEFAULT, STRIPE_SHIFT_INLINE, TYPE_BF16, TYPE_BOOL,
    TYPE_F16, TYPE_F32, TYPE_F64, TYPE_FP8_E4M3FN, TYPE_FP8_E4M3FNUZ, TYPE_FP8_E5M2,
    TYPE_FP8_E5M2FNUZ, TYPE_FP8_E8M0, TYPE_I16, TYPE_I32, TYPE_I64, TYPE_I8, TYPE_TIMESTAMP_NS,
    TYPE_TIMESTAMP_US, TYPE_U16, TYPE_U32, TYPE_U64, TYPE_U8,
};

use crate::ldv2::install_or_run_in_ldv2_pool;
use rayon::prelude::*;
use std::cell::RefCell;
#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    static AVX2: OnceLock<bool> = OnceLock::new();
    *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn minmax_u16_avx2(raw: &[u8]) -> (u16, u16) {
    use std::arch::x86_64::*;
    let mut mn0 = _mm256_set1_epi16(u16::MAX as i16);
    let mut mx0 = _mm256_setzero_si256();
    let mut mn1 = mn0;
    let mut mx1 = mx0;
    let mut ptr = raw.as_ptr();
    let blocks = raw.len() / 64;
    for _ in 0..blocks {
        let v0 = _mm256_loadu_si256(ptr as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
        mn0 = _mm256_min_epu16(mn0, v0);
        mx0 = _mm256_max_epu16(mx0, v0);
        mn1 = _mm256_min_epu16(mn1, v1);
        mx1 = _mm256_max_epu16(mx1, v1);
        ptr = ptr.add(64);
    }
    let mnv = _mm256_min_epu16(mn0, mn1);
    let mxv = _mm256_max_epu16(mx0, mx1);
    let mut mn_lanes = [0u16; 16];
    let mut mx_lanes = [0u16; 16];
    _mm256_storeu_si256(mn_lanes.as_mut_ptr() as *mut __m256i, mnv);
    _mm256_storeu_si256(mx_lanes.as_mut_ptr() as *mut __m256i, mxv);
    let mut mn = mn_lanes[0];
    let mut mx = mx_lanes[0];
    for i in 1..16 {
        mn = mn.min(mn_lanes[i]);
        mx = mx.max(mx_lanes[i]);
    }
    for c in raw[blocks * 64..].chunks_exact(2) {
        let v = u16::from_le_bytes([c[0], c[1]]);
        mn = mn.min(v);
        mx = mx.max(v);
    }
    (mn, mx)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn minmax_u32_avx2(raw: &[u8]) -> (u32, u32) {
    use std::arch::x86_64::*;
    let mut mn0 = _mm256_set1_epi32(u32::MAX as i32);
    let mut mx0 = _mm256_setzero_si256();
    let mut mn1 = mn0;
    let mut mx1 = mx0;
    let mut ptr = raw.as_ptr();
    let blocks = raw.len() / 64;
    for _ in 0..blocks {
        let v0 = _mm256_loadu_si256(ptr as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
        mn0 = _mm256_min_epu32(mn0, v0);
        mx0 = _mm256_max_epu32(mx0, v0);
        mn1 = _mm256_min_epu32(mn1, v1);
        mx1 = _mm256_max_epu32(mx1, v1);
        ptr = ptr.add(64);
    }
    let mnv = _mm256_min_epu32(mn0, mn1);
    let mxv = _mm256_max_epu32(mx0, mx1);
    let mut mn_lanes = [0u32; 8];
    let mut mx_lanes = [0u32; 8];
    _mm256_storeu_si256(mn_lanes.as_mut_ptr() as *mut __m256i, mnv);
    _mm256_storeu_si256(mx_lanes.as_mut_ptr() as *mut __m256i, mxv);
    let mut mn = mn_lanes[0];
    let mut mx = mx_lanes[0];
    for i in 1..8 {
        mn = mn.min(mn_lanes[i]);
        mx = mx.max(mx_lanes[i]);
    }
    for c in raw[blocks * 64..].chunks_exact(4) {
        let v = u32::from_le_bytes(c.try_into().unwrap());
        mn = mn.min(v);
        mx = mx.max(v);
    }
    (mn, mx)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn minmax_u64_avx2(raw: &[u8]) -> (u64, u64) {
    use std::arch::x86_64::*;
    let bias = _mm256_set1_epi64x(i64::MIN);
    let mut mn0 = _mm256_set1_epi64x(u64::MAX as i64);
    let mut mx0 = _mm256_setzero_si256();
    let mut mn1 = mn0;
    let mut mx1 = mx0;
    let mut ptr = raw.as_ptr();
    let blocks = raw.len() / 64;
    for _ in 0..blocks {
        let v0 = _mm256_loadu_si256(ptr as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
        let v0b = _mm256_xor_si256(v0, bias);
        let v1b = _mm256_xor_si256(v1, bias);
        let gt0 = _mm256_cmpgt_epi64(v0b, _mm256_xor_si256(mx0, bias));
        let lt0 = _mm256_cmpgt_epi64(_mm256_xor_si256(mn0, bias), v0b);
        mx0 = _mm256_blendv_epi8(mx0, v0, gt0);
        mn0 = _mm256_blendv_epi8(mn0, v0, lt0);
        let gt1 = _mm256_cmpgt_epi64(v1b, _mm256_xor_si256(mx1, bias));
        let lt1 = _mm256_cmpgt_epi64(_mm256_xor_si256(mn1, bias), v1b);
        mx1 = _mm256_blendv_epi8(mx1, v1, gt1);
        mn1 = _mm256_blendv_epi8(mn1, v1, lt1);
        ptr = ptr.add(64);
    }
    let mnv = _mm256_blendv_epi8(
        mn0,
        mn1,
        _mm256_cmpgt_epi64(_mm256_xor_si256(mn0, bias), _mm256_xor_si256(mn1, bias)),
    );
    let mxv = _mm256_blendv_epi8(
        mx0,
        mx1,
        _mm256_cmpgt_epi64(_mm256_xor_si256(mx1, bias), _mm256_xor_si256(mx0, bias)),
    );
    let mut mn_lanes = [0u64; 4];
    let mut mx_lanes = [0u64; 4];
    _mm256_storeu_si256(mn_lanes.as_mut_ptr() as *mut __m256i, mnv);
    _mm256_storeu_si256(mx_lanes.as_mut_ptr() as *mut __m256i, mxv);
    let mut mn = mn_lanes[0];
    let mut mx = mx_lanes[0];
    for i in 1..4 {
        mn = mn.min(mn_lanes[i]);
        mx = mx.max(mx_lanes[i]);
    }
    for c in raw[blocks * 64..].chunks_exact(8) {
        let v = u64::from_le_bytes(c.try_into().unwrap());
        mn = mn.min(v);
        mx = mx.max(v);
    }
    (mn, mx)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn minmax_i16_avx2(raw: &[u8]) -> (i16, i16) {
    use std::arch::x86_64::*;
    let mut mn0 = _mm256_set1_epi16(i16::MAX);
    let mut mx0 = _mm256_set1_epi16(i16::MIN);
    let mut mn1 = mn0;
    let mut mx1 = mx0;
    let mut ptr = raw.as_ptr();
    let blocks = raw.len() / 64;
    for _ in 0..blocks {
        let v0 = _mm256_loadu_si256(ptr as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
        mn0 = _mm256_min_epi16(mn0, v0);
        mx0 = _mm256_max_epi16(mx0, v0);
        mn1 = _mm256_min_epi16(mn1, v1);
        mx1 = _mm256_max_epi16(mx1, v1);
        ptr = ptr.add(64);
    }
    let mnv = _mm256_min_epi16(mn0, mn1);
    let mxv = _mm256_max_epi16(mx0, mx1);
    let mut mn_lanes = [0i16; 16];
    let mut mx_lanes = [0i16; 16];
    _mm256_storeu_si256(mn_lanes.as_mut_ptr() as *mut __m256i, mnv);
    _mm256_storeu_si256(mx_lanes.as_mut_ptr() as *mut __m256i, mxv);
    let mut mn = mn_lanes[0];
    let mut mx = mx_lanes[0];
    for i in 1..16 {
        mn = mn.min(mn_lanes[i]);
        mx = mx.max(mx_lanes[i]);
    }
    for c in raw[blocks * 64..].chunks_exact(2) {
        let v = i16::from_le_bytes([c[0], c[1]]);
        mn = mn.min(v);
        mx = mx.max(v);
    }
    (mn, mx)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn minmax_i32_avx2(raw: &[u8]) -> (i32, i32) {
    use std::arch::x86_64::*;
    let mut mn0 = _mm256_set1_epi32(i32::MAX);
    let mut mx0 = _mm256_set1_epi32(i32::MIN);
    let mut mn1 = mn0;
    let mut mx1 = mx0;
    let mut ptr = raw.as_ptr();
    let blocks = raw.len() / 64;
    for _ in 0..blocks {
        let v0 = _mm256_loadu_si256(ptr as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
        mn0 = _mm256_min_epi32(mn0, v0);
        mx0 = _mm256_max_epi32(mx0, v0);
        mn1 = _mm256_min_epi32(mn1, v1);
        mx1 = _mm256_max_epi32(mx1, v1);
        ptr = ptr.add(64);
    }
    let mnv = _mm256_min_epi32(mn0, mn1);
    let mxv = _mm256_max_epi32(mx0, mx1);
    let mut mn_lanes = [0i32; 8];
    let mut mx_lanes = [0i32; 8];
    _mm256_storeu_si256(mn_lanes.as_mut_ptr() as *mut __m256i, mnv);
    _mm256_storeu_si256(mx_lanes.as_mut_ptr() as *mut __m256i, mxv);
    let mut mn = mn_lanes[0];
    let mut mx = mx_lanes[0];
    for i in 1..8 {
        mn = mn.min(mn_lanes[i]);
        mx = mx.max(mx_lanes[i]);
    }
    for c in raw[blocks * 64..].chunks_exact(4) {
        let v = i32::from_le_bytes(c.try_into().unwrap());
        mn = mn.min(v);
        mx = mx.max(v);
    }
    (mn, mx)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn minmax_i64_avx2(raw: &[u8]) -> (i64, i64) {
    use std::arch::x86_64::*;
    let mut mn0 = _mm256_set1_epi64x(i64::MAX);
    let mut mx0 = _mm256_set1_epi64x(i64::MIN);
    let mut mn1 = mn0;
    let mut mx1 = mx0;
    let mut ptr = raw.as_ptr();
    let blocks = raw.len() / 64;
    for _ in 0..blocks {
        let v0 = _mm256_loadu_si256(ptr as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
        mx0 = _mm256_blendv_epi8(mx0, v0, _mm256_cmpgt_epi64(v0, mx0));
        mn0 = _mm256_blendv_epi8(mn0, v0, _mm256_cmpgt_epi64(mn0, v0));
        mx1 = _mm256_blendv_epi8(mx1, v1, _mm256_cmpgt_epi64(v1, mx1));
        mn1 = _mm256_blendv_epi8(mn1, v1, _mm256_cmpgt_epi64(mn1, v1));
        ptr = ptr.add(64);
    }
    let mnv = _mm256_blendv_epi8(mn0, mn1, _mm256_cmpgt_epi64(mn0, mn1));
    let mxv = _mm256_blendv_epi8(mx0, mx1, _mm256_cmpgt_epi64(mx1, mx0));
    let mut mn_lanes = [0i64; 4];
    let mut mx_lanes = [0i64; 4];
    _mm256_storeu_si256(mn_lanes.as_mut_ptr() as *mut __m256i, mnv);
    _mm256_storeu_si256(mx_lanes.as_mut_ptr() as *mut __m256i, mxv);
    let mut mn = mn_lanes[0];
    let mut mx = mx_lanes[0];
    for i in 1..4 {
        mn = mn.min(mn_lanes[i]);
        mx = mx.max(mx_lanes[i]);
    }
    for c in raw[blocks * 64..].chunks_exact(8) {
        let v = i64::from_le_bytes(c.try_into().unwrap());
        mn = mn.min(v);
        mx = mx.max(v);
    }
    (mn, mx)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn zone_map_f32_nonnull_avx2(raw: &[u8]) -> (bool, bool, u64, u32, u32, u32) {
    use std::arch::x86_64::*;
    let mut has_nan = false;
    let mut valid_cnt = 0u32;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut min_bits = 0x7FC0_0000u32;
    let mut max_bits = 0x7FC0_0000u32;

    let mut vmin0 = _mm256_set1_ps(f32::INFINITY);
    let mut vmax0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut vmin1 = vmin0;
    let mut vmax1 = vmax0;
    let mut any_zero = _mm256_setzero_si256();
    let zero_i = _mm256_setzero_si256();
    let abs_mask = _mm256_set1_epi32(0x7FFF_FFFF);

    let mut ptr = raw.as_ptr();
    let blocks = raw.len() / 64;
    for bi in 0..blocks {
        let ch = &raw[bi * 64..bi * 64 + 64];
        let v0 = _mm256_loadu_ps(ptr as *const f32);
        let v1 = _mm256_loadu_ps(ptr.add(32) as *const f32);
        ptr = ptr.add(64);
        let nan0 = _mm256_cmp_ps(v0, v0, _CMP_UNORD_Q);
        let nan1 = _mm256_cmp_ps(v1, v1, _CMP_UNORD_Q);
        if _mm256_movemask_ps(_mm256_or_ps(nan0, nan1)) == 0 {
            vmin0 = _mm256_min_ps(vmin0, v0);
            vmax0 = _mm256_max_ps(vmax0, v0);
            vmin1 = _mm256_min_ps(vmin1, v1);
            vmax1 = _mm256_max_ps(vmax1, v1);
            let a0 = _mm256_and_si256(_mm256_castps_si256(v0), abs_mask);
            let a1 = _mm256_and_si256(_mm256_castps_si256(v1), abs_mask);
            any_zero = _mm256_or_si256(
                any_zero,
                _mm256_or_si256(
                    _mm256_cmpeq_epi32(a0, zero_i),
                    _mm256_cmpeq_epi32(a1, zero_i),
                ),
            );
            valid_cnt += 16;
        } else {
            has_nan = true;
            for c in ch.chunks_exact(4) {
                let b = u32::from_le_bytes(c.try_into().unwrap());
                let v = f32::from_bits(b);
                if v.is_nan() {
                    continue;
                }
                if valid_cnt == 0 || v < min_v {
                    min_v = v;
                    min_bits = b;
                }
                if valid_cnt == 0 || v > max_v {
                    max_v = v;
                    max_bits = b;
                }
                valid_cnt += 1;
            }
        }
    }

    let vmin_v = _mm256_min_ps(vmin0, vmin1);
    let vmax_v = _mm256_max_ps(vmax0, vmax1);
    let mut min_lanes = [0.0f32; 8];
    let mut max_lanes = [0.0f32; 8];
    _mm256_storeu_ps(min_lanes.as_mut_ptr(), vmin_v);
    _mm256_storeu_ps(max_lanes.as_mut_ptr(), vmax_v);
    for i in 0..8 {
        let v = min_lanes[i];
        if v < min_v {
            min_v = v;
            min_bits = v.to_bits();
        }
        let v = max_lanes[i];
        if v > max_v {
            max_v = v;
            max_bits = v.to_bits();
        }
    }

    let mut tail = &raw[blocks * 64..];
    let mut saw_zero_in_valid = _mm256_testz_si256(any_zero, any_zero) == 0;
    for c in tail.chunks_exact(4) {
        let b = u32::from_le_bytes(c.try_into().unwrap());
        let v = f32::from_bits(b);
        if v.is_nan() {
            has_nan = true;
            continue;
        }
        if v == 0.0 {
            saw_zero_in_valid = true;
        }
        if valid_cnt == 0 || v < min_v {
            min_v = v;
            min_bits = b;
        }
        if valid_cnt == 0 || v > max_v {
            max_v = v;
            max_bits = b;
        }
        valid_cnt += 1;
    }
    let _ = &mut tail;

    if valid_cnt > 0 {
        if min_v == f32::INFINITY {
            min_bits = f32::INFINITY.to_bits();
        }
        if max_v == f32::NEG_INFINITY {
            max_bits = f32::NEG_INFINITY.to_bits();
        }
    }

    if saw_zero_in_valid && (min_v == 0.0 || max_v == 0.0) {
        // Match upstream first-zero tie-breaking for exact `+0.0` vs `-0.0` bit parity.
        let mut first_zero_bits: Option<u32> = None;
        let mut first_min_bits: Option<u32> = None;
        let mut first_max_bits: Option<u32> = None;
        let mut local_cnt = 0u32;
        for c in raw.chunks_exact(4) {
            let b = u32::from_le_bytes(c.try_into().unwrap());
            let v = f32::from_bits(b);
            if v.is_nan() {
                continue;
            }
            if first_zero_bits.is_none() && v == 0.0 {
                first_zero_bits = Some(b);
            }
            if local_cnt == 0 || v < f32::from_bits(first_min_bits.unwrap()) {
                first_min_bits = Some(b);
            }
            if local_cnt == 0 || v > f32::from_bits(first_max_bits.unwrap()) {
                first_max_bits = Some(b);
            }
            local_cnt += 1;
        }
        if min_v == 0.0 {
            min_bits = first_min_bits.unwrap_or(0);
        }
        if max_v == 0.0 {
            max_bits = first_max_bits.unwrap_or(0);
        }
    }

    (false, has_nan, (raw.len() / 4) as u64, valid_cnt, min_bits, max_bits)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn zone_map_f64_nonnull_avx2(raw: &[u8]) -> (bool, bool, u64, u32, u64, u64) {
    use std::arch::x86_64::*;
    let mut has_nan = false;
    let mut valid_cnt = 0u32;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut min_bits = 0x7FF8_0000_0000_0000u64;
    let mut max_bits = 0x7FF8_0000_0000_0000u64;

    let mut vmin0 = _mm256_set1_pd(f64::INFINITY);
    let mut vmax0 = _mm256_set1_pd(f64::NEG_INFINITY);
    let mut vmin1 = vmin0;
    let mut vmax1 = vmax0;
    let mut any_zero = _mm256_setzero_si256();
    let zero_i = _mm256_setzero_si256();
    let abs_mask = _mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF);

    let mut ptr = raw.as_ptr();
    let blocks = raw.len() / 64;
    for bi in 0..blocks {
        let ch = &raw[bi * 64..bi * 64 + 64];
        let v0 = _mm256_loadu_pd(ptr as *const f64);
        let v1 = _mm256_loadu_pd(ptr.add(32) as *const f64);
        ptr = ptr.add(64);
        let nan0 = _mm256_cmp_pd(v0, v0, _CMP_UNORD_Q);
        let nan1 = _mm256_cmp_pd(v1, v1, _CMP_UNORD_Q);
        if _mm256_movemask_pd(_mm256_or_pd(nan0, nan1)) == 0 {
            vmin0 = _mm256_min_pd(vmin0, v0);
            vmax0 = _mm256_max_pd(vmax0, v0);
            vmin1 = _mm256_min_pd(vmin1, v1);
            vmax1 = _mm256_max_pd(vmax1, v1);
            let a0 = _mm256_and_si256(_mm256_castpd_si256(v0), abs_mask);
            let a1 = _mm256_and_si256(_mm256_castpd_si256(v1), abs_mask);
            let z0 = _mm256_cmpeq_epi64(a0, zero_i);
            let z1 = _mm256_cmpeq_epi64(a1, zero_i);
            any_zero = _mm256_or_si256(any_zero, _mm256_or_si256(z0, z1));
            valid_cnt += 8;
        } else {
            has_nan = true;
            for c in ch.chunks_exact(8) {
                let b = u64::from_le_bytes(c.try_into().unwrap());
                let v = f64::from_bits(b);
                if v.is_nan() {
                    continue;
                }
                if valid_cnt == 0 || v < min_v {
                    min_v = v;
                    min_bits = b;
                }
                if valid_cnt == 0 || v > max_v {
                    max_v = v;
                    max_bits = b;
                }
                valid_cnt += 1;
            }
        }
    }

    let vmin_v = _mm256_min_pd(vmin0, vmin1);
    let vmax_v = _mm256_max_pd(vmax0, vmax1);
    let mut min_lanes = [0.0f64; 4];
    let mut max_lanes = [0.0f64; 4];
    _mm256_storeu_pd(min_lanes.as_mut_ptr(), vmin_v);
    _mm256_storeu_pd(max_lanes.as_mut_ptr(), vmax_v);
    for i in 0..4 {
        let v = min_lanes[i];
        if v < min_v {
            min_v = v;
            min_bits = v.to_bits();
        }
        let v = max_lanes[i];
        if v > max_v {
            max_v = v;
            max_bits = v.to_bits();
        }
    }

    let mut saw_zero_in_valid = _mm256_testz_si256(any_zero, any_zero) == 0;
    for c in raw[blocks * 64..].chunks_exact(8) {
        let b = u64::from_le_bytes(c.try_into().unwrap());
        let v = f64::from_bits(b);
        if v.is_nan() {
            has_nan = true;
            continue;
        }
        if v == 0.0 {
            saw_zero_in_valid = true;
        }
        if valid_cnt == 0 || v < min_v {
            min_v = v;
            min_bits = b;
        }
        if valid_cnt == 0 || v > max_v {
            max_v = v;
            max_bits = b;
        }
        valid_cnt += 1;
    }

    if valid_cnt > 0 {
        if min_v == f64::INFINITY {
            min_bits = f64::INFINITY.to_bits();
        }
        if max_v == f64::NEG_INFINITY {
            max_bits = f64::NEG_INFINITY.to_bits();
        }
    }

    if saw_zero_in_valid && (min_v == 0.0 || max_v == 0.0) {
        // Match upstream first-zero tie-breaking for exact `+0.0` vs `-0.0` bit parity.
        let mut first_min_bits: Option<u64> = None;
        let mut first_max_bits: Option<u64> = None;
        let mut local_cnt = 0u32;
        for c in raw.chunks_exact(8) {
            let b = u64::from_le_bytes(c.try_into().unwrap());
            let v = f64::from_bits(b);
            if v.is_nan() {
                continue;
            }
            if local_cnt == 0 || v < f64::from_bits(first_min_bits.unwrap()) {
                first_min_bits = Some(b);
            }
            if local_cnt == 0 || v > f64::from_bits(first_max_bits.unwrap()) {
                first_max_bits = Some(b);
            }
            local_cnt += 1;
        }
        if min_v == 0.0 {
            min_bits = first_min_bits.unwrap_or(0);
        }
        if max_v == 0.0 {
            max_bits = first_max_bits.unwrap_or(0);
        }
    }

    (false, has_nan, (raw.len() / 8) as u64, valid_cnt, min_bits, max_bits)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fill_u16_avx2(val: u16, out: &mut [u8]) {
    use std::arch::x86_64::*;
    let v = _mm256_set1_epi16(val as i16);
    let mut ptr = out.as_mut_ptr();
    let blocks = out.len() / 128;
    for _ in 0..blocks {
        _mm256_storeu_si256(ptr as *mut __m256i, v);
        _mm256_storeu_si256(ptr.add(32) as *mut __m256i, v);
        _mm256_storeu_si256(ptr.add(64) as *mut __m256i, v);
        _mm256_storeu_si256(ptr.add(96) as *mut __m256i, v);
        ptr = ptr.add(128);
    }
    let rem = &mut out[blocks * 128..];
    let chunks32 = rem.len() / 32;
    for i in 0..chunks32 {
        _mm256_storeu_si256(rem.as_mut_ptr().add(i * 32) as *mut __m256i, v);
    }
    let b = val.to_le_bytes();
    for c in rem[chunks32 * 32..].chunks_exact_mut(2) {
        c.copy_from_slice(&b);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fill_u32_avx2(val: u32, out: &mut [u8]) {
    use std::arch::x86_64::*;
    let v = _mm256_set1_epi32(val as i32);
    let mut ptr = out.as_mut_ptr();
    let blocks = out.len() / 128;
    for _ in 0..blocks {
        _mm256_storeu_si256(ptr as *mut __m256i, v);
        _mm256_storeu_si256(ptr.add(32) as *mut __m256i, v);
        _mm256_storeu_si256(ptr.add(64) as *mut __m256i, v);
        _mm256_storeu_si256(ptr.add(96) as *mut __m256i, v);
        ptr = ptr.add(128);
    }
    let rem = &mut out[blocks * 128..];
    let chunks32 = rem.len() / 32;
    for i in 0..chunks32 {
        _mm256_storeu_si256(rem.as_mut_ptr().add(i * 32) as *mut __m256i, v);
    }
    let b = val.to_le_bytes();
    for c in rem[chunks32 * 32..].chunks_exact_mut(4) {
        c.copy_from_slice(&b);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fill_u64_avx2(val: u64, out: &mut [u8]) {
    use std::arch::x86_64::*;
    let v = _mm256_set1_epi64x(val as i64);
    let mut ptr = out.as_mut_ptr();
    let blocks = out.len() / 128;
    for _ in 0..blocks {
        _mm256_storeu_si256(ptr as *mut __m256i, v);
        _mm256_storeu_si256(ptr.add(32) as *mut __m256i, v);
        _mm256_storeu_si256(ptr.add(64) as *mut __m256i, v);
        _mm256_storeu_si256(ptr.add(96) as *mut __m256i, v);
        ptr = ptr.add(128);
    }
    let rem = &mut out[blocks * 128..];
    let chunks32 = rem.len() / 32;
    for i in 0..chunks32 {
        _mm256_storeu_si256(rem.as_mut_ptr().add(i * 32) as *mut __m256i, v);
    }
    let b = val.to_le_bytes();
    for c in rem[chunks32 * 32..].chunks_exact_mut(8) {
        c.copy_from_slice(&b);
    }
}

thread_local! {
    static ZSTD_CCTX: RefCell<Option<(i32, zstd::bulk::Compressor<'static>)>> =
        const { RefCell::new(None) };
    static ZSTD_DCTX: RefCell<Option<zstd::bulk::Decompressor<'static>>> =
        const { RefCell::new(None) };
}

/// Compresses `raw` using a thread-local reusable `ZSTD_CCtx` (avoids 1-3 MiB alloc/free per frame).
pub(crate) fn zstd_compress_tls(raw: &[u8], level: i32) -> std::io::Result<Vec<u8>> {
    ZSTD_CCTX.with(|cell| {
        let mut slot = cell.borrow_mut();
        let needs_new = !matches!(slot.as_ref(), Some((lvl, _)) if *lvl == level);
        if needs_new {
            *slot = Some((level, zstd::bulk::Compressor::new(level)?));
        }
        slot.as_mut().unwrap().1.compress(raw)
    })
}

/// Decompresses a single zstd frame using a thread-local reusable `ZSTD_DCtx`.
pub(crate) fn zstd_decompress_tls(stored: &[u8], capacity: usize) -> std::io::Result<Vec<u8>> {
    ZSTD_DCTX.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(zstd::bulk::Decompressor::new()?);
        }
        slot.as_mut().unwrap().decompress(stored, capacity)
    })
}

/// Decompresses a single zstd frame directly into `dst` using a thread-local reusable `ZSTD_DCtx`.
pub(crate) fn zstd_decompress_to_slice_tls(
    stored: &[u8],
    dst: &mut [u8],
) -> std::io::Result<usize> {
    ZSTD_DCTX.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(zstd::bulk::Decompressor::new()?);
        }
        slot.as_mut().unwrap().decompress_to_buffer(stored, dst)
    })
}

// =============================================================================
// BITPACK Codec (Contract 1 §3.4 Rev 10 — SIMD-BP128 + FOR + w=0 + 63-bit deltas)
// =============================================================================

/// Bit 6 of `BITPACK` `codec_param`: ZigZag encoding for signed integers (when `!for_mode`).
pub const BITPACK_FLAG_ZIGZAG: u8 = 1 << 6;
/// Bit 7 of `BITPACK` `codec_param`: Frame-of-Reference (`8`-byte LE `base: u64` prefix,
/// followed by unsigned `delta = val.wrapping_sub(base)` packed at `bit_width ∈ 0..=63`).
pub const BITPACK_FLAG_FOR: u8 = 1 << 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitpackParam {
    /// Packed delta/value width in bits (`0..=63`).
    /// - `bit_width == 0 && !for_mode`: per-frame adaptive (ONLY valid on `ColumnDescriptor.codec_param` for framed BITPACK).
    /// - `bit_width == 0 && for_mode`: constant frame/row (8-byte LE `base`, 0 packed payload bytes).
    pub bit_width: u8,
    pub zigzag: bool,
    pub for_mode: bool,
}

impl BitpackParam {
    pub fn from_wire(byte: u8) -> Ldv2Result<Self> {
        let for_mode = (byte & BITPACK_FLAG_FOR) != 0;
        let zigzag = (byte & BITPACK_FLAG_ZIGZAG) != 0;
        let bit_width = byte & 0x3F;
        if for_mode && zigzag {
            return Err(Ldv2Error::InvalidFormat(format!(
                "BITPACK codec_param cannot set both FOR and ZIGZAG: {byte:#04x}"
            )));
        }
        Ok(Self {
            bit_width,
            zigzag,
            for_mode,
        })
    }

    pub const fn to_wire(self) -> u8 {
        (self.bit_width & 0x3F) | ((self.zigzag as u8) << 6) | ((self.for_mode as u8) << 7)
    }

    /// Validates `(dtype_id, bit_width, zigzag, for_mode)` against the normative Contract 1 Rev 10 table.
    /// `allow_adaptive_zero` is true ONLY for `ColumnDescriptor.codec_param` on framed BITPACK.
    pub fn validate_for_dtype(self, dtype_id: u16, allow_adaptive_zero: bool) -> Ldv2Result<()> {
        if !is_integer_or_timestamp(dtype_id) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "BITPACK forbidden for non-integer dtype {dtype_id}"
            )));
        }
        if self.for_mode && self.zigzag {
            return Err(Ldv2Error::InvalidFormat(
                "BITPACK ZIGZAG forbidden when FOR is enabled".into(),
            ));
        }
        if is_unsigned_int(dtype_id) && self.zigzag {
            return Err(Ldv2Error::InvalidFormat(format!(
                "BITPACK ZIGZAG forbidden for unsigned dtype {dtype_id}"
            )));
        }
        if self.bit_width == 0 {
            if self.for_mode || allow_adaptive_zero {
                return Ok(());
            }
            return Err(Ldv2Error::InvalidFormat(
                "BITPACK bit_width == 0 without FOR forbidden here".into(),
            ));
        }
        let type_bits = (primitive_byte_width(dtype_id).unwrap() * 8) as u8;
        let max_w = if self.for_mode {
            type_bits.min(63)
        } else if is_signed_int_or_ts(dtype_id) && !self.zigzag {
            (type_bits - 1).min(63)
        } else {
            type_bits.min(63)
        };
        if self.bit_width > max_w {
            return Err(Ldv2Error::InvalidFormat(format!(
                "BITPACK bit_width {} exceeds max {} for dtype {} (zigzag={}, for={})",
                self.bit_width, max_w, dtype_id, self.zigzag, self.for_mode
            )));
        }
        Ok(())
    }
}

#[inline]
const fn bit_mask(w: u8) -> u64 {
    if w >= 64 {
        u64::MAX
    } else if w == 0 {
        0
    } else {
        (1u64 << w) - 1
    }
}

#[inline]
const fn zigzag_encode_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
const fn zigzag_decode_i64(u: u64) -> i64 {
    ((u >> 1) as i64) ^ -((u & 1) as i64)
}

/// Checked version of `bitpack_encoded_len`, returning `None` on `usize` overflow.
#[inline]
pub const fn checked_bitpack_encoded_len(elem_count: usize, w: u8) -> Option<usize> {
    if w == 0 || elem_count == 0 {
        Some(0)
    } else {
        elem_count.div_ceil(8).checked_mul(w as usize)
    }
}

/// Checked version of `bitpack_encoded_len_param`, returning `None` on `usize` overflow.
#[inline]
pub const fn checked_bitpack_encoded_len_param(
    elem_count: usize,
    param: BitpackParam,
) -> Option<usize> {
    let base_prefix = if param.for_mode { 8usize } else { 0usize };
    match checked_bitpack_encoded_len(elem_count, param.bit_width) {
        Some(payload) => base_prefix.checked_add(payload),
        None => None,
    }
}

/// Computes the packed payload byte length (excluding optional 8-byte FOR `base`) for
/// `elem_count` values at width `w` (`0..=63`): `0` when `w == 0`, else `ceil(elem_count / 8) * w`.
/// Note: each full 128-value SIMD-BP128 block is `16 * w == (128 / 8) * w` bytes (zero waste!).
#[inline]
pub const fn bitpack_encoded_len(elem_count: usize, w: u8) -> usize {
    if w == 0 || elem_count == 0 {
        0
    } else {
        elem_count.div_ceil(8) * (w as usize)
    }
}

/// Total wire length for `elem_count` values under `param` (includes 8-byte LE `base` when `for_mode`).
#[inline]
pub const fn bitpack_encoded_len_param(elem_count: usize, param: BitpackParam) -> usize {
    let base_prefix = if param.for_mode { 8 } else { 0 };
    base_prefix + bitpack_encoded_len(elem_count, param.bit_width)
}

/// Packs 128 `u32` values (each `< 2^w`, `1 <= w <= 32`) into `16 * w` bytes using Lemire
/// SIMD-BP128 4-lane interleaved `u32x4` layout (zero cross-lane shuffles on NEON & AVX2).
#[inline]
fn pack_bp128_u32(vals: &[u32; 128], w: u8, out: &mut [u8]) {
    let wu = w as u32;
    debug_assert_eq!(out.len(), 16 * (w as usize));
    match w {
        32 => {
            for (dst, &v) in out.chunks_exact_mut(4).zip(vals.iter()) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            return;
        }
        16 => {
            for (k, dst) in out.chunks_exact_mut(16).enumerate() {
                let b = k * 8;
                for l in 0..4 {
                    let v0 = vals[b + l] as u16;
                    let v1 = vals[b + 4 + l] as u16;
                    let packed = (v0 as u32) | ((v1 as u32) << 16);
                    dst[l * 4..l * 4 + 4].copy_from_slice(&packed.to_le_bytes());
                }
            }
            return;
        }
        8 => {
            for (k, dst) in out.chunks_exact_mut(16).enumerate() {
                let b = k * 16;
                for l in 0..4 {
                    let packed = (vals[b + l])
                        | (vals[b + 4 + l] << 8)
                        | (vals[b + 8 + l] << 16)
                        | (vals[b + 12 + l] << 24);
                    dst[l * 4..l * 4 + 4].copy_from_slice(&packed.to_le_bytes());
                }
            }
            return;
        }
        4 => {
            for (k, dst) in out.chunks_exact_mut(16).enumerate() {
                let b = k * 32;
                for l in 0..4 {
                    let mut packed = 0u32;
                    for g in 0..8 {
                        packed |= (vals[b + g * 4 + l] & 0xF) << (g * 4);
                    }
                    dst[l * 4..l * 4 + 4].copy_from_slice(&packed.to_le_bytes());
                }
            }
            return;
        }
        _ => {}
    }
    let mut cur = [0u32; 4];
    let mut bit_pos: u32 = 0;
    let mut word_idx: usize = 0;
    for k in 0..32usize {
        let base = k * 4;
        let v = [vals[base], vals[base + 1], vals[base + 2], vals[base + 3]];
        cur[0] |= v[0] << bit_pos;
        cur[1] |= v[1] << bit_pos;
        cur[2] |= v[2] << bit_pos;
        cur[3] |= v[3] << bit_pos;
        bit_pos += wu;
        if bit_pos >= 32 {
            let off = word_idx * 16;
            out[off..off + 4].copy_from_slice(&cur[0].to_le_bytes());
            out[off + 4..off + 8].copy_from_slice(&cur[1].to_le_bytes());
            out[off + 8..off + 12].copy_from_slice(&cur[2].to_le_bytes());
            out[off + 12..off + 16].copy_from_slice(&cur[3].to_le_bytes());
            word_idx += 1;
            bit_pos -= 32;
            if bit_pos > 0 {
                let shift = wu - bit_pos;
                cur[0] = v[0] >> shift;
                cur[1] = v[1] >> shift;
                cur[2] = v[2] >> shift;
                cur[3] = v[3] >> shift;
            } else {
                cur = [0u32; 4];
            }
        }
    }
    debug_assert_eq!(word_idx, w as usize);
    debug_assert_eq!(bit_pos, 0);
}

/// Unpacks 128 `u32` values from `16 * w` bytes (`1 <= w <= 32`) in SIMD-BP128 4-lane layout.
#[inline]
fn unpack_bp128_u32(inp: &[u8], w: u8, out: &mut [u32; 128]) {
    let wu = w as u32;
    debug_assert_eq!(inp.len(), 16 * (w as usize));
    match w {
        32 => {
            for (dst, src) in out.iter_mut().zip(inp.chunks_exact(4)) {
                *dst = u32::from_le_bytes(src.try_into().unwrap());
            }
            return;
        }
        16 => {
            for (k, src) in inp.chunks_exact(16).enumerate() {
                let b = k * 8;
                let w0 = u32::from_le_bytes(src[0..4].try_into().unwrap());
                let w1 = u32::from_le_bytes(src[4..8].try_into().unwrap());
                let w2 = u32::from_le_bytes(src[8..12].try_into().unwrap());
                let w3 = u32::from_le_bytes(src[12..16].try_into().unwrap());
                out[b] = w0 & 0xFFFF;
                out[b + 1] = w1 & 0xFFFF;
                out[b + 2] = w2 & 0xFFFF;
                out[b + 3] = w3 & 0xFFFF;
                out[b + 4] = w0 >> 16;
                out[b + 5] = w1 >> 16;
                out[b + 6] = w2 >> 16;
                out[b + 7] = w3 >> 16;
            }
            return;
        }
        8 => {
            for (k, src) in inp.chunks_exact(16).enumerate() {
                let b = k * 16;
                let w0 = u32::from_le_bytes(src[0..4].try_into().unwrap());
                let w1 = u32::from_le_bytes(src[4..8].try_into().unwrap());
                let w2 = u32::from_le_bytes(src[8..12].try_into().unwrap());
                let w3 = u32::from_le_bytes(src[12..16].try_into().unwrap());
                out[b] = w0 & 0xFF;
                out[b + 1] = w1 & 0xFF;
                out[b + 2] = w2 & 0xFF;
                out[b + 3] = w3 & 0xFF;
                out[b + 4] = (w0 >> 8) & 0xFF;
                out[b + 5] = (w1 >> 8) & 0xFF;
                out[b + 6] = (w2 >> 8) & 0xFF;
                out[b + 7] = (w3 >> 8) & 0xFF;
                out[b + 8] = (w0 >> 16) & 0xFF;
                out[b + 9] = (w1 >> 16) & 0xFF;
                out[b + 10] = (w2 >> 16) & 0xFF;
                out[b + 11] = (w3 >> 16) & 0xFF;
                out[b + 12] = w0 >> 24;
                out[b + 13] = w1 >> 24;
                out[b + 14] = w2 >> 24;
                out[b + 15] = w3 >> 24;
            }
            return;
        }
        4 => {
            for (k, src) in inp.chunks_exact(16).enumerate() {
                let b = k * 32;
                let w0 = u32::from_le_bytes(src[0..4].try_into().unwrap());
                let w1 = u32::from_le_bytes(src[4..8].try_into().unwrap());
                let w2 = u32::from_le_bytes(src[8..12].try_into().unwrap());
                let w3 = u32::from_le_bytes(src[12..16].try_into().unwrap());
                for g in 0..8 {
                    let sh = g * 4;
                    out[b + g * 4] = (w0 >> sh) & 0xF;
                    out[b + g * 4 + 1] = (w1 >> sh) & 0xF;
                    out[b + g * 4 + 2] = (w2 >> sh) & 0xF;
                    out[b + g * 4 + 3] = (w3 >> sh) & 0xF;
                }
            }
            return;
        }
        _ => {}
    }
    let mask = ((1u64 << w) - 1) as u32;
    let load_word = |idx: usize| -> [u32; 4] {
        let off = idx * 16;
        [
            u32::from_le_bytes(inp[off..off + 4].try_into().unwrap()),
            u32::from_le_bytes(inp[off + 4..off + 8].try_into().unwrap()),
            u32::from_le_bytes(inp[off + 8..off + 12].try_into().unwrap()),
            u32::from_le_bytes(inp[off + 12..off + 16].try_into().unwrap()),
        ]
    };
    let mut cur = load_word(0);
    let mut bit_pos: u32 = 0;
    let mut word_idx: usize = 1;
    for k in 0..32usize {
        let base = k * 4;
        if bit_pos + wu <= 32 {
            out[base] = (cur[0] >> bit_pos) & mask;
            out[base + 1] = (cur[1] >> bit_pos) & mask;
            out[base + 2] = (cur[2] >> bit_pos) & mask;
            out[base + 3] = (cur[3] >> bit_pos) & mask;
            bit_pos += wu;
            if bit_pos == 32 && k < 31 {
                cur = load_word(word_idx);
                word_idx += 1;
                bit_pos = 0;
            }
        } else {
            let lo_bits = 32 - bit_pos;
            let next = load_word(word_idx);
            word_idx += 1;
            out[base] = ((cur[0] >> bit_pos) | (next[0] << lo_bits)) & mask;
            out[base + 1] = ((cur[1] >> bit_pos) | (next[1] << lo_bits)) & mask;
            out[base + 2] = ((cur[2] >> bit_pos) | (next[2] << lo_bits)) & mask;
            out[base + 3] = ((cur[3] >> bit_pos) | (next[3] << lo_bits)) & mask;
            cur = next;
            bit_pos = wu - lo_bits;
        }
    }
    debug_assert_eq!(word_idx, w as usize);
}

/// Packs 128 `u64` values (`33 <= w <= 63`) into `16 * w` bytes using 2-lane interleaved `u64x2`
/// SIMD-BP128-64 layout (exact `16 * w` bytes, zero padding).
#[inline]
fn pack_bp128_u64(vals: &[u64; 128], w: u8, out: &mut [u8]) {
    let wu = w as u32;
    debug_assert_eq!(out.len(), 16 * (w as usize));
    let mut cur = [0u64; 2];
    let mut bit_pos: u32 = 0;
    let mut word_idx: usize = 0;
    for k in 0..64usize {
        let base = k * 2;
        let v = [vals[base], vals[base + 1]];
        cur[0] |= v[0] << bit_pos;
        cur[1] |= v[1] << bit_pos;
        bit_pos += wu;
        if bit_pos >= 64 {
            let off = word_idx * 16;
            out[off..off + 8].copy_from_slice(&cur[0].to_le_bytes());
            out[off + 8..off + 16].copy_from_slice(&cur[1].to_le_bytes());
            word_idx += 1;
            bit_pos -= 64;
            if bit_pos > 0 {
                let shift = wu - bit_pos;
                cur[0] = v[0] >> shift;
                cur[1] = v[1] >> shift;
            } else {
                cur = [0u64; 2];
            }
        }
    }
    debug_assert_eq!(word_idx, w as usize);
    debug_assert_eq!(bit_pos, 0);
}

/// Unpacks 128 `u64` values from `16 * w` bytes (`33 <= w <= 63`) in SIMD-BP128-64 2-lane layout.
#[inline]
fn unpack_bp128_u64(inp: &[u8], w: u8, out: &mut [u64; 128]) {
    let wu = w as u32;
    debug_assert_eq!(inp.len(), 16 * (w as usize));
    let mask = bit_mask(w);
    let load_word = |idx: usize| -> [u64; 2] {
        let off = idx * 16;
        [
            u64::from_le_bytes(inp[off..off + 8].try_into().unwrap()),
            u64::from_le_bytes(inp[off + 8..off + 16].try_into().unwrap()),
        ]
    };
    let mut cur = load_word(0);
    let mut bit_pos: u32 = 0;
    let mut word_idx: usize = 1;
    for k in 0..64usize {
        let base = k * 2;
        if bit_pos + wu <= 64 {
            out[base] = (cur[0] >> bit_pos) & mask;
            out[base + 1] = (cur[1] >> bit_pos) & mask;
            bit_pos += wu;
            if bit_pos == 64 && k < 63 {
                cur = load_word(word_idx);
                word_idx += 1;
                bit_pos = 0;
            }
        } else {
            let lo_bits = 64 - bit_pos;
            let next = load_word(word_idx);
            word_idx += 1;
            out[base] = ((cur[0] >> bit_pos) | (next[0] << lo_bits)) & mask;
            out[base + 1] = ((cur[1] >> bit_pos) | (next[1] << lo_bits)) & mask;
            cur = next;
            bit_pos = wu - lo_bits;
        }
    }
    debug_assert_eq!(word_idx, w as usize);
}

/// Packs 8 `u32` tail values (`1 <= w <= 32`) into `w` bytes (LSB-first) via SWAR `u128`.
#[inline]
fn pack_block8_u32(vals: &[u32; 8], w: u8, out: &mut [u8]) {
    let w_usize = w as usize;
    debug_assert_eq!(out.len(), w_usize);
    match w {
        8 => {
            for k in 0..8 {
                out[k] = vals[k] as u8;
            }
        }
        16 => {
            for k in 0..8 {
                let b = (vals[k] as u16).to_le_bytes();
                out[k * 2] = b[0];
                out[k * 2 + 1] = b[1];
            }
        }
        32 => {
            for k in 0..8 {
                out[k * 4..k * 4 + 4].copy_from_slice(&vals[k].to_le_bytes());
            }
        }
        1..=15 => {
            let wu = w as u32;
            let acc: u128 = (vals[0] as u128)
                | ((vals[1] as u128) << wu)
                | ((vals[2] as u128) << (wu * 2))
                | ((vals[3] as u128) << (wu * 3))
                | ((vals[4] as u128) << (wu * 4))
                | ((vals[5] as u128) << (wu * 5))
                | ((vals[6] as u128) << (wu * 6))
                | ((vals[7] as u128) << (wu * 7));
            out.copy_from_slice(&acc.to_le_bytes()[..w_usize]);
        }
        17..=31 => {
            let wu = w as u32;
            let lower: u128 = (vals[0] as u128)
                | ((vals[1] as u128) << wu)
                | ((vals[2] as u128) << (wu * 2))
                | ((vals[3] as u128) << (wu * 3));
            let upper: u128 = (vals[4] as u128)
                | ((vals[5] as u128) << wu)
                | ((vals[6] as u128) << (wu * 2))
                | ((vals[7] as u128) << (wu * 3));
            let shift = wu * 4;
            let lo = lower | (upper << shift);
            let hi = upper >> (128 - shift);
            out[..16].copy_from_slice(&lo.to_le_bytes());
            out[16..].copy_from_slice(&hi.to_le_bytes()[..(w_usize - 16)]);
        }
        _ => unreachable!("pack_block8_u32 called with w outside 1..=32"),
    }
}

/// Unpacks 8 `u32` tail values from `w` bytes (`1 <= w <= 32`) via SWAR `u128`.
#[inline]
fn unpack_block8_u32(inp: &[u8], w: u8, out: &mut [u32; 8]) {
    let w_usize = w as usize;
    debug_assert_eq!(inp.len(), w_usize);
    match w {
        8 => {
            for k in 0..8 {
                out[k] = inp[k] as u32;
            }
        }
        16 => {
            for k in 0..8 {
                out[k] = u16::from_le_bytes([inp[k * 2], inp[k * 2 + 1]]) as u32;
            }
        }
        32 => {
            for k in 0..8 {
                out[k] = u32::from_le_bytes(inp[k * 4..k * 4 + 4].try_into().unwrap());
            }
        }
        1..=15 => {
            let mut buf = [0u8; 16];
            buf[..w_usize].copy_from_slice(inp);
            let acc = u128::from_le_bytes(buf);
            let mask = ((1u64 << w) - 1) as u32;
            let wu = w as u32;
            for (k, slot) in out.iter_mut().enumerate() {
                *slot = ((acc >> (wu * k as u32)) as u32) & mask;
            }
        }
        17..=31 => {
            let lo = u128::from_le_bytes(inp[..16].try_into().unwrap());
            let mut hb = [0u8; 16];
            hb[..(w_usize - 16)].copy_from_slice(&inp[16..]);
            let hi = u128::from_le_bytes(hb);
            let wu = w as u32;
            let shift = wu * 4;
            let upper = (lo >> shift) | (hi << (128 - shift));
            let mask = ((1u64 << w) - 1) as u32;
            for k in 0..4 {
                out[k] = ((lo >> (wu * k as u32)) as u32) & mask;
                out[4 + k] = ((upper >> (wu * k as u32)) as u32) & mask;
            }
        }
        _ => unreachable!("unpack_block8_u32 called with w outside 1..=32"),
    }
}

/// Packs 8 `u64` tail values (`33 <= w <= 63`) into `w` bytes (LSB-first).
#[inline]
fn pack_block8_u64(vals: &[u64; 8], w: u8, out: &mut [u8]) {
    let wu = w as u32;
    debug_assert_eq!(out.len(), w as usize);
    let mut acc: u128 = 0;
    let mut bits: u32 = 0;
    let mut pos: usize = 0;
    for &v in vals {
        acc |= (v as u128) << bits;
        bits += wu;
        while bits >= 8 {
            out[pos] = acc as u8;
            pos += 1;
            acc >>= 8;
            bits -= 8;
        }
    }
    debug_assert_eq!(bits, 0);
    debug_assert_eq!(pos, w as usize);
}

/// Unpacks 8 `u64` tail values from `w` bytes (`33 <= w <= 63`, LSB-first).
#[inline]
fn unpack_block8_u64(inp: &[u8], w: u8, out: &mut [u64; 8]) {
    let wu = w as u32;
    let mask = bit_mask(w);
    debug_assert_eq!(inp.len(), w as usize);
    let mut acc: u128 = 0;
    let mut bits: u32 = 0;
    let mut pos: usize = 0;
    for dst in out.iter_mut() {
        while bits < wu {
            acc |= (inp[pos] as u128) << bits;
            pos += 1;
            bits += 8;
        }
        *dst = (acc as u64) & mask;
        acc >>= wu;
        bits -= wu;
    }
    debug_assert_eq!(bits, 0);
    debug_assert_eq!(pos, w as usize);
}

/// SIMD-vectorizable min/max over non-empty native little-endian unsigned integer bytes.
#[inline]
fn minmax_unsigned_le(dtype_id: u16, raw: &[u8]) -> (u64, u64) {
    match dtype_id {
        TYPE_U8 => {
            let (mut mn, mut mx) = (u8::MAX, 0u8);
            let mut chunks = raw.chunks_exact(16);
            for ch in &mut chunks {
                for &b in ch {
                    mn = mn.min(b);
                    mx = mx.max(b);
                }
            }
            for &b in chunks.remainder() {
                mn = mn.min(b);
                mx = mx.max(b);
            }
            (mn as u64, mx as u64)
        }
        TYPE_U16 => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                // SAFETY: AVX2 support was checked via `has_avx2()`.
                let (mn, mx) = unsafe { minmax_u16_avx2(raw) };
                return (mn as u64, mx as u64);
            }
            let (mut mn, mut mx) = (u16::MAX, 0u16);
            let mut chunks = raw.chunks_exact(32);
            for ch in &mut chunks {
                for c in ch.chunks_exact(2) {
                    let v = u16::from_le_bytes([c[0], c[1]]);
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            }
            for c in chunks.remainder().chunks_exact(2) {
                let v = u16::from_le_bytes([c[0], c[1]]);
                mn = mn.min(v);
                mx = mx.max(v);
            }
            (mn as u64, mx as u64)
        }
        TYPE_U32 => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                // SAFETY: AVX2 support was checked via `has_avx2()`.
                let (mn, mx) = unsafe { minmax_u32_avx2(raw) };
                return (mn as u64, mx as u64);
            }
            let (mut mn0, mut mx0) = (u32::MAX, 0u32);
            let (mut mn1, mut mx1) = (u32::MAX, 0u32);
            let mut chunks = raw.chunks_exact(32);
            for ch in &mut chunks {
                let v0 = u32::from_le_bytes(ch[0..4].try_into().unwrap());
                let v1 = u32::from_le_bytes(ch[4..8].try_into().unwrap());
                let v2 = u32::from_le_bytes(ch[8..12].try_into().unwrap());
                let v3 = u32::from_le_bytes(ch[12..16].try_into().unwrap());
                let v4 = u32::from_le_bytes(ch[16..20].try_into().unwrap());
                let v5 = u32::from_le_bytes(ch[20..24].try_into().unwrap());
                let v6 = u32::from_le_bytes(ch[24..28].try_into().unwrap());
                let v7 = u32::from_le_bytes(ch[28..32].try_into().unwrap());
                mn0 = mn0.min(v0.min(v1).min(v2).min(v3));
                mx0 = mx0.max(v0.max(v1).max(v2).max(v3));
                mn1 = mn1.min(v4.min(v5).min(v6).min(v7));
                mx1 = mx1.max(v4.max(v5).max(v6).max(v7));
            }
            let mut mn = mn0.min(mn1);
            let mut mx = mx0.max(mx1);
            for c in chunks.remainder().chunks_exact(4) {
                let v = u32::from_le_bytes(c.try_into().unwrap());
                mn = mn.min(v);
                mx = mx.max(v);
            }
            (mn as u64, mx as u64)
        }
        TYPE_U64 => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                // SAFETY: AVX2 support was checked via `has_avx2()`.
                return unsafe { minmax_u64_avx2(raw) };
            }
            let (mut mn0, mut mx0) = (u64::MAX, 0u64);
            let (mut mn1, mut mx1) = (u64::MAX, 0u64);
            let mut chunks = raw.chunks_exact(64);
            for ch in &mut chunks {
                for g in 0..2 {
                    let b = g * 32;
                    let v0 = u64::from_le_bytes(ch[b..b + 8].try_into().unwrap());
                    let v1 = u64::from_le_bytes(ch[b + 8..b + 16].try_into().unwrap());
                    let v2 = u64::from_le_bytes(ch[b + 16..b + 24].try_into().unwrap());
                    let v3 = u64::from_le_bytes(ch[b + 24..b + 32].try_into().unwrap());
                    if g == 0 {
                        mn0 = mn0.min(v0.min(v1).min(v2).min(v3));
                        mx0 = mx0.max(v0.max(v1).max(v2).max(v3));
                    } else {
                        mn1 = mn1.min(v0.min(v1).min(v2).min(v3));
                        mx1 = mx1.max(v0.max(v1).max(v2).max(v3));
                    }
                }
            }
            let mut mn = mn0.min(mn1);
            let mut mx = mx0.max(mx1);
            for c in chunks.remainder().chunks_exact(8) {
                let v = u64::from_le_bytes(c.try_into().unwrap());
                mn = mn.min(v);
                mx = mx.max(v);
            }
            (mn, mx)
        }
        _ => unreachable!("minmax_unsigned_le called on non-unsigned dtype {dtype_id}"),
    }
}

/// SIMD-vectorizable min/max over non-empty native little-endian signed integer/timestamp bytes.
#[inline]
fn minmax_signed_le(dtype_id: u16, raw: &[u8]) -> (i64, i64) {
    match dtype_id {
        TYPE_I8 => {
            let (mut mn, mut mx) = (i8::MAX, i8::MIN);
            let mut chunks = raw.chunks_exact(16);
            for ch in &mut chunks {
                for &b in ch {
                    let v = b as i8;
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            }
            for &b in chunks.remainder() {
                let v = b as i8;
                mn = mn.min(v);
                mx = mx.max(v);
            }
            (mn as i64, mx as i64)
        }
        TYPE_I16 => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                // SAFETY: AVX2 support was checked via `has_avx2()`.
                let (mn, mx) = unsafe { minmax_i16_avx2(raw) };
                return (mn as i64, mx as i64);
            }
            let (mut mn, mut mx) = (i16::MAX, i16::MIN);
            let mut chunks = raw.chunks_exact(32);
            for ch in &mut chunks {
                for c in ch.chunks_exact(2) {
                    let v = i16::from_le_bytes([c[0], c[1]]);
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            }
            for c in chunks.remainder().chunks_exact(2) {
                let v = i16::from_le_bytes([c[0], c[1]]);
                mn = mn.min(v);
                mx = mx.max(v);
            }
            (mn as i64, mx as i64)
        }
        TYPE_I32 => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                // SAFETY: AVX2 support was checked via `has_avx2()`.
                let (mn, mx) = unsafe { minmax_i32_avx2(raw) };
                return (mn as i64, mx as i64);
            }
            let (mut mn0, mut mx0) = (i32::MAX, i32::MIN);
            let (mut mn1, mut mx1) = (i32::MAX, i32::MIN);
            let mut chunks = raw.chunks_exact(32);
            for ch in &mut chunks {
                let v0 = i32::from_le_bytes(ch[0..4].try_into().unwrap());
                let v1 = i32::from_le_bytes(ch[4..8].try_into().unwrap());
                let v2 = i32::from_le_bytes(ch[8..12].try_into().unwrap());
                let v3 = i32::from_le_bytes(ch[12..16].try_into().unwrap());
                let v4 = i32::from_le_bytes(ch[16..20].try_into().unwrap());
                let v5 = i32::from_le_bytes(ch[20..24].try_into().unwrap());
                let v6 = i32::from_le_bytes(ch[24..28].try_into().unwrap());
                let v7 = i32::from_le_bytes(ch[28..32].try_into().unwrap());
                mn0 = mn0.min(v0.min(v1).min(v2).min(v3));
                mx0 = mx0.max(v0.max(v1).max(v2).max(v3));
                mn1 = mn1.min(v4.min(v5).min(v6).min(v7));
                mx1 = mx1.max(v4.max(v5).max(v6).max(v7));
            }
            let mut mn = mn0.min(mn1);
            let mut mx = mx0.max(mx1);
            for c in chunks.remainder().chunks_exact(4) {
                let v = i32::from_le_bytes(c.try_into().unwrap());
                mn = mn.min(v);
                mx = mx.max(v);
            }
            (mn as i64, mx as i64)
        }
        TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                // SAFETY: AVX2 support was checked via `has_avx2()`.
                return unsafe { minmax_i64_avx2(raw) };
            }
            let (mut mn0, mut mx0) = (i64::MAX, i64::MIN);
            let (mut mn1, mut mx1) = (i64::MAX, i64::MIN);
            let mut chunks = raw.chunks_exact(64);
            for ch in &mut chunks {
                for g in 0..2 {
                    let b = g * 32;
                    let v0 = i64::from_le_bytes(ch[b..b + 8].try_into().unwrap());
                    let v1 = i64::from_le_bytes(ch[b + 8..b + 16].try_into().unwrap());
                    let v2 = i64::from_le_bytes(ch[b + 16..b + 24].try_into().unwrap());
                    let v3 = i64::from_le_bytes(ch[b + 24..b + 32].try_into().unwrap());
                    if g == 0 {
                        mn0 = mn0.min(v0.min(v1).min(v2).min(v3));
                        mx0 = mx0.max(v0.max(v1).max(v2).max(v3));
                    } else {
                        mn1 = mn1.min(v0.min(v1).min(v2).min(v3));
                        mx1 = mx1.max(v0.max(v1).max(v2).max(v3));
                    }
                }
            }
            let mut mn = mn0.min(mn1);
            let mut mx = mx0.max(mx1);
            for c in chunks.remainder().chunks_exact(8) {
                let v = i64::from_le_bytes(c.try_into().unwrap());
                mn = mn.min(v);
                mx = mx.max(v);
            }
            (mn, mx)
        }
        _ => unreachable!("minmax_signed_le called on non-signed dtype {dtype_id}"),
    }
}

/// Auto-selects the tightest legal `BitpackParam` (evaluating both direct and FOR + `w=0` constant
/// modes up to 63-bit deltas) for native little-endian integer/timestamp bytes, or `None` if
/// values exceed the 63-bit span domain (caller falls back to `NONE`).
pub fn choose_bitpack_param(
    dtype_id: u16,
    native_bytes: &[u8],
) -> Ldv2Result<Option<BitpackParam>> {
    let elem_w = primitive_byte_width(dtype_id)
        .ok_or_else(|| Ldv2Error::InvalidArgument(format!("invalid dtype {dtype_id}")))?;
    if !is_integer_or_timestamp(dtype_id) {
        return Err(Ldv2Error::InvalidArgument(
            "BITPACK only supports integer and timestamp dtypes".into(),
        ));
    }
    if !native_bytes.len().is_multiple_of(elem_w) {
        return Err(Ldv2Error::InvalidArgument(
            "native_bytes not a multiple of element width".into(),
        ));
    }
    let count = native_bytes.len() / elem_w;
    if count == 0 {
        return Ok(Some(BitpackParam {
            bit_width: 1,
            zigzag: false,
            for_mode: false,
        }));
    }

    let type_bits = (elem_w * 8) as u8;
    let mut best: Option<BitpackParam> = None;
    let mut consider = |cand: BitpackParam| {
        if cand.validate_for_dtype(dtype_id, false).is_err() {
            return;
        }
        let cand_len = bitpack_encoded_len_param(count, cand);
        match best {
            None => best = Some(cand),
            Some(prev) => {
                let prev_len = bitpack_encoded_len_param(count, prev);
                // Strictly smaller wins; ties keep non-FOR to avoid base addition on decode.
                if cand_len < prev_len || (cand_len == prev_len && !cand.for_mode && prev.for_mode)
                {
                    best = Some(cand);
                }
            }
        }
    };

    if is_unsigned_int(dtype_id) {
        let (min_v, max_v) = minmax_unsigned_le(dtype_id, native_bytes);
        // Candidate 1: direct non-FOR unsigned
        if max_v <= bit_mask(type_bits.min(63)) {
            let w = if max_v == 0 {
                1
            } else {
                (64 - max_v.leading_zeros()) as u8
            };
            consider(BitpackParam {
                bit_width: w,
                zigzag: false,
                for_mode: false,
            });
        }
        // Candidate 2: FOR (including w=0 constant mode!)
        let span = max_v - min_v;
        if span == 0 {
            consider(BitpackParam {
                bit_width: 0,
                zigzag: false,
                for_mode: true,
            });
        } else if span <= bit_mask(type_bits.min(63)) {
            let w = (64 - span.leading_zeros()) as u8;
            consider(BitpackParam {
                bit_width: w,
                zigzag: false,
                for_mode: true,
            });
        }
    } else {
        let (min_v, max_v) = minmax_signed_le(dtype_id, native_bytes);
        // Candidate 1: non-FOR non-negative signed
        if min_v >= 0 {
            let limit = bit_mask((type_bits - 1).min(63));
            if (max_v as u64) <= limit {
                let w = if max_v == 0 {
                    1
                } else {
                    (64 - (max_v as u64).leading_zeros()) as u8
                };
                consider(BitpackParam {
                    bit_width: w,
                    zigzag: false,
                    for_mode: false,
                });
            }
        }
        // Candidate 2: non-FOR ZigZag
        let max_zz = zigzag_encode_i64(min_v).max(zigzag_encode_i64(max_v));
        if max_zz <= bit_mask(type_bits.min(63)) {
            let w = if max_zz == 0 {
                1
            } else {
                (64 - max_zz.leading_zeros()) as u8
            };
            consider(BitpackParam {
                bit_width: w,
                zigzag: true,
                for_mode: false,
            });
        }
        // Candidate 3: FOR (`delta = val.wrapping_sub(min_v)`, including w=0 constant mode!)
        let span = (max_v as u64).wrapping_sub(min_v as u64);
        if span == 0 {
            consider(BitpackParam {
                bit_width: 0,
                zigzag: false,
                for_mode: true,
            });
        } else if span <= bit_mask(type_bits.min(63)) {
            let w = (64 - span.leading_zeros()) as u8;
            consider(BitpackParam {
                bit_width: w,
                zigzag: false,
                for_mode: true,
            });
        }
    }

    Ok(best)
}

#[inline]
fn encode_payload_u32<const ELEM_W: usize, F>(
    native_bytes: &[u8],
    w: u8,
    out: &mut [u8],
    convert: F,
) -> Ldv2Result<()>
where
    F: Fn(&[u8; ELEM_W]) -> Ldv2Result<u32> + Sync,
{
    let w_usize = w as usize;
    let count = native_bytes.len() / ELEM_W;
    let full_128 = count / 128;
    let bp128_bytes = 16 * w_usize;
    let in_blk_bytes = 128 * ELEM_W;

    if full_128 >= 2048 {
        let main_in = &native_bytes[..full_128 * in_blk_bytes];
        let main_out = &mut out[..full_128 * bp128_bytes];
        install_or_run_in_ldv2_pool(|| {
            main_in
                .par_chunks_exact(in_blk_bytes)
                .with_min_len(64)
                .zip(main_out.par_chunks_exact_mut(bp128_bytes))
                .try_for_each_init(
                    || [0u32; 128],
                    |blk128, (src_blk, dst_blk)| {
                        for (dst, c) in blk128.iter_mut().zip(src_blk.chunks_exact(ELEM_W)) {
                            let arr: &[u8; ELEM_W] = c.try_into().unwrap();
                            *dst = convert(arr)?;
                        }
                        pack_bp128_u32(blk128, w, dst_blk);
                        Ok::<(), Ldv2Error>(())
                    },
                )
        })?;
    } else {
        let mut blk128 = [0u32; 128];
        let main_in = &native_bytes[..full_128 * in_blk_bytes];
        let main_out = &mut out[..full_128 * bp128_bytes];
        for (src_blk, dst_blk) in main_in
            .chunks_exact(in_blk_bytes)
            .zip(main_out.chunks_exact_mut(bp128_bytes))
        {
            for (dst, c) in blk128.iter_mut().zip(src_blk.chunks_exact(ELEM_W)) {
                let arr: &[u8; ELEM_W] = c.try_into().unwrap();
                *dst = convert(arr)?;
            }
            pack_bp128_u32(&blk128, w, dst_blk);
        }
    }

    let mut in_off = full_128 * in_blk_bytes;
    let mut out_off = full_128 * bp128_bytes;
    let rem = count - full_128 * 128;
    let full_8 = rem / 8;
    let mut blk8 = [0u32; 8];
    for _ in 0..full_8 {
        for dst in &mut blk8 {
            let arr: &[u8; ELEM_W] = native_bytes[in_off..in_off + ELEM_W].try_into().unwrap();
            *dst = convert(arr)?;
            in_off += ELEM_W;
        }
        pack_block8_u32(&blk8, w, &mut out[out_off..out_off + w_usize]);
        out_off += w_usize;
    }
    let tail = rem % 8;
    if tail > 0 {
        blk8 = [0u32; 8];
        for dst in blk8.iter_mut().take(tail) {
            let arr: &[u8; ELEM_W] = native_bytes[in_off..in_off + ELEM_W].try_into().unwrap();
            *dst = convert(arr)?;
            in_off += ELEM_W;
        }
        pack_block8_u32(&blk8, w, &mut out[out_off..out_off + w_usize]);
    }
    Ok(())
}

#[inline]
fn encode_payload_u64<F>(
    native_bytes: &[u8],
    elem_w: usize,
    w: u8,
    out: &mut [u8],
    mut convert: F,
) -> Ldv2Result<()>
where
    F: FnMut(&[u8]) -> Ldv2Result<u64>,
{
    let w_usize = w as usize;
    let count = native_bytes.len() / elem_w;
    let full_128 = count / 128;
    let mut in_off = 0usize;
    let mut out_off = 0usize;
    let mut blk128 = [0u64; 128];
    let bp128_bytes = 16 * w_usize;
    for _ in 0..full_128 {
        for dst in &mut blk128 {
            *dst = convert(&native_bytes[in_off..in_off + elem_w])?;
            in_off += elem_w;
        }
        pack_bp128_u64(&blk128, w, &mut out[out_off..out_off + bp128_bytes]);
        out_off += bp128_bytes;
    }

    let rem = count - full_128 * 128;
    let full_8 = rem / 8;
    let mut blk8 = [0u64; 8];
    for _ in 0..full_8 {
        for dst in &mut blk8 {
            *dst = convert(&native_bytes[in_off..in_off + elem_w])?;
            in_off += elem_w;
        }
        pack_block8_u64(&blk8, w, &mut out[out_off..out_off + w_usize]);
        out_off += w_usize;
    }
    let tail = rem % 8;
    if tail > 0 {
        blk8 = [0u64; 8];
        for dst in blk8.iter_mut().take(tail) {
            *dst = convert(&native_bytes[in_off..in_off + elem_w])?;
            in_off += elem_w;
        }
        pack_block8_u64(&blk8, w, &mut out[out_off..out_off + w_usize]);
    }
    Ok(())
}

/// Encodes native little-endian integer bytes directly into `out` (whose length must equal
/// `bitpack_encoded_len_param(count, param)`).
pub fn bitpack_encode_into(
    dtype_id: u16,
    param: BitpackParam,
    native_bytes: &[u8],
    out: &mut [u8],
) -> Ldv2Result<()> {
    param.validate_for_dtype(dtype_id, false)?;
    let elem_w = primitive_byte_width(dtype_id).unwrap();
    if !native_bytes.len().is_multiple_of(elem_w) {
        return Err(Ldv2Error::InvalidArgument(
            "native_bytes not aligned to elem width".into(),
        ));
    }
    let count = native_bytes.len() / elem_w;
    let expected_out = checked_bitpack_encoded_len_param(count, param)
        .ok_or_else(|| Ldv2Error::InvalidArgument("bitpack_encode_into length overflow".into()))?;
    if out.len() != expected_out {
        return Err(Ldv2Error::InvalidArgument(format!(
            "bitpack_encode_into output slice len {} != expected {expected_out}",
            out.len()
        )));
    }
    let w = param.bit_width;
    let max_val = bit_mask(w);

    if param.for_mode {
        let (base_u64, max_seen_u64): (u64, u64) = if count == 0 {
            (0, 0)
        } else if is_unsigned_int(dtype_id) {
            minmax_unsigned_le(dtype_id, native_bytes)
        } else {
            let (mn, mx) = minmax_signed_le(dtype_id, native_bytes);
            (mn as u64, mx as u64)
        };
        out[0..8].copy_from_slice(&base_u64.to_le_bytes());
        let payload = &mut out[8..];
        if w == 0 {
            // `min == max` holds iff every element in `native_bytes` equals `base_u64`.
            if count > 0 && base_u64 != max_seen_u64 {
                return Err(Ldv2Error::InvalidArgument(
                    "BITPACK FOR w=0 received non-constant values".into(),
                ));
            }
            return Ok(());
        }
        if count == 0 {
            return Ok(());
        }
        if w <= 32 {
            return match dtype_id {
                TYPE_U8 => encode_payload_u32::<1, _>(native_bytes, w, payload, |c| {
                    let delta = (c[0] as u64).wrapping_sub(base_u64);
                    if delta > max_val {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "BITPACK FOR delta {delta} exceeds {w}-bit max {max_val}"
                        )));
                    }
                    Ok(delta as u32)
                }),
                TYPE_I8 => encode_payload_u32::<1, _>(native_bytes, w, payload, |c| {
                    let delta = ((c[0] as i8 as i64) as u64).wrapping_sub(base_u64);
                    if delta > max_val {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "BITPACK FOR delta {delta} exceeds {w}-bit max {max_val}"
                        )));
                    }
                    Ok(delta as u32)
                }),
                TYPE_U16 => encode_payload_u32::<2, _>(native_bytes, w, payload, |c| {
                    let delta = (u16::from_le_bytes([c[0], c[1]]) as u64).wrapping_sub(base_u64);
                    if delta > max_val {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "BITPACK FOR delta {delta} exceeds {w}-bit max {max_val}"
                        )));
                    }
                    Ok(delta as u32)
                }),
                TYPE_I16 => encode_payload_u32::<2, _>(native_bytes, w, payload, |c| {
                    let delta =
                        ((i16::from_le_bytes([c[0], c[1]]) as i64) as u64).wrapping_sub(base_u64);
                    if delta > max_val {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "BITPACK FOR delta {delta} exceeds {w}-bit max {max_val}"
                        )));
                    }
                    Ok(delta as u32)
                }),
                TYPE_U32 => encode_payload_u32::<4, _>(native_bytes, w, payload, |c| {
                    let delta =
                        (u32::from_le_bytes(*c) as u64).wrapping_sub(base_u64);
                    if delta > max_val {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "BITPACK FOR delta {delta} exceeds {w}-bit max {max_val}"
                        )));
                    }
                    Ok(delta as u32)
                }),
                TYPE_I32 => encode_payload_u32::<4, _>(native_bytes, w, payload, |c| {
                    let delta =
                        ((i32::from_le_bytes(*c) as i64) as u64).wrapping_sub(base_u64);
                    if delta > max_val {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "BITPACK FOR delta {delta} exceeds {w}-bit max {max_val}"
                        )));
                    }
                    Ok(delta as u32)
                }),
                TYPE_U64 => encode_payload_u32::<8, _>(native_bytes, w, payload, |c| {
                    let delta = u64::from_le_bytes(*c).wrapping_sub(base_u64);
                    if delta > max_val {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "BITPACK FOR delta {delta} exceeds {w}-bit max {max_val}"
                        )));
                    }
                    Ok(delta as u32)
                }),
                TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
                    encode_payload_u32::<8, _>(native_bytes, w, payload, |c| {
                        let delta = (i64::from_le_bytes(*c) as u64).wrapping_sub(base_u64);
                        if delta > max_val {
                            return Err(Ldv2Error::InvalidArgument(format!(
                                "BITPACK FOR delta {delta} exceeds {w}-bit max {max_val}"
                            )));
                        }
                        Ok(delta as u32)
                    })
                }
                _ => unreachable!(),
            };
        } else {
            return encode_payload_u64(native_bytes, elem_w, w, payload, |c| {
                let raw_u64 = if is_unsigned_int(dtype_id) {
                    read_unsigned_le(dtype_id, c)
                } else {
                    read_signed_le(dtype_id, c) as u64
                };
                let delta = raw_u64.wrapping_sub(base_u64);
                if delta > max_val {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "BITPACK FOR delta {delta} exceeds {w}-bit max {max_val}"
                    )));
                }
                Ok(delta)
            });
        }
    }

    if count == 0 {
        return Ok(());
    }

    if w <= 32 {
        let max_u32 = max_val as u32;
        match (dtype_id, param.zigzag) {
            (TYPE_U8, _) => encode_payload_u32::<1, _>(native_bytes, w, out, |c| {
                let v = c[0] as u32;
                if v > max_u32 {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "BITPACK value {v} exceeds {w}-bit max {max_u32}"
                    )));
                }
                Ok(v)
            }),
            (TYPE_U16, _) => encode_payload_u32::<2, _>(native_bytes, w, out, |c| {
                let v = u16::from_le_bytes(*c) as u32;
                if v > max_u32 {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "BITPACK value {v} exceeds {w}-bit max {max_u32}"
                    )));
                }
                Ok(v)
            }),
            (TYPE_U32, _) => encode_payload_u32::<4, _>(native_bytes, w, out, |c| {
                let v = u32::from_le_bytes(*c);
                if v > max_u32 {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "BITPACK value {v} exceeds {w}-bit max {max_u32}"
                    )));
                }
                Ok(v)
            }),
            (TYPE_U64, _) => encode_payload_u32::<8, _>(native_bytes, w, out, |c| {
                let v = u64::from_le_bytes(*c);
                if v > max_val {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "BITPACK value {v} exceeds {w}-bit max {max_val}"
                    )));
                }
                Ok(v as u32)
            }),
            (TYPE_I8, false) => encode_payload_u32::<1, _>(native_bytes, w, out, |c| {
                let v = c[0] as i8 as i64;
                if v < 0 || (v as u64) > max_val {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "signed BITPACK unsigned-mode value {v} out of range 0..={max_val}"
                    )));
                }
                Ok(v as u32)
            }),
            (TYPE_I16, false) => encode_payload_u32::<2, _>(native_bytes, w, out, |c| {
                let v = i16::from_le_bytes(*c) as i64;
                if v < 0 || (v as u64) > max_val {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "signed BITPACK unsigned-mode value {v} out of range 0..={max_val}"
                    )));
                }
                Ok(v as u32)
            }),
            (TYPE_I32, false) => encode_payload_u32::<4, _>(native_bytes, w, out, |c| {
                let v = i32::from_le_bytes(*c) as i64;
                if v < 0 || (v as u64) > max_val {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "signed BITPACK unsigned-mode value {v} out of range 0..={max_val}"
                    )));
                }
                Ok(v as u32)
            }),
            (TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS, false) => {
                encode_payload_u32::<8, _>(native_bytes, w, out, |c| {
                    let v = i64::from_le_bytes(*c);
                    if v < 0 || (v as u64) > max_val {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "signed BITPACK unsigned-mode value {v} out of range 0..={max_val}"
                        )));
                    }
                    Ok(v as u32)
                })
            }
            (TYPE_I8, true) => encode_payload_u32::<1, _>(native_bytes, w, out, |c| {
                let v = c[0] as i8 as i64;
                let zz = zigzag_encode_i64(v);
                if zz > max_val {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "signed BITPACK zigzag({v})={zz} exceeds {w}-bit max {max_val}"
                    )));
                }
                Ok(zz as u32)
            }),
            (TYPE_I16, true) => encode_payload_u32::<2, _>(native_bytes, w, out, |c| {
                let v = i16::from_le_bytes(*c) as i64;
                let zz = zigzag_encode_i64(v);
                if zz > max_val {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "signed BITPACK zigzag({v})={zz} exceeds {w}-bit max {max_val}"
                    )));
                }
                Ok(zz as u32)
            }),
            (TYPE_I32, true) => encode_payload_u32::<4, _>(native_bytes, w, out, |c| {
                let v = i32::from_le_bytes(*c) as i64;
                let zz = zigzag_encode_i64(v);
                if zz > max_val {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "signed BITPACK zigzag({v})={zz} exceeds {w}-bit max {max_val}"
                    )));
                }
                Ok(zz as u32)
            }),
            (TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS, true) => {
                encode_payload_u32::<8, _>(native_bytes, w, out, |c| {
                    let v = i64::from_le_bytes(*c);
                    let zz = zigzag_encode_i64(v);
                    if zz > max_val {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "signed BITPACK zigzag({v})={zz} exceeds {w}-bit max {max_val}"
                        )));
                    }
                    Ok(zz as u32)
                })
            }
            _ => unreachable!(),
        }
    } else {
        match (dtype_id, param.zigzag) {
            (TYPE_U64, _) => encode_payload_u64(native_bytes, 8, w, out, |c| {
                let v = u64::from_le_bytes(c.try_into().unwrap());
                if v > max_val {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "BITPACK value {v} exceeds {w}-bit max {max_val}"
                    )));
                }
                Ok(v)
            }),
            (TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS, false) => {
                encode_payload_u64(native_bytes, 8, w, out, |c| {
                    let v = i64::from_le_bytes(c.try_into().unwrap());
                    if v < 0 || (v as u64) > max_val {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "signed BITPACK unsigned-mode value {v} out of range 0..={max_val}"
                        )));
                    }
                    Ok(v as u64)
                })
            }
            (TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS, true) => {
                encode_payload_u64(native_bytes, 8, w, out, |c| {
                    let v = i64::from_le_bytes(c.try_into().unwrap());
                    let zz = zigzag_encode_i64(v);
                    if zz > max_val {
                        return Err(Ldv2Error::InvalidArgument(format!(
                            "signed BITPACK zigzag({v})={zz} exceeds {w}-bit max {max_val}"
                        )));
                    }
                    Ok(zz)
                })
            }
            _ => unreachable!("w > 32 validated to 64-bit integer dtypes"),
        }
    }
}

/// Encodes native little-endian integer bytes into Contract 1 Rev 10 BITPACK wire format.
pub fn bitpack_encode(
    dtype_id: u16,
    param: BitpackParam,
    native_bytes: &[u8],
) -> Ldv2Result<Vec<u8>> {
    param.validate_for_dtype(dtype_id, false)?;
    let elem_w = primitive_byte_width(dtype_id).unwrap();
    if !native_bytes.len().is_multiple_of(elem_w) {
        return Err(Ldv2Error::InvalidArgument(
            "native_bytes not aligned to elem width".into(),
        ));
    }
    let count = native_bytes.len() / elem_w;
    let out_len = checked_bitpack_encoded_len_param(count, param)
        .ok_or_else(|| Ldv2Error::InvalidArgument("bitpack_encode length overflow".into()))?;
    let mut out = vec![0u8; out_len];
    bitpack_encode_into(dtype_id, param, native_bytes, &mut out)?;
    Ok(out)
}

#[inline]
fn decode_payload_u32<const ELEM_W: usize, F>(
    packed: &[u8],
    w: u8,
    elem_count: usize,
    out: &mut [u8],
    emit: F,
) -> Ldv2Result<()>
where
    F: Fn(u32, &mut [u8]) + Sync,
{
    let w_usize = w as usize;
    let full_128 = elem_count / 128;
    let bp128_bytes = 16 * w_usize;
    let out_blk_bytes = 128 * ELEM_W;

    if full_128 >= 2048 {
        let main_in = &packed[..full_128 * bp128_bytes];
        let main_out = &mut out[..full_128 * out_blk_bytes];
        install_or_run_in_ldv2_pool(|| {
            main_in
                .par_chunks_exact(bp128_bytes)
                .with_min_len(64)
                .zip(main_out.par_chunks_exact_mut(out_blk_bytes))
                .for_each_init(
                    || [0u32; 128],
                    |blk128, (inp_blk, dst_blk)| {
                        unpack_bp128_u32(inp_blk, w, blk128);
                        for (&v, dst) in blk128.iter().zip(dst_blk.chunks_exact_mut(ELEM_W)) {
                            emit(v, dst);
                        }
                    },
                );
        });
    } else {
        let mut blk128 = [0u32; 128];
        let main_in = &packed[..full_128 * bp128_bytes];
        let main_out = &mut out[..full_128 * out_blk_bytes];
        for (inp_blk, dst_blk) in main_in
            .chunks_exact(bp128_bytes)
            .zip(main_out.chunks_exact_mut(out_blk_bytes))
        {
            unpack_bp128_u32(inp_blk, w, &mut blk128);
            for (&v, dst) in blk128.iter().zip(dst_blk.chunks_exact_mut(ELEM_W)) {
                emit(v, dst);
            }
        }
    }

    let mut in_off = full_128 * bp128_bytes;
    let mut out_off = full_128 * out_blk_bytes;
    let rem = elem_count - full_128 * 128;
    let full_8 = rem / 8;
    let mut blk8 = [0u32; 8];
    for _ in 0..full_8 {
        unpack_block8_u32(&packed[in_off..in_off + w_usize], w, &mut blk8);
        in_off += w_usize;
        for &v in &blk8 {
            emit(v, &mut out[out_off..out_off + ELEM_W]);
            out_off += ELEM_W;
        }
    }

    let tail = rem % 8;
    if tail > 0 {
        unpack_block8_u32(&packed[in_off..in_off + w_usize], w, &mut blk8);
        for &pad in &blk8[tail..] {
            if pad != 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "non-zero trailing padding bits in BITPACK block".into(),
                ));
            }
        }
        for &v in &blk8[..tail] {
            emit(v, &mut out[out_off..out_off + ELEM_W]);
            out_off += ELEM_W;
        }
    }
    Ok(())
}

#[inline]
fn decode_payload_u64<const ELEM_W: usize, F>(
    packed: &[u8],
    w: u8,
    elem_count: usize,
    out: &mut [u8],
    emit: F,
) -> Ldv2Result<()>
where
    F: Fn(u64, &mut [u8]) + Sync,
{
    let w_usize = w as usize;
    let full_128 = elem_count / 128;
    let bp128_bytes = 16 * w_usize;
    let out_blk_bytes = 128 * ELEM_W;

    if full_128 >= 2048 {
        let main_in = &packed[..full_128 * bp128_bytes];
        let main_out = &mut out[..full_128 * out_blk_bytes];
        install_or_run_in_ldv2_pool(|| {
            main_in
                .par_chunks_exact(bp128_bytes)
                .with_min_len(64)
                .zip(main_out.par_chunks_exact_mut(out_blk_bytes))
                .for_each_init(
                    || [0u64; 128],
                    |blk128, (inp_blk, dst_blk)| {
                        unpack_bp128_u64(inp_blk, w, blk128);
                        for (&v, dst) in blk128.iter().zip(dst_blk.chunks_exact_mut(ELEM_W)) {
                            emit(v, dst);
                        }
                    },
                );
        });
    } else {
        let mut blk128 = [0u64; 128];
        let main_in = &packed[..full_128 * bp128_bytes];
        let main_out = &mut out[..full_128 * out_blk_bytes];
        for (inp_blk, dst_blk) in main_in
            .chunks_exact(bp128_bytes)
            .zip(main_out.chunks_exact_mut(out_blk_bytes))
        {
            unpack_bp128_u64(inp_blk, w, &mut blk128);
            for (&v, dst) in blk128.iter().zip(dst_blk.chunks_exact_mut(ELEM_W)) {
                emit(v, dst);
            }
        }
    }

    let mut in_off = full_128 * bp128_bytes;
    let mut out_off = full_128 * out_blk_bytes;

    let rem = elem_count - full_128 * 128;
    let full_8 = rem / 8;
    let mut blk8 = [0u64; 8];
    for _ in 0..full_8 {
        unpack_block8_u64(&packed[in_off..in_off + w_usize], w, &mut blk8);
        in_off += w_usize;
        for &v in &blk8 {
            emit(v, &mut out[out_off..out_off + ELEM_W]);
            out_off += ELEM_W;
        }
    }

    let tail = rem % 8;
    if tail > 0 {
        unpack_block8_u64(&packed[in_off..in_off + w_usize], w, &mut blk8);
        for &pad in &blk8[tail..] {
            if pad != 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "non-zero trailing padding bits in BITPACK block".into(),
                ));
            }
        }
        for &v in &blk8[..tail] {
            emit(v, &mut out[out_off..out_off + ELEM_W]);
            out_off += ELEM_W;
        }
    }
    Ok(())
}

#[inline]
fn fill_elem_le(dtype_id: u16, raw_u64: u64, out: &mut [u8]) {
    match dtype_id {
        TYPE_U8 | TYPE_I8 => out.fill(raw_u64 as u8),
        TYPE_U16 | TYPE_I16 => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                // SAFETY: AVX2 support was checked via `has_avx2()`.
                unsafe { fill_u16_avx2(raw_u64 as u16, out) };
                return;
            }
            let b = (raw_u64 as u16).to_le_bytes();
            for chunk in out.chunks_exact_mut(2) {
                chunk.copy_from_slice(&b);
            }
        }
        TYPE_U32 | TYPE_I32 => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                // SAFETY: AVX2 support was checked via `has_avx2()`.
                unsafe { fill_u32_avx2(raw_u64 as u32, out) };
                return;
            }
            let b = (raw_u64 as u32).to_le_bytes();
            for chunk in out.chunks_exact_mut(4) {
                chunk.copy_from_slice(&b);
            }
        }
        TYPE_U64 | TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                // SAFETY: AVX2 support was checked via `has_avx2()`.
                unsafe { fill_u64_avx2(raw_u64, out) };
                return;
            }
            let b = raw_u64.to_le_bytes();
            for chunk in out.chunks_exact_mut(8) {
                chunk.copy_from_slice(&b);
            }
        }
        _ => unreachable!(),
    }
}

/// Decodes BITPACK bytes directly into `out` (`out.len() == elem_count * elem_w`).
/// Enforces zero trailing padding bits in partial tail blocks.
pub fn bitpack_decode_into(
    dtype_id: u16,
    param: BitpackParam,
    packed: &[u8],
    elem_count: usize,
    out: &mut [u8],
) -> Ldv2Result<()> {
    param.validate_for_dtype(dtype_id, false)?;
    let w = param.bit_width;
    let expected_len = checked_bitpack_encoded_len_param(elem_count, param)
        .ok_or_else(|| Ldv2Error::InvalidFormat("BITPACK encoded length overflow".into()))?;
    if packed.len() != expected_len {
        return Err(Ldv2Error::InvalidFormat(format!(
            "BITPACK buffer len {} != expected {expected_len}",
            packed.len()
        )));
    }
    let elem_w = primitive_byte_width(dtype_id).unwrap();
    let expected_out = elem_count
        .checked_mul(elem_w)
        .ok_or_else(|| Ldv2Error::InvalidFormat("bitpack_decode size overflow".into()))?;
    if out.len() != expected_out {
        return Err(Ldv2Error::InvalidArgument(format!(
            "bitpack_decode_into output slice len {} != expected {expected_out}",
            out.len()
        )));
    }

    if param.for_mode {
        let base_u64 = u64::from_le_bytes(packed[0..8].try_into().unwrap());
        let payload = &packed[8..];
        if elem_count == 0 {
            return Ok(());
        }
        if w == 0 {
            fill_elem_le(dtype_id, base_u64, out);
            return Ok(());
        }
        if w <= 32 {
            return match elem_w {
                1 => decode_payload_u32::<1, _>(payload, w, elem_count, out, |d, dst| {
                    dst[0] = base_u64.wrapping_add(d as u64) as u8;
                }),
                2 => decode_payload_u32::<2, _>(payload, w, elem_count, out, |d, dst| {
                    dst.copy_from_slice(&(base_u64.wrapping_add(d as u64) as u16).to_le_bytes());
                }),
                4 => decode_payload_u32::<4, _>(payload, w, elem_count, out, |d, dst| {
                    dst.copy_from_slice(&(base_u64.wrapping_add(d as u64) as u32).to_le_bytes());
                }),
                8 => decode_payload_u32::<8, _>(payload, w, elem_count, out, |d, dst| {
                    dst.copy_from_slice(&base_u64.wrapping_add(d as u64).to_le_bytes());
                }),
                _ => unreachable!(),
            };
        } else {
            return decode_payload_u64::<8, _>(payload, w, elem_count, out, |d, dst| {
                dst.copy_from_slice(&base_u64.wrapping_add(d).to_le_bytes());
            });
        }
    }

    if elem_count == 0 {
        return Ok(());
    }

    if w <= 32 {
        match (dtype_id, param.zigzag) {
            (TYPE_U8, _) => {
                decode_payload_u32::<1, _>(packed, w, elem_count, out, |u, dst| dst[0] = u as u8)
            }
            (TYPE_U16, _) => decode_payload_u32::<2, _>(packed, w, elem_count, out, |u, dst| {
                dst.copy_from_slice(&(u as u16).to_le_bytes());
            }),
            (TYPE_U32, _) => decode_payload_u32::<4, _>(packed, w, elem_count, out, |u, dst| {
                dst.copy_from_slice(&u.to_le_bytes());
            }),
            (TYPE_U64, _) => decode_payload_u32::<8, _>(packed, w, elem_count, out, |u, dst| {
                dst.copy_from_slice(&(u as u64).to_le_bytes());
            }),
            (TYPE_I8, false) => decode_payload_u32::<1, _>(packed, w, elem_count, out, |u, dst| {
                dst[0] = (u as i8) as u8;
            }),
            (TYPE_I8, true) => decode_payload_u32::<1, _>(packed, w, elem_count, out, |u, dst| {
                dst[0] = (zigzag_decode_i64(u as u64) as i8) as u8;
            }),
            (TYPE_I16, false) => {
                decode_payload_u32::<2, _>(packed, w, elem_count, out, |u, dst| {
                    dst.copy_from_slice(&(u as i16).to_le_bytes());
                })
            }
            (TYPE_I16, true) => decode_payload_u32::<2, _>(packed, w, elem_count, out, |u, dst| {
                dst.copy_from_slice(&(zigzag_decode_i64(u as u64) as i16).to_le_bytes());
            }),
            (TYPE_I32, false) => {
                decode_payload_u32::<4, _>(packed, w, elem_count, out, |u, dst| {
                    dst.copy_from_slice(&(u as i32).to_le_bytes());
                })
            }
            (TYPE_I32, true) => decode_payload_u32::<4, _>(packed, w, elem_count, out, |u, dst| {
                dst.copy_from_slice(&(zigzag_decode_i64(u as u64) as i32).to_le_bytes());
            }),
            (TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS, false) => {
                decode_payload_u32::<8, _>(packed, w, elem_count, out, |u, dst| {
                    dst.copy_from_slice(&(u as i64).to_le_bytes());
                })
            }
            (TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS, true) => {
                decode_payload_u32::<8, _>(packed, w, elem_count, out, |u, dst| {
                    dst.copy_from_slice(&zigzag_decode_i64(u as u64).to_le_bytes());
                })
            }
            _ => unreachable!(),
        }
    } else {
        match (dtype_id, param.zigzag) {
            (TYPE_U64, _) => decode_payload_u64::<8, _>(packed, w, elem_count, out, |u, dst| {
                dst.copy_from_slice(&u.to_le_bytes());
            }),
            (TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS, false) => {
                decode_payload_u64::<8, _>(packed, w, elem_count, out, |u, dst| {
                    dst.copy_from_slice(&(u as i64).to_le_bytes());
                })
            }
            (TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS, true) => {
                decode_payload_u64::<8, _>(packed, w, elem_count, out, |u, dst| {
                    dst.copy_from_slice(&zigzag_decode_i64(u).to_le_bytes());
                })
            }
            _ => unreachable!(),
        }
    }
}

/// Decodes BITPACK bytes into `elem_count` native little-endian values.
pub fn bitpack_decode(
    dtype_id: u16,
    param: BitpackParam,
    packed: &[u8],
    elem_count: usize,
) -> Ldv2Result<Vec<u8>> {
    param.validate_for_dtype(dtype_id, false)?;
    let elem_w = primitive_byte_width(dtype_id).unwrap();
    let out_len = elem_count
        .checked_mul(elem_w)
        .ok_or_else(|| Ldv2Error::InvalidFormat("bitpack_decode size overflow".into()))?;
    let mut out = vec![0u8; out_len];
    bitpack_decode_into(dtype_id, param, packed, elem_count, &mut out)?;
    Ok(out)
}

#[inline]
fn read_unsigned_le(dtype_id: u16, bytes: &[u8]) -> u64 {
    match dtype_id {
        TYPE_BOOL | TYPE_U8 => bytes[0] as u64,
        TYPE_U16 => u16::from_le_bytes(bytes.try_into().unwrap()) as u64,
        TYPE_U32 => u32::from_le_bytes(bytes.try_into().unwrap()) as u64,
        TYPE_U64 => u64::from_le_bytes(bytes.try_into().unwrap()),
        _ => unreachable!(),
    }
}

#[inline]
fn read_signed_le(dtype_id: u16, bytes: &[u8]) -> i64 {
    match dtype_id {
        TYPE_I8 => (bytes[0] as i8) as i64,
        TYPE_I16 => i16::from_le_bytes(bytes.try_into().unwrap()) as i64,
        TYPE_I32 => i32::from_le_bytes(bytes.try_into().unwrap()) as i64,
        TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
            i64::from_le_bytes(bytes.try_into().unwrap())
        }
        _ => unreachable!(),
    }
}

// =============================================================================
// Frame Compression / Decompression (LZ4, ZSTD, BITPACK, NONE)
// =============================================================================

/// Compresses one frame payload. For `LZ4`/`ZSTD` (and adaptive `BITPACK`), falls back to
/// `CODEC_NONE` if compressed output is not strictly smaller than `raw`.
pub fn compress_frame(
    codec_id: u8,
    codec_param: u8,
    bitpack_dtype_id: Option<u16>,
    raw: &[u8],
) -> Ldv2Result<(u8, u8, Vec<u8>)> {
    match codec_id {
        CODEC_NONE => Ok((CODEC_NONE, 0, raw.to_vec())),
        CODEC_LZ4 => {
            let comp = lz4_flex::block::compress(raw);
            if comp.len() < raw.len() {
                Ok((CODEC_LZ4, codec_param, comp))
            } else {
                Ok((CODEC_NONE, 0, raw.to_vec()))
            }
        }
        CODEC_ZSTD => {
            let level = if codec_param == 0 {
                3
            } else {
                codec_param as i32
            };
            let comp = zstd_compress_tls(raw, level)
                .map_err(|e| Ldv2Error::InvalidArgument(format!("zstd compress failed: {e}")))?;
            if comp.len() < raw.len() {
                Ok((CODEC_ZSTD, codec_param, comp))
            } else {
                Ok((CODEC_NONE, 0, raw.to_vec()))
            }
        }
        CODEC_BITPACK => {
            let dtype = bitpack_dtype_id.ok_or_else(|| {
                Ldv2Error::InvalidArgument("BITPACK requires integer dtype_id".into())
            })?;
            let requested = BitpackParam::from_wire(codec_param)?;
            let is_adaptive = requested.bit_width == 0 && !requested.for_mode;
            let effective = if is_adaptive {
                match choose_bitpack_param(dtype, raw)? {
                    Some(p) => p,
                    None => return Ok((CODEC_NONE, 0, raw.to_vec())),
                }
            } else {
                requested
            };
            let packed = bitpack_encode(dtype, effective, raw)?;
            if is_adaptive && packed.len() >= raw.len() {
                Ok((CODEC_NONE, 0, raw.to_vec()))
            } else {
                Ok((CODEC_BITPACK, effective.to_wire(), packed))
            }
        }
        _ => Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported codec_id: {codec_id}"
        ))),
    }
}

/// Decompresses one frame payload, verifying exact `expected_uncomp_len` and anti-DoS cap.
pub fn decompress_frame(
    codec_id: u8,
    codec_param: u8,
    bitpack_dtype_id: Option<u16>,
    stored: &[u8],
    expected_uncomp_len: usize,
    max_frame_alloc: usize,
) -> Ldv2Result<Vec<u8>> {
    if expected_uncomp_len > max_frame_alloc {
        return Err(Ldv2Error::InvalidFormat(format!(
            "frame uncomp_len {expected_uncomp_len} exceeds MAX_READER_FRAME_ALLOC ({max_frame_alloc})"
        )));
    }
    match codec_id {
        CODEC_NONE => {
            if codec_param != 0 {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "CODEC_NONE frame must have codec_param == 0, got {codec_param}"
                )));
            }
            if stored.len() != expected_uncomp_len {
                return Err(Ldv2Error::Corruption(format!(
                    "NONE frame len mismatch: stored={}, expected={expected_uncomp_len}",
                    stored.len()
                )));
            }
            Ok(stored.to_vec())
        }
        CODEC_LZ4 => {
            let out = lz4_flex::block::decompress(stored, expected_uncomp_len)
                .map_err(|e| Ldv2Error::Corruption(format!("LZ4 decompress failed: {e}")))?;
            if out.len() != expected_uncomp_len {
                return Err(Ldv2Error::Corruption(format!(
                    "LZ4 output len {} != expected {expected_uncomp_len}",
                    out.len()
                )));
            }
            Ok(out)
        }
        CODEC_ZSTD => {
            let out = zstd_decompress_tls(stored, expected_uncomp_len)
                .map_err(|e| Ldv2Error::Corruption(format!("ZSTD decompress failed: {e}")))?;
            if out.len() != expected_uncomp_len {
                return Err(Ldv2Error::Corruption(format!(
                    "ZSTD output len {} != expected {expected_uncomp_len}",
                    out.len()
                )));
            }
            Ok(out)
        }
        CODEC_BITPACK => {
            let dtype = bitpack_dtype_id.ok_or_else(|| {
                Ldv2Error::InvalidFormat("BITPACK frame on non-integer column".into())
            })?;
            let param = BitpackParam::from_wire(codec_param)?;
            let elem_w = primitive_byte_width(dtype).ok_or_else(|| {
                Ldv2Error::InvalidFormat(format!("BITPACK unsupported dtype {dtype}"))
            })?;
            if !expected_uncomp_len.is_multiple_of(elem_w) {
                return Err(Ldv2Error::InvalidFormat(
                    "BITPACK uncomp_len not a multiple of element width".into(),
                ));
            }
            bitpack_decode(dtype, param, stored, expected_uncomp_len / elem_w)
        }
        _ => Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported codec_id: {codec_id}"
        ))),
    }
}

/// Decompresses one frame payload directly into a caller-provided slice `dst` whose length equals
/// `expected_uncomp_len`, avoiding per-frame `Vec<u8>` heap allocation and final memcpy.
pub fn decompress_frame_into(
    codec_id: u8,
    codec_param: u8,
    bitpack_dtype_id: Option<u16>,
    stored: &[u8],
    dst: &mut [u8],
    max_frame_alloc: usize,
) -> Ldv2Result<()> {
    let expected_uncomp_len = dst.len();
    if expected_uncomp_len > max_frame_alloc {
        return Err(Ldv2Error::InvalidFormat(format!(
            "frame uncomp_len {expected_uncomp_len} exceeds MAX_READER_FRAME_ALLOC ({max_frame_alloc})"
        )));
    }
    match codec_id {
        CODEC_NONE => {
            if codec_param != 0 {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "CODEC_NONE frame must have codec_param == 0, got {codec_param}"
                )));
            }
            if stored.len() != expected_uncomp_len {
                return Err(Ldv2Error::Corruption(format!(
                    "NONE frame len mismatch: stored={}, expected={expected_uncomp_len}",
                    stored.len()
                )));
            }
            dst.copy_from_slice(stored);
            Ok(())
        }
        CODEC_LZ4 => {
            let n = lz4_flex::block::decompress_into(stored, dst)
                .map_err(|e| Ldv2Error::Corruption(format!("LZ4 decompress failed: {e}")))?;
            if n != expected_uncomp_len {
                return Err(Ldv2Error::Corruption(format!(
                    "LZ4 output len {n} != expected {expected_uncomp_len}"
                )));
            }
            Ok(())
        }
        CODEC_ZSTD => {
            let n = zstd_decompress_to_slice_tls(stored, dst)
                .map_err(|e| Ldv2Error::Corruption(format!("ZSTD decompress failed: {e}")))?;
            if n != expected_uncomp_len {
                return Err(Ldv2Error::Corruption(format!(
                    "ZSTD output len {n} != expected {expected_uncomp_len}"
                )));
            }
            Ok(())
        }
        CODEC_BITPACK => {
            let dtype = bitpack_dtype_id.ok_or_else(|| {
                Ldv2Error::InvalidFormat("BITPACK frame on non-integer column".into())
            })?;
            let param = BitpackParam::from_wire(codec_param)?;
            let elem_w = primitive_byte_width(dtype).ok_or_else(|| {
                Ldv2Error::InvalidFormat(format!("BITPACK unsupported dtype {dtype}"))
            })?;
            if !expected_uncomp_len.is_multiple_of(elem_w) {
                return Err(Ldv2Error::InvalidFormat(
                    "BITPACK uncomp_len not a multiple of element width".into(),
                ));
            }
            bitpack_decode_into(dtype, param, stored, expected_uncomp_len / elem_w, dst)
        }
        _ => Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported codec_id: {codec_id}"
        ))),
    }
}

// =============================================================================
// Configurable Stripe CRCs (Contract 1 §4.2 Rev 10 — M6)
// =============================================================================

/// Picks the effective `stripe_shift` for an unframed data payload of `data_len` bytes.
/// When `requested` is `None`: uses `0` (inline 4-byte CRC in `frame_table_crc32c`, zero stripe
/// table overhead) if `data_len <= 256 KiB`, else `STRIPE_SHIFT_DEFAULT` (`18` = `256 KiB`).
#[inline]
pub fn choose_stripe_shift(data_len: usize, requested: Option<u8>) -> Ldv2Result<u8> {
    if data_len == 0 {
        return Ok(STRIPE_SHIFT_INLINE);
    }
    match requested {
        Some(s) => {
            if s == STRIPE_SHIFT_INLINE || stripe_size_for_shift(s).is_some() {
                Ok(s)
            } else {
                Err(Ldv2Error::InvalidArgument(format!(
                    "stripe_shift {s} must be 0 (inline) or in 16..=22"
                )))
            }
        }
        None => {
            if data_len <= (1usize << STRIPE_SHIFT_DEFAULT) {
                Ok(STRIPE_SHIFT_INLINE)
            } else {
                Ok(STRIPE_SHIFT_DEFAULT)
            }
        }
    }
}

/// Computes stripe CRCs at `2^stripe_shift` granularity (`stripe_shift` in `16..=22`).
/// Uses the bounded Rayon pool in parallel for payloads >= 2 MiB.
pub fn compute_stripe_crcs_with_shift(data: &[u8], stripe_shift: u8) -> Ldv2Result<Vec<u32>> {
    if data.is_empty() || stripe_shift == STRIPE_SHIFT_INLINE {
        return Ok(Vec::new());
    }
    let stripe_size = stripe_size_for_shift(stripe_shift)
        .ok_or_else(|| Ldv2Error::InvalidFormat(format!("invalid stripe_shift {stripe_shift}")))?;
    if data.len() >= 2 * 1024 * 1024 && data.len() > stripe_size {
        Ok(install_or_run_in_ldv2_pool(|| {
            data.par_chunks(stripe_size).map(crc32c::crc32c).collect()
        }))
    } else {
        Ok(data.chunks(stripe_size).map(crc32c::crc32c).collect())
    }
}

/// Computes stripe CRCs at the default `STRIPE_SHIFT_DEFAULT` (`256 KiB`) granularity.
pub fn compute_stripe_crcs(data: &[u8]) -> Vec<u32> {
    compute_stripe_crcs_with_shift(data, STRIPE_SHIFT_DEFAULT).unwrap()
}

/// Verifies either an inline CRC (`stripe_shift == 0`, checked against `inline_crc`) or a stripe
/// table (`stripe_shift in 16..=22`, checked against `stored_crcs`).
pub fn verify_stripe_crcs_with_shift(
    data: &[u8],
    stripe_shift: u8,
    stored_crcs: &[u32],
    inline_crc: u32,
) -> Ldv2Result<()> {
    if stripe_shift == STRIPE_SHIFT_INLINE {
        if !stored_crcs.is_empty() {
            return Err(Ldv2Error::InvalidFormat(
                "inline stripe_shift==0 must have 0 stripe table entries".into(),
            ));
        }
        let computed = if data.is_empty() {
            0
        } else {
            crc32c::crc32c(data)
        };
        if computed != inline_crc {
            return Err(Ldv2Error::Corruption(format!(
                "inline data CRC32C mismatch: stored={inline_crc:#010x}, computed={computed:#010x}"
            )));
        }
        return Ok(());
    }
    let stripe_size = stripe_size_for_shift(stripe_shift)
        .ok_or_else(|| Ldv2Error::InvalidFormat(format!("invalid stripe_shift {stripe_shift}")))?;
    let expected_count = data.len().div_ceil(stripe_size);
    if stored_crcs.len() != expected_count {
        return Err(Ldv2Error::InvalidFormat(format!(
            "stripe CRC count {} != expected {expected_count} (shift={stripe_shift})",
            stored_crcs.len()
        )));
    }
    if data.len() >= 2 * 1024 * 1024 && expected_count >= 4 {
        install_or_run_in_ldv2_pool(|| {
            data.par_chunks(stripe_size)
                .zip(stored_crcs.par_iter())
                .enumerate()
                .try_for_each(|(i, (stripe, &stored))| {
                    let computed = crc32c::crc32c(stripe);
                    if computed != stored {
                        return Err(Ldv2Error::Corruption(format!(
                            "stripe {i} CRC32C mismatch: stored={stored:#010x}, computed={computed:#010x}"
                        )));
                    }
                    Ok(())
                })
        })
    } else {
        for (i, (stripe, &stored)) in data.chunks(stripe_size).zip(stored_crcs.iter()).enumerate() {
            let computed = crc32c::crc32c(stripe);
            if computed != stored {
                return Err(Ldv2Error::Corruption(format!(
                    "stripe {i} CRC32C mismatch: stored={stored:#010x}, computed={computed:#010x}"
                )));
            }
        }
        Ok(())
    }
}

pub fn verify_stripe_crcs(data: &[u8], stored_crcs: &[u32]) -> Ldv2Result<()> {
    verify_stripe_crcs_with_shift(data, STRIPE_SHIFT_DEFAULT, stored_crcs, 0)
}

// =============================================================================
// Scalar ZoneMaps & Sound Typed Filter Pushdown (Contract 1 §4.2 + D7)
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ZoneMapStats {
    pub flags: u16, // COL_FLAG_HAS_ZONE_MAP | COL_FLAG_ZONE_HAS_NULLS | COL_FLAG_ZONE_ALL_NULL | COL_FLAG_ZONE_HAS_NAN
    pub min: [u8; 8],
    pub max: [u8; 8],
}

/// Computes scalar `ZoneMapStats` for `<= 8 B` ordered scalar columns over non-null, non-NaN values.
/// For standalone 1-bit `BOOL`, pass unpacked 0/1 bytes or set `is_bitpacked_bool = true`.
pub fn compute_scalar_zone_map(
    logical_type_id: u16,
    num_rows: u32,
    raw_bytes: &[u8],
    validity_bitmap: Option<&[u8]>,
    is_bitpacked_bool: bool,
) -> Ldv2Result<ZoneMapStats> {
    if num_rows == 0 {
        return Ok(ZoneMapStats::default());
    }
    let width = primitive_byte_width(logical_type_id).ok_or_else(|| {
        Ldv2Error::InvalidArgument(format!(
            "ZoneMap unsupported for logical_type_id {logical_type_id}"
        ))
    })?;
    if width > 8 {
        // Complex types have no total order / don't fit 8-byte zone_min/zone_max
        return Ok(ZoneMapStats::default());
    }
    let expected_raw_len = if logical_type_id == TYPE_BOOL && is_bitpacked_bool {
        bitmap_bytes(num_rows)
    } else {
        (num_rows as usize)
            .checked_mul(width)
            .ok_or_else(|| Ldv2Error::InvalidArgument("ZoneMap input byte size overflow".into()))?
    };
    if raw_bytes.len() < expected_raw_len {
        return Err(Ldv2Error::InvalidArgument(format!(
            "ZoneMap raw_bytes len {} < expected {expected_raw_len}",
            raw_bytes.len()
        )));
    }
    if let Some(bm) = validity_bitmap {
        let expected_bm = bitmap_bytes(num_rows);
        if bm.len() < expected_bm {
            return Err(Ldv2Error::InvalidArgument(format!(
                "ZoneMap validity_bitmap len {} < expected {expected_bm}",
                bm.len()
            )));
        }
    }

    let mut flags = COL_FLAG_HAS_ZONE_MAP;
    let n_rows = num_rows as usize;

    // Dispatch once on `logical_type_id` and hoist validity-bitmap handling out of the inner
    // loop so non-null runs (and all-valid 64-row bitmap words) execute SIMD-vectorizable kernels.
    match logical_type_id {
        TYPE_BOOL => {
            if let Some(bm) = validity_bitmap {
                let (has_nulls, non_null, min_v, max_v) =
                    zone_map_bool_nullable(raw_bytes, n_rows, bm, is_bitpacked_bool);
                if non_null == 0 {
                    return Ok(ZoneMapStats {
                        flags: flags | COL_FLAG_ZONE_HAS_NULLS | COL_FLAG_ZONE_ALL_NULL,
                        min: [0; 8],
                        max: [0; 8],
                    });
                }
                if has_nulls {
                    flags |= COL_FLAG_ZONE_HAS_NULLS;
                }
                Ok(ZoneMapStats {
                    flags,
                    min: u64_to_padded(min_v),
                    max: u64_to_padded(max_v),
                })
            } else {
                let (min_v, max_v) = zone_map_bool_nonnull(raw_bytes, n_rows, is_bitpacked_bool);
                Ok(ZoneMapStats {
                    flags,
                    min: u64_to_padded(min_v),
                    max: u64_to_padded(max_v),
                })
            }
        }
        TYPE_U8 | TYPE_U16 | TYPE_U32 | TYPE_U64 => {
            let (has_nulls, non_null, min_v, max_v) = if let Some(bm) = validity_bitmap {
                zone_map_uint_nullable(logical_type_id, width, raw_bytes, n_rows, bm)
            } else {
                let (mn, mx) = minmax_unsigned_le(logical_type_id, &raw_bytes[..n_rows * width]);
                (false, n_rows as u64, mn, mx)
            };
            if non_null == 0 {
                return Ok(ZoneMapStats {
                    flags: flags | COL_FLAG_ZONE_HAS_NULLS | COL_FLAG_ZONE_ALL_NULL,
                    min: [0; 8],
                    max: [0; 8],
                });
            }
            if has_nulls {
                flags |= COL_FLAG_ZONE_HAS_NULLS;
            }
            Ok(ZoneMapStats {
                flags,
                min: u64_to_width(min_v, width),
                max: u64_to_width(max_v, width),
            })
        }
        TYPE_I8 | TYPE_I16 | TYPE_I32 | TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
            let (has_nulls, non_null, min_v, max_v) = if let Some(bm) = validity_bitmap {
                zone_map_int_nullable(logical_type_id, width, raw_bytes, n_rows, bm)
            } else {
                let (mn, mx) = minmax_signed_le(logical_type_id, &raw_bytes[..n_rows * width]);
                (false, n_rows as u64, mn, mx)
            };
            if non_null == 0 {
                return Ok(ZoneMapStats {
                    flags: flags | COL_FLAG_ZONE_HAS_NULLS | COL_FLAG_ZONE_ALL_NULL,
                    min: [0; 8],
                    max: [0; 8],
                });
            }
            if has_nulls {
                flags |= COL_FLAG_ZONE_HAS_NULLS;
            }
            Ok(ZoneMapStats {
                flags,
                min: i64_to_width(min_v, width),
                max: i64_to_width(max_v, width),
            })
        }
        TYPE_F32 => {
            let (has_nulls, has_nan, non_null, valid_cnt, min_b, max_b) =
                if let Some(bm) = validity_bitmap {
                    zone_map_f32_nullable(raw_bytes, n_rows, bm)
                } else {
                    zone_map_f32_nonnull(&raw_bytes[..n_rows * 4])
                };
            if non_null == 0 {
                return Ok(ZoneMapStats {
                    flags: flags | COL_FLAG_ZONE_HAS_NULLS | COL_FLAG_ZONE_ALL_NULL,
                    min: [0; 8],
                    max: [0; 8],
                });
            }
            if has_nulls {
                flags |= COL_FLAG_ZONE_HAS_NULLS;
            }
            if has_nan {
                flags |= COL_FLAG_ZONE_HAS_NAN;
            }
            if valid_cnt == 0 {
                let nan_bytes = canonical_float_nan_bytes(TYPE_F32);
                return Ok(ZoneMapStats {
                    flags,
                    min: nan_bytes,
                    max: nan_bytes,
                });
            }
            Ok(ZoneMapStats {
                flags,
                min: u32_to_width(min_b),
                max: u32_to_width(max_b),
            })
        }
        TYPE_F64 => {
            let (has_nulls, has_nan, non_null, valid_cnt, min_b, max_b) =
                if let Some(bm) = validity_bitmap {
                    zone_map_f64_nullable(raw_bytes, n_rows, bm)
                } else {
                    zone_map_f64_nonnull(&raw_bytes[..n_rows * 8])
                };
            if non_null == 0 {
                return Ok(ZoneMapStats {
                    flags: flags | COL_FLAG_ZONE_HAS_NULLS | COL_FLAG_ZONE_ALL_NULL,
                    min: [0; 8],
                    max: [0; 8],
                });
            }
            if has_nulls {
                flags |= COL_FLAG_ZONE_HAS_NULLS;
            }
            if has_nan {
                flags |= COL_FLAG_ZONE_HAS_NAN;
            }
            if valid_cnt == 0 {
                let nan_bytes = canonical_float_nan_bytes(TYPE_F64);
                return Ok(ZoneMapStats {
                    flags,
                    min: nan_bytes,
                    max: nan_bytes,
                });
            }
            Ok(ZoneMapStats {
                flags,
                min: min_b.to_le_bytes(),
                max: max_b.to_le_bytes(),
            })
        }
        TYPE_F16 | TYPE_BF16 | TYPE_FP8_E4M3FN | TYPE_FP8_E5M2 | TYPE_FP8_E4M3FNUZ
        | TYPE_FP8_E5M2FNUZ | TYPE_FP8_E8M0 => {
            let mut has_nulls = false;
            let mut has_nan = false;
            let mut non_null_count = 0u32;
            let mut valid_value_count = 0u32;
            let mut min_f64 = f64::INFINITY;
            let mut max_f64 = f64::NEG_INFINITY;
            let mut min_raw = [0u8; 8];
            let mut max_raw = [0u8; 8];
            for row in 0..n_rows {
                if let Some(bm) = validity_bitmap {
                    if ((bm[row >> 3] >> (row & 7)) & 1) == 0 {
                        has_nulls = true;
                        continue;
                    }
                }
                non_null_count += 1;
                let slice = &raw_bytes[row * width..(row + 1) * width];
                let v = decode_float_to_f64(logical_type_id, slice);
                if v.is_nan() {
                    has_nan = true;
                    continue;
                }
                if valid_value_count == 0 || v < min_f64 {
                    min_f64 = v;
                    min_raw = [0u8; 8];
                    min_raw[..width].copy_from_slice(slice);
                }
                if valid_value_count == 0 || v > max_f64 {
                    max_f64 = v;
                    max_raw = [0u8; 8];
                    max_raw[..width].copy_from_slice(slice);
                }
                valid_value_count += 1;
            }
            if has_nulls {
                flags |= COL_FLAG_ZONE_HAS_NULLS;
            }
            if non_null_count == 0 {
                flags |= COL_FLAG_ZONE_ALL_NULL;
                return Ok(ZoneMapStats {
                    flags,
                    min: [0; 8],
                    max: [0; 8],
                });
            }
            if has_nan {
                flags |= COL_FLAG_ZONE_HAS_NAN;
            }
            if valid_value_count == 0 {
                let nan_bytes = canonical_float_nan_bytes(logical_type_id);
                return Ok(ZoneMapStats {
                    flags,
                    min: nan_bytes,
                    max: nan_bytes,
                });
            }
            Ok(ZoneMapStats {
                flags,
                min: min_raw,
                max: max_raw,
            })
        }
        _ => Ok(ZoneMapStats::default()),
    }
}

#[inline]
fn u32_to_width(v: u32) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&v.to_le_bytes());
    out
}

#[inline]
fn u64_to_padded(v: u64) -> [u8; 8] {
    v.to_le_bytes()
}

#[inline]
fn u64_to_width(v: u64, width: usize) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[..width].copy_from_slice(&v.to_le_bytes()[..width]);
    out
}

#[inline]
fn i64_to_width(v: i64, width: usize) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[..width].copy_from_slice(&v.to_le_bytes()[..width]);
    out
}

#[inline]
fn zone_map_bool_nonnull(raw_bytes: &[u8], n_rows: usize, is_bitpacked_bool: bool) -> (u64, u64) {
    if is_bitpacked_bool {
        let bm = &raw_bytes[..n_rows.div_ceil(8)];
        let full_bytes = n_rows / 8;
        let mut or_all = 0u8;
        let mut and_all = 0xFFu8;
        for &b in &bm[..full_bytes] {
            or_all |= b;
            and_all &= b;
        }
        let rem = n_rows & 7;
        if rem > 0 {
            let mask = (1u8 << rem) - 1;
            let b = bm[full_bytes] & mask;
            or_all |= b;
            and_all = (and_all & !mask) | (b & mask);
        }
        // min == 0 iff any valid bit is 0 (and_all != 0xFF); max == 1 iff any valid bit is 1 (or_all != 0).
        (u64::from(and_all == 0xFF), u64::from(or_all != 0))
    } else {
        let (mn, mx) = minmax_unsigned_le(TYPE_U8, &raw_bytes[..n_rows]);
        (mn.min(1), mx.min(1))
    }
}

#[inline]
fn read_validity_word(bm: &[u8], word_idx: usize, rem: usize) -> u64 {
    let off = word_idx * 8;
    if rem >= 64 {
        u64::from_le_bytes(bm[off..off + 8].try_into().unwrap())
    } else {
        let mut wb = [0u8; 8];
        let avail = (bm.len() - off).min(8);
        wb[..avail].copy_from_slice(&bm[off..off + avail]);
        u64::from_le_bytes(wb) & ((1u64 << rem) - 1)
    }
}

fn zone_map_bool_nullable(
    raw_bytes: &[u8],
    n_rows: usize,
    bm: &[u8],
    is_bitpacked_bool: bool,
) -> (bool, u64, u64, u64) {
    let mut has_nulls = false;
    let mut non_null = 0u64;
    let mut mn = 1u64;
    let mut mx = 0u64;
    for word_idx in 0..n_rows.div_ceil(64) {
        let base = word_idx * 64;
        let rem = n_rows - base;
        let w = read_validity_word(bm, word_idx, rem);
        if w == 0 {
            has_nulls = true;
            continue;
        }
        let pop = w.count_ones() as u64;
        if pop < 64 {
            has_nulls = true;
        }
        non_null += pop;
        if !is_bitpacked_bool {
            let (cmn, cmx) = if pop == 64 {
                minmax_unsigned_le(TYPE_U8, &raw_bytes[base..base + 64])
            } else {
                let mut lmn = 1u64;
                let mut lmx = 0u64;
                let mut m = w;
                while m != 0 {
                    let bit = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let v = raw_bytes[base + bit] as u64;
                    lmn = lmn.min(v);
                    lmx = lmx.max(v);
                }
                (lmn, lmx)
            };
            mn = mn.min(cmn);
            mx = mx.max(cmx);
        } else {
            let b_off = word_idx * 8;
            let raw_w = u64::from_le_bytes(raw_bytes[b_off..b_off + 8].try_into().unwrap()) & w;
            if raw_w != 0 {
                mn = 0;
            }
            if raw_w != w {
                mx = 1;
            }
        }
    }
    (has_nulls, non_null, mn, mx)
}

fn zone_map_uint_nullable(
    dtype_id: u16,
    width: usize,
    raw_bytes: &[u8],
    n_rows: usize,
    bm: &[u8],
) -> (bool, u64, u64, u64) {
    let mut has_nulls = false;
    let mut non_null = 0u64;
    let mut mn = u64::MAX;
    let mut mx = 0u64;
    let mut scratch = [0u8; 64 * 8];
    for word_idx in 0..n_rows.div_ceil(64) {
        let base = word_idx * 64;
        let rem = n_rows - base;
        let w = read_validity_word(bm, word_idx, rem);
        if w == 0 {
            has_nulls = true;
            continue;
        }
        let pop = w.count_ones() as u64;
        if pop < 64 {
            has_nulls = true;
        }
        non_null += pop;
        let (cmn, cmx) = if pop == 64 {
            minmax_unsigned_le(dtype_id, &raw_bytes[base * width..(base + 64) * width])
        } else {
            let mut s_off = 0usize;
            let mut m = w;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let src = (base + bit) * width;
                scratch[s_off..s_off + width].copy_from_slice(&raw_bytes[src..src + width]);
                s_off += width;
            }
            minmax_unsigned_le(dtype_id, &scratch[..s_off])
        };
        mn = mn.min(cmn);
        mx = mx.max(cmx);
    }
    (has_nulls, non_null, mn, mx)
}

fn zone_map_int_nullable(
    dtype_id: u16,
    width: usize,
    raw_bytes: &[u8],
    n_rows: usize,
    bm: &[u8],
) -> (bool, u64, i64, i64) {
    let mut has_nulls = false;
    let mut non_null = 0u64;
    let mut mn = i64::MAX;
    let mut mx = i64::MIN;
    let mut scratch = [0u8; 64 * 8];
    for word_idx in 0..n_rows.div_ceil(64) {
        let base = word_idx * 64;
        let rem = n_rows - base;
        let w = read_validity_word(bm, word_idx, rem);
        if w == 0 {
            has_nulls = true;
            continue;
        }
        let pop = w.count_ones() as u64;
        if pop < 64 {
            has_nulls = true;
        }
        non_null += pop;
        let (cmn, cmx) = if pop == 64 {
            minmax_signed_le(dtype_id, &raw_bytes[base * width..(base + 64) * width])
        } else {
            let mut s_off = 0usize;
            let mut m = w;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let src = (base + bit) * width;
                scratch[s_off..s_off + width].copy_from_slice(&raw_bytes[src..src + width]);
                s_off += width;
            }
            minmax_signed_le(dtype_id, &scratch[..s_off])
        };
        mn = mn.min(cmn);
        mx = mx.max(cmx);
    }
    (has_nulls, non_null, mn, mx)
}

#[inline]
fn zone_map_f32_nonnull(raw: &[u8]) -> (bool, bool, u64, u32, u32, u32) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 support was checked via `has_avx2()`.
        return unsafe { zone_map_f32_nonnull_avx2(raw) };
    }
    let mut has_nan = false;
    let mut valid_cnt = 0u32;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut min_bits = 0x7FC0_0000u32;
    let mut max_bits = 0x7FC0_0000u32;

    let mut chunks = raw.chunks_exact(32);
    for ch in &mut chunks {
        let b0 = u32::from_le_bytes(ch[0..4].try_into().unwrap());
        let b1 = u32::from_le_bytes(ch[4..8].try_into().unwrap());
        let b2 = u32::from_le_bytes(ch[8..12].try_into().unwrap());
        let b3 = u32::from_le_bytes(ch[12..16].try_into().unwrap());
        let b4 = u32::from_le_bytes(ch[16..20].try_into().unwrap());
        let b5 = u32::from_le_bytes(ch[20..24].try_into().unwrap());
        let b6 = u32::from_le_bytes(ch[24..28].try_into().unwrap());
        let b7 = u32::from_le_bytes(ch[28..32].try_into().unwrap());
        let max_exp = (b0 & 0x7FFF_FFFF)
            | (b1 & 0x7FFF_FFFF)
            | (b2 & 0x7FFF_FFFF)
            | (b3 & 0x7FFF_FFFF)
            | (b4 & 0x7FFF_FFFF)
            | (b5 & 0x7FFF_FFFF)
            | (b6 & 0x7FFF_FFFF)
            | (b7 & 0x7FFF_FFFF);
        if max_exp <= 0x7F80_0000 {
            let v0 = f32::from_bits(b0);
            let v1 = f32::from_bits(b1);
            let v2 = f32::from_bits(b2);
            let v3 = f32::from_bits(b3);
            let v4 = f32::from_bits(b4);
            let v5 = f32::from_bits(b5);
            let v6 = f32::from_bits(b6);
            let v7 = f32::from_bits(b7);
            let cmin = v0.min(v1).min(v2.min(v3)).min(v4.min(v5).min(v6.min(v7)));
            let cmax = v0.max(v1).max(v2.max(v3)).max(v4.max(v5).max(v6.max(v7)));
            if cmin < min_v {
                min_v = cmin;
                min_bits = cmin.to_bits();
            } else if (cmin == 0.0 && min_v == 0.0 && cmin.to_bits() != min_bits)
                || (cmax == 0.0 && max_v == 0.0 && cmax.to_bits() != max_bits)
            {
                // Preserve exact first-seen signed-zero semantics on the rare zero path.
                for &b in &[b0, b1, b2, b3, b4, b5, b6, b7] {
                    let v = f32::from_bits(b);
                    if valid_cnt == 0 || v < min_v {
                        min_v = v;
                        min_bits = b;
                    }
                    if valid_cnt == 0 || v > max_v {
                        max_v = v;
                        max_bits = b;
                    }
                    valid_cnt += 1;
                }
                continue;
            }
            if cmax > max_v {
                max_v = cmax;
                max_bits = cmax.to_bits();
            }
            valid_cnt += 8;
        } else {
            has_nan = true;
            for c in ch.chunks_exact(4) {
                let b = u32::from_le_bytes(c.try_into().unwrap());
                let v = f32::from_bits(b);
                if v.is_nan() {
                    continue;
                }
                if valid_cnt == 0 || v < min_v {
                    min_v = v;
                    min_bits = b;
                }
                if valid_cnt == 0 || v > max_v {
                    max_v = v;
                    max_bits = b;
                }
                valid_cnt += 1;
            }
        }
    }
    for c in chunks.remainder().chunks_exact(4) {
        let b = u32::from_le_bytes(c.try_into().unwrap());
        let v = f32::from_bits(b);
        if v.is_nan() {
            has_nan = true;
            continue;
        }
        if valid_cnt == 0 || v < min_v {
            min_v = v;
            min_bits = b;
        }
        if valid_cnt == 0 || v > max_v {
            max_v = v;
            max_bits = b;
        }
        valid_cnt += 1;
    }
    (false, has_nan, (raw.len() / 4) as u64, valid_cnt, min_bits, max_bits)
}

fn zone_map_f32_nullable(raw_bytes: &[u8], n_rows: usize, bm: &[u8]) -> (bool, bool, u64, u32, u32, u32) {
    let mut has_nulls = false;
    let mut has_nan = false;
    let mut non_null = 0u64;
    let mut valid_cnt = 0u32;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut min_bits = 0x7FC0_0000u32;
    let mut max_bits = 0x7FC0_0000u32;
    let mut scratch = [0u8; 64 * 4];
    for word_idx in 0..n_rows.div_ceil(64) {
        let base = word_idx * 64;
        let rem = n_rows - base;
        let w = read_validity_word(bm, word_idx, rem);
        if w == 0 {
            has_nulls = true;
            continue;
        }
        let pop = w.count_ones() as u64;
        if pop < 64 {
            has_nulls = true;
        }
        non_null += pop;
        let slice = if pop == 64 {
            &raw_bytes[base * 4..(base + 64) * 4]
        } else {
            let mut s_off = 0usize;
            let mut m = w;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let src = (base + bit) * 4;
                scratch[s_off..s_off + 4].copy_from_slice(&raw_bytes[src..src + 4]);
                s_off += 4;
            }
            &scratch[..s_off]
        };
        let (_, chunk_nan, _, chunk_cnt, cmn_b, cmx_b) = zone_map_f32_nonnull(slice);
        if chunk_nan {
            has_nan = true;
        }
        if chunk_cnt > 0 {
            let cmn = f32::from_bits(cmn_b);
            let cmx = f32::from_bits(cmx_b);
            if valid_cnt == 0 || cmn < min_v {
                min_v = cmn;
                min_bits = cmn_b;
            }
            if valid_cnt == 0 || cmx > max_v {
                max_v = cmx;
                max_bits = cmx_b;
            }
            valid_cnt += chunk_cnt;
        }
    }
    (has_nulls, has_nan, non_null, valid_cnt, min_bits, max_bits)
}

#[inline]
fn zone_map_f64_nonnull(raw: &[u8]) -> (bool, bool, u64, u32, u64, u64) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 support was checked via `has_avx2()`.
        return unsafe { zone_map_f64_nonnull_avx2(raw) };
    }
    let mut has_nan = false;
    let mut valid_cnt = 0u32;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut min_bits = 0x7FF8_0000_0000_0000u64;
    let mut max_bits = 0x7FF8_0000_0000_0000u64;

    let mut chunks = raw.chunks_exact(32);
    for ch in &mut chunks {
        let b0 = u64::from_le_bytes(ch[0..8].try_into().unwrap());
        let b1 = u64::from_le_bytes(ch[8..16].try_into().unwrap());
        let b2 = u64::from_le_bytes(ch[16..24].try_into().unwrap());
        let b3 = u64::from_le_bytes(ch[24..32].try_into().unwrap());
        let max_exp = (b0 & 0x7FFF_FFFF_FFFF_FFFF)
            | (b1 & 0x7FFF_FFFF_FFFF_FFFF)
            | (b2 & 0x7FFF_FFFF_FFFF_FFFF)
            | (b3 & 0x7FFF_FFFF_FFFF_FFFF);
        if max_exp <= 0x7FF0_0000_0000_0000 {
            let v0 = f64::from_bits(b0);
            let v1 = f64::from_bits(b1);
            let v2 = f64::from_bits(b2);
            let v3 = f64::from_bits(b3);
            let cmin = v0.min(v1).min(v2.min(v3));
            let cmax = v0.max(v1).max(v2.max(v3));
            if cmin < min_v {
                min_v = cmin;
                min_bits = cmin.to_bits();
            } else if (cmin == 0.0 && min_v == 0.0 && cmin.to_bits() != min_bits)
                || (cmax == 0.0 && max_v == 0.0 && cmax.to_bits() != max_bits)
            {
                for &b in &[b0, b1, b2, b3] {
                    let v = f64::from_bits(b);
                    if valid_cnt == 0 || v < min_v {
                        min_v = v;
                        min_bits = b;
                    }
                    if valid_cnt == 0 || v > max_v {
                        max_v = v;
                        max_bits = b;
                    }
                    valid_cnt += 1;
                }
                continue;
            }
            if cmax > max_v {
                max_v = cmax;
                max_bits = cmax.to_bits();
            }
            valid_cnt += 4;
        } else {
            has_nan = true;
            for c in ch.chunks_exact(8) {
                let b = u64::from_le_bytes(c.try_into().unwrap());
                let v = f64::from_bits(b);
                if v.is_nan() {
                    continue;
                }
                if valid_cnt == 0 || v < min_v {
                    min_v = v;
                    min_bits = b;
                }
                if valid_cnt == 0 || v > max_v {
                    max_v = v;
                    max_bits = b;
                }
                valid_cnt += 1;
            }
        }
    }
    for c in chunks.remainder().chunks_exact(8) {
        let b = u64::from_le_bytes(c.try_into().unwrap());
        let v = f64::from_bits(b);
        if v.is_nan() {
            has_nan = true;
            continue;
        }
        if valid_cnt == 0 || v < min_v {
            min_v = v;
            min_bits = b;
        }
        if valid_cnt == 0 || v > max_v {
            max_v = v;
            max_bits = b;
        }
        valid_cnt += 1;
    }
    (false, has_nan, (raw.len() / 8) as u64, valid_cnt, min_bits, max_bits)
}

fn zone_map_f64_nullable(raw_bytes: &[u8], n_rows: usize, bm: &[u8]) -> (bool, bool, u64, u32, u64, u64) {
    let mut has_nulls = false;
    let mut has_nan = false;
    let mut non_null = 0u64;
    let mut valid_cnt = 0u32;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut min_bits = 0x7FF8_0000_0000_0000u64;
    let mut max_bits = 0x7FF8_0000_0000_0000u64;
    let mut scratch = [0u8; 64 * 8];
    for word_idx in 0..n_rows.div_ceil(64) {
        let base = word_idx * 64;
        let rem = n_rows - base;
        let w = read_validity_word(bm, word_idx, rem);
        if w == 0 {
            has_nulls = true;
            continue;
        }
        let pop = w.count_ones() as u64;
        if pop < 64 {
            has_nulls = true;
        }
        non_null += pop;
        let slice = if pop == 64 {
            &raw_bytes[base * 8..(base + 64) * 8]
        } else {
            let mut s_off = 0usize;
            let mut m = w;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let src = (base + bit) * 8;
                scratch[s_off..s_off + 8].copy_from_slice(&raw_bytes[src..src + 8]);
                s_off += 8;
            }
            &scratch[..s_off]
        };
        let (_, chunk_nan, _, chunk_cnt, cmn_b, cmx_b) = zone_map_f64_nonnull(slice);
        if chunk_nan {
            has_nan = true;
        }
        if chunk_cnt > 0 {
            let cmn = f64::from_bits(cmn_b);
            let cmx = f64::from_bits(cmx_b);
            if valid_cnt == 0 || cmn < min_v {
                min_v = cmn;
                min_bits = cmn_b;
            }
            if valid_cnt == 0 || cmx > max_v {
                max_v = cmx;
                max_bits = cmx_b;
            }
            valid_cnt += chunk_cnt;
        }
    }
    (has_nulls, has_nan, non_null, valid_cnt, min_bits, max_bits)
}

/// Returns canonical quiet-NaN LE bytes (zero-padded to 8 B) for a floating-point `logical_type_id`.
fn canonical_float_nan_bytes(logical_type_id: u16) -> [u8; 8] {
    let mut out = [0u8; 8];
    match logical_type_id {
        TYPE_F16 => out[..2].copy_from_slice(&0x7E00u16.to_le_bytes()),
        TYPE_BF16 => out[..2].copy_from_slice(&0x7FC0u16.to_le_bytes()),
        TYPE_F32 => out[..4].copy_from_slice(&0x7FC0_0000u32.to_le_bytes()),
        TYPE_F64 => out.copy_from_slice(&0x7FF8_0000_0000_0000u64.to_le_bytes()),
        TYPE_FP8_E4M3FN => out[0] = 0x7F,
        TYPE_FP8_E5M2 => out[0] = 0x7E,
        TYPE_FP8_E4M3FNUZ | TYPE_FP8_E5M2FNUZ => out[0] = 0x80,
        TYPE_FP8_E8M0 => out[0] = 0xFF,
        _ => {}
    }
    out
}

/// Decodes IEEE-754 F16 / BF16 / F32 / F64 and OCP FP8 variants to `f64`.
pub fn decode_float_to_f64(type_id: u16, bytes: &[u8]) -> f64 {
    match type_id {
        TYPE_F32 => {
            let Some(arr) = bytes.get(..4).and_then(|s| <[u8; 4]>::try_from(s).ok()) else {
                return f64::NAN;
            };
            f32::from_le_bytes(arr) as f64
        }
        TYPE_F64 => {
            let Some(arr) = bytes.get(..8).and_then(|s| <[u8; 8]>::try_from(s).ok()) else {
                return f64::NAN;
            };
            f64::from_le_bytes(arr)
        }
        TYPE_BF16 => {
            let Some(arr) = bytes.get(..2).and_then(|s| <[u8; 2]>::try_from(s).ok()) else {
                return f64::NAN;
            };
            let upper = u16::from_le_bytes(arr) as u32;
            f32::from_bits(upper << 16) as f64
        }
        TYPE_F16 => {
            let Some(arr) = bytes.get(..2).and_then(|s| <[u8; 2]>::try_from(s).ok()) else {
                return f64::NAN;
            };
            f16_to_f32(u16::from_le_bytes(arr)) as f64
        }
        TYPE_FP8_E4M3FN => bytes
            .first()
            .map_or(f64::NAN, |&b| fp8_e4m3fn_to_f32(b) as f64),
        TYPE_FP8_E5M2 => bytes
            .first()
            .map_or(f64::NAN, |&b| fp8_e5m2_to_f32(b) as f64),
        TYPE_FP8_E4M3FNUZ => bytes
            .first()
            .map_or(f64::NAN, |&b| fp8_e4m3fnuz_to_f32(b) as f64),
        TYPE_FP8_E5M2FNUZ => bytes
            .first()
            .map_or(f64::NAN, |&b| fp8_e5m2fnuz_to_f32(b) as f64),
        TYPE_FP8_E8M0 => bytes
            .first()
            .map_or(f64::NAN, |&b| fp8_e8m0_to_f32(b) as f64),
        _ => f64::NAN,
    }
}

pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * (mant as f32) * 2.0f32.powi(-9)
    } else {
        sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
    }
}

fn fp8_e5m2_to_f32(b: u8) -> f32 {
    f16_to_f32((b as u16) << 8)
}

fn fp8_e4m3fnuz_to_f32(b: u8) -> f32 {
    if b == 0x80 {
        return f32::NAN;
    }
    if b == 0x00 {
        return 0.0;
    }
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 0 {
        sign * (mant as f32) * 2.0f32.powi(-10)
    } else {
        sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 8)
    }
}

fn fp8_e5m2fnuz_to_f32(b: u8) -> f32 {
    if b == 0x80 {
        return f32::NAN;
    }
    if b == 0x00 {
        return 0.0;
    }
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 2) & 0x1F;
    let mant = b & 0x03;
    if exp == 0 {
        sign * (mant as f32) * 2.0f32.powi(-17)
    } else {
        sign * (1.0 + (mant as f32) / 4.0) * 2.0f32.powi((exp as i32) - 16)
    }
}

fn fp8_e8m0_to_f32(b: u8) -> f32 {
    if b == 0xFF {
        f32::NAN
    } else if b == 0 {
        f32::from_bits(1u32 << 22) // 2^-127
    } else {
        f32::from_bits((b as u32) << 23) // 2^(b - 127)
    }
}

/// Typed predicate operand for lossless `i64`/`u64`/`TIMESTAMP_NS` (> 2^53) ZoneMap pruning (D7).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ZoneValue {
    I64(i64),
    U64(u64),
    F64(f64),
}

impl From<f64> for ZoneValue {
    fn from(v: f64) -> Self {
        Self::F64(v)
    }
}

impl From<i64> for ZoneValue {
    fn from(v: i64) -> Self {
        Self::I64(v)
    }
}

impl From<u64> for ZoneValue {
    fn from(v: u64) -> Self {
        Self::U64(v)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ZonePredicate {
    Eq(ZoneValue),
    Ne(ZoneValue),
    Lt(ZoneValue),
    Le(ZoneValue),
    Gt(ZoneValue),
    Ge(ZoneValue),
    IsNull,
    IsNotNull,
    IsNan,
    /// Negation of an inner predicate (`~pred`), preserving IEEE-754 `~(NaN > c) == true`.
    Not(SimpleZoneOp),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SimpleZoneOp {
    Eq(ZoneValue),
    Ne(ZoneValue),
    Lt(ZoneValue),
    Le(ZoneValue),
    Gt(ZoneValue),
    Ge(ZoneValue),
}

#[inline]
fn prune_ord<T: Copy + PartialOrd>(mn: T, mx: T, v: T, has_nan: bool, pred: ZonePredicate) -> bool {
    match pred {
        ZonePredicate::Eq(_) => v < mn || v > mx,
        ZonePredicate::Ne(_) => !has_nan && mn == mx && mn == v,
        ZonePredicate::Lt(_) => mn >= v,
        ZonePredicate::Le(_) => mn > v,
        ZonePredicate::Gt(_) => mx <= v,
        ZonePredicate::Ge(_) => mx < v,
        _ => false,
    }
}

#[inline]
fn prune_f64(mn: f64, mx: f64, v: f64, has_nan: bool, pred: ZonePredicate) -> bool {
    match pred {
        ZonePredicate::Eq(_) => v.is_nan() || v < mn || v > mx,
        ZonePredicate::Ne(_) => !has_nan && mn == mx && mn == v,
        ZonePredicate::Lt(_) => !v.is_nan() && mn >= v,
        ZonePredicate::Le(_) => !v.is_nan() && mn > v,
        ZonePredicate::Gt(_) => !v.is_nan() && mx <= v,
        ZonePredicate::Ge(_) => !v.is_nan() && mx < v,
        _ => false,
    }
}

/// Returns `true` iff a chunk with `stats` can be **soundly skipped** (guaranteed 0 matching rows).
/// Conservative: returns `false` whenever any row could possibly match.
/// Supports exact 64-bit integer comparisons (`i64`/`u64`/`TIMESTAMP_NS` > 2^53) without `f64`
/// precision loss (D7).
pub fn zone_map_can_prune(logical_type_id: u16, stats: &ZoneMapStats, pred: ZonePredicate) -> bool {
    if (stats.flags & COL_FLAG_HAS_ZONE_MAP) == 0 {
        return false;
    }
    let all_null = (stats.flags & COL_FLAG_ZONE_ALL_NULL) != 0;
    let has_nulls = (stats.flags & COL_FLAG_ZONE_HAS_NULLS) != 0;
    let has_nan = (stats.flags & COL_FLAG_ZONE_HAS_NAN) != 0;

    match pred {
        ZonePredicate::IsNull => return !has_nulls && !all_null,
        ZonePredicate::IsNotNull => return all_null,
        ZonePredicate::IsNan => return !has_nan || all_null,
        _ => {}
    }

    // For negated predicates `~(x op c)`, both NULL and NaN rows evaluate `x op c` to false in
    // Python (`BinaryExpr` + `UnaryExpr("~")`), so `~(x op c)` evaluates to TRUE on them — never
    // prune a chunk that contains any NULL or NaN (including all-NULL chunks).
    if let ZonePredicate::Not(op) = pred {
        if all_null || has_nulls || has_nan {
            return false;
        }
        let inv = match op {
            SimpleZoneOp::Eq(v) => ZonePredicate::Ne(v),
            SimpleZoneOp::Ne(v) => ZonePredicate::Eq(v),
            SimpleZoneOp::Lt(v) => ZonePredicate::Ge(v),
            SimpleZoneOp::Le(v) => ZonePredicate::Gt(v),
            SimpleZoneOp::Gt(v) => ZonePredicate::Le(v),
            SimpleZoneOp::Ge(v) => ZonePredicate::Lt(v),
        };
        return zone_map_can_prune(logical_type_id, stats, inv);
    }

    if all_null {
        return true;
    }

    let Some(width) = primitive_byte_width(logical_type_id) else {
        return false;
    };
    if width > 8 {
        return false;
    }

    let val = match pred {
        ZonePredicate::Eq(v)
        | ZonePredicate::Ne(v)
        | ZonePredicate::Lt(v)
        | ZonePredicate::Le(v)
        | ZonePredicate::Gt(v)
        | ZonePredicate::Ge(v) => v,
        _ => unreachable!(),
    };

    match logical_type_id {
        TYPE_BOOL | TYPE_U8 | TYPE_U16 | TYPE_U32 | TYPE_U64 => {
            let a = read_unsigned_le(logical_type_id, &stats.min[..width]);
            let b = read_unsigned_le(logical_type_id, &stats.max[..width]);
            match val {
                ZoneValue::U64(v) => prune_ord(a, b, v, has_nan, pred),
                ZoneValue::I64(v) => {
                    if v < 0 {
                        // Every unsigned value in [a, b] is strictly > v (< 0).
                        matches!(
                            pred,
                            ZonePredicate::Eq(_) | ZonePredicate::Lt(_) | ZonePredicate::Le(_)
                        )
                    } else {
                        prune_ord(a, b, v as u64, has_nan, pred)
                    }
                }
                ZoneValue::F64(v) => {
                    if a > (1u64 << 53) || b > (1u64 << 53) {
                        return false;
                    }
                    prune_f64(a as f64, b as f64, v, has_nan, pred)
                }
            }
        }
        TYPE_I8 | TYPE_I16 | TYPE_I32 | TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
            let a = read_signed_le(logical_type_id, &stats.min[..width]);
            let b = read_signed_le(logical_type_id, &stats.max[..width]);
            match val {
                ZoneValue::I64(v) => prune_ord(a, b, v, has_nan, pred),
                ZoneValue::U64(v) => {
                    if v <= i64::MAX as u64 {
                        prune_ord(a, b, v as i64, has_nan, pred)
                    } else {
                        // Every signed i64 in [a, b] is strictly < v (> i64::MAX).
                        matches!(
                            pred,
                            ZonePredicate::Eq(_) | ZonePredicate::Gt(_) | ZonePredicate::Ge(_)
                        )
                    }
                }
                ZoneValue::F64(v) => {
                    if a.unsigned_abs() > (1u64 << 53) || b.unsigned_abs() > (1u64 << 53) {
                        return false;
                    }
                    prune_f64(a as f64, b as f64, v, has_nan, pred)
                }
            }
        }
        TYPE_F16 | TYPE_BF16 | TYPE_F32 | TYPE_F64 | TYPE_FP8_E4M3FN | TYPE_FP8_E5M2
        | TYPE_FP8_E4M3FNUZ | TYPE_FP8_E5M2FNUZ | TYPE_FP8_E8M0 => {
            let mn = decode_float_to_f64(logical_type_id, &stats.min[..width]);
            let mx = decode_float_to_f64(logical_type_id, &stats.max[..width]);
            if mn.is_nan() || mx.is_nan() {
                // Non-null rows exist, all NaN: only `Ne` can match; `Eq`/`Lt`/`Le`/`Gt`/`Ge` can all prune!
                return !matches!(pred, ZonePredicate::Ne(_));
            }
            let fv = match val {
                ZoneValue::F64(v) => v,
                ZoneValue::I64(v) => {
                    if v.unsigned_abs() > (1u64 << 53) {
                        return false;
                    }
                    v as f64
                }
                ZoneValue::U64(v) => {
                    if v > (1u64 << 53) {
                        return false;
                    }
                    v as f64
                }
            };
            // Narrow floats (f32/f16/bf16) may be compared under either exact f64 promotion or
            // NEP-50 narrowed scalar precision (e.g. float32(0.1) == 0.1_f64): pruning is sound
            // across both semantics only if BOTH the raw f64 literal and the precision-quantized
            // literal independently allow pruning.
            let raw_prune = prune_f64(mn, mx, fv, has_nan, pred);
            if !raw_prune {
                return false;
            }
            let quantized = match logical_type_id {
                TYPE_F32 => {
                    let f32v = fv as f32;
                    if fv.is_finite() && !f32v.is_finite() {
                        None
                    } else {
                        Some(f32v as f64)
                    }
                }
                TYPE_F16 => {
                    let b = f64_to_f16_rne(fv);
                    if fv.is_finite() && (b & 0x7FFF) >= 0x7C00 {
                        None
                    } else {
                        Some(decode_float_to_f64(TYPE_F16, &b.to_le_bytes()))
                    }
                }
                TYPE_BF16 => {
                    let b = f64_to_bf16_rne(fv);
                    if fv.is_finite() && (b & 0x7FFF) >= 0x7F80 {
                        None
                    } else {
                        Some(decode_float_to_f64(TYPE_BF16, &b.to_le_bytes()))
                    }
                }
                _ => None,
            };
            if let Some(qv) = quantized {
                if qv.to_bits() != fv.to_bits() {
                    return prune_f64(mn, mx, qv, has_nan, pred);
                }
            }
            true
        }
        _ => false,
    }
}

/// Round-to-nearest-even IEEE-754 binary64 -> binary16 bits in a single rounding step
/// (avoids f64 -> f32 -> f16 double rounding; handles NaN/Inf/subnormals).
pub(crate) fn f64_to_f16_rne(v: f64) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0x7FF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 1023 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0010_0000_0000_0000;
        let shift = (43 - new_exp) as u32;
        let half_m = (m >> shift) as u16;
        let round_bit = (m >> (shift - 1)) & 1;
        let sticky = m & ((1u64 << (shift - 1)) - 1);
        let inc = u16::from(round_bit != 0 && (sticky != 0 || (half_m & 1) != 0));
        return sign | half_m.wrapping_add(inc);
    }
    let half_m = (mant >> 42) as u16;
    let round_bit = (mant >> 41) & 1;
    let sticky = mant & ((1u64 << 41) - 1);
    let inc = u16::from(round_bit != 0 && (sticky != 0 || (half_m & 1) != 0));
    sign | (((new_exp as u16) << 10) | half_m).wrapping_add(inc)
}

/// Round-to-nearest-even IEEE-754 binary64 -> bfloat16 bits in a single rounding step
/// (avoids f64 -> f32 -> bf16 double rounding; quiets NaN payloads instead of turning into Inf).
pub(crate) fn f64_to_bf16_rne(v: f64) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0x7FF {
        return sign | 0x7F80 | if mant != 0 { 0x0040 } else { 0 };
    }
    let new_exp = exp - 1023 + 127;
    if new_exp >= 255 {
        return sign | 0x7F80;
    }
    if new_exp <= 0 {
        if new_exp < -7 {
            return sign;
        }
        let m = mant | 0x0010_0000_0000_0000;
        let shift = (46 - new_exp) as u32;
        let half_m = (m >> shift) as u16;
        let round_bit = (m >> (shift - 1)) & 1;
        let sticky = m & ((1u64 << (shift - 1)) - 1);
        let inc = u16::from(round_bit != 0 && (sticky != 0 || (half_m & 1) != 0));
        return sign | half_m.wrapping_add(inc);
    }
    let half_m = (mant >> 45) as u16;
    let round_bit = (mant >> 44) & 1;
    let sticky = mant & ((1u64 << 44) - 1);
    let inc = u16::from(round_bit != 0 && (sticky != 0 || (half_m & 1) != 0));
    sign | (((new_exp as u16) << 7) | half_m).wrapping_add(inc)
}
