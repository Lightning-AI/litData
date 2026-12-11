//! Contract 1 Codecs (`NONE`, `BITPACK`, `LZ4`, `ZSTD`), 4 MiB Stripe CRCs,
//! and Scalar `ZoneMap` Construction & Sound Filter Pruning.

use crate::ldv2::format::{
    is_integer_or_timestamp, is_signed_int_or_ts, is_unsigned_int, primitive_byte_width, Ldv2Error,
    Ldv2Result, CODEC_BITPACK, CODEC_LZ4, CODEC_NONE, CODEC_ZSTD, COL_FLAG_HAS_ZONE_MAP,
    COL_FLAG_ZONE_ALL_NULL, COL_FLAG_ZONE_HAS_NAN, COL_FLAG_ZONE_HAS_NULLS, STRIPE_SIZE_BYTES,
    TYPE_BF16, TYPE_BOOL, TYPE_F16, TYPE_F32, TYPE_F64, TYPE_FP8_E4M3FN, TYPE_FP8_E5M2, TYPE_I16,
    TYPE_I32, TYPE_I64, TYPE_I8, TYPE_TIMESTAMP_NS, TYPE_TIMESTAMP_US, TYPE_U16, TYPE_U32,
    TYPE_U64, TYPE_U8,
};

use std::cell::RefCell;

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
// BITPACK Codec (Contract 1 §3.4)
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitpackParam {
    pub bit_width: u8, // 0..=32 (0 = per-frame adaptive, forbidden on unframed BITPACK)
    pub zigzag: bool,  // false = UNSIGNED, true = ZIGZAG
}

impl BitpackParam {
    pub fn from_wire(byte: u8) -> Ldv2Result<Self> {
        if (byte & 0x80) != 0 {
            return Err(Ldv2Error::InvalidFormat(format!(
                "BITPACK codec_param bit 7 must be 0, got {byte:#04x}"
            )));
        }
        let bit_width = byte & 0x3F;
        if bit_width > 32 {
            return Err(Ldv2Error::InvalidFormat(format!(
                "BITPACK bit_width {bit_width} exceeds 32"
            )));
        }
        let zigzag = (byte & 0x40) != 0;
        Ok(Self { bit_width, zigzag })
    }

    pub const fn to_wire(self) -> u8 {
        (self.bit_width & 0x3F) | ((self.zigzag as u8) << 6)
    }

    /// Validates `(dtype_id, bit_width, zigzag)` against the normative Contract 1 §3.4 table.
    /// `allow_zero_width` is true ONLY for `ColumnDescriptor.codec_param` on framed BITPACK.
    pub fn validate_for_dtype(self, dtype_id: u16, allow_zero_width: bool) -> Ldv2Result<()> {
        if !is_integer_or_timestamp(dtype_id) {
            return Err(Ldv2Error::InvalidFormat(format!(
                "BITPACK forbidden for non-integer dtype {dtype_id}"
            )));
        }
        if is_unsigned_int(dtype_id) && self.zigzag {
            return Err(Ldv2Error::InvalidFormat(format!(
                "BITPACK ZIGZAG forbidden for unsigned dtype {dtype_id}"
            )));
        }
        if self.bit_width == 0 {
            if allow_zero_width {
                return Ok(());
            }
            return Err(Ldv2Error::InvalidFormat(
                "BITPACK bit_width == 0 forbidden here".into(),
            ));
        }
        let type_bits = (primitive_byte_width(dtype_id).unwrap() * 8) as u8;
        let max_w = if is_signed_int_or_ts(dtype_id) && !self.zigzag {
            (type_bits - 1).min(32)
        } else {
            type_bits.min(32)
        };
        if self.bit_width > max_w {
            return Err(Ldv2Error::InvalidFormat(format!(
                "BITPACK bit_width {} exceeds max {} for dtype {} (zigzag={})",
                self.bit_width, max_w, dtype_id, self.zigzag
            )));
        }
        Ok(())
    }
}

#[inline]
const fn bit_mask(w: u8) -> u64 {
    if w == 64 {
        u64::MAX
    } else {
        (1u64 << w) - 1
    }
}

#[inline]
const fn zigzag_encode_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
const fn zigzag_decode_i32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ -((u & 1) as i32)
}

/// Computes the exact bitpacked byte length for `elem_count` values at width `w` (`1..=32`):
/// `ceil(elem_count / 8) * w`.
#[inline]
pub const fn bitpack_encoded_len(elem_count: usize, w: u8) -> usize {
    elem_count.div_ceil(8) * (w as usize)
}

/// Packs 8 `u32` values (each guaranteed `<= (1u64 << w) - 1`) into `w` bytes (LSB-first)
/// using branch-free SWAR `u128` register packing.
#[inline]
fn pack_block8(vals: &[u32; 8], w: u8, out: &mut [u8]) {
    let w_usize = w as usize;
    debug_assert_eq!(out.len(), w_usize);
    match w {
        8 => {
            out[0] = vals[0] as u8;
            out[1] = vals[1] as u8;
            out[2] = vals[2] as u8;
            out[3] = vals[3] as u8;
            out[4] = vals[4] as u8;
            out[5] = vals[5] as u8;
            out[6] = vals[6] as u8;
            out[7] = vals[7] as u8;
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
        _ => unreachable!("BITPACK bit_width validated to 1..=32"),
    }
}

/// Unpacks 8 `u32` values from `w` bytes (LSB-first) using branch-free SWAR `u128` extraction.
#[inline]
fn unpack_block8(inp: &[u8], w: u8, out: &mut [u32; 8]) {
    let w_usize = w as usize;
    debug_assert_eq!(inp.len(), w_usize);
    match w {
        8 => {
            out[0] = inp[0] as u32;
            out[1] = inp[1] as u32;
            out[2] = inp[2] as u32;
            out[3] = inp[3] as u32;
            out[4] = inp[4] as u32;
            out[5] = inp[5] as u32;
            out[6] = inp[6] as u32;
            out[7] = inp[7] as u32;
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
            out[0] = (acc as u32) & mask;
            out[1] = ((acc >> wu) as u32) & mask;
            out[2] = ((acc >> (wu * 2)) as u32) & mask;
            out[3] = ((acc >> (wu * 3)) as u32) & mask;
            out[4] = ((acc >> (wu * 4)) as u32) & mask;
            out[5] = ((acc >> (wu * 5)) as u32) & mask;
            out[6] = ((acc >> (wu * 6)) as u32) & mask;
            out[7] = ((acc >> (wu * 7)) as u32) & mask;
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
            out[0] = (lo as u32) & mask;
            out[1] = ((lo >> wu) as u32) & mask;
            out[2] = ((lo >> (wu * 2)) as u32) & mask;
            out[3] = ((lo >> (wu * 3)) as u32) & mask;
            out[4] = (upper as u32) & mask;
            out[5] = ((upper >> wu) as u32) & mask;
            out[6] = ((upper >> (wu * 2)) as u32) & mask;
            out[7] = ((upper >> (wu * 3)) as u32) & mask;
        }
        _ => unreachable!("BITPACK bit_width validated to 1..=32"),
    }
}

/// Auto-selects the tightest legal `BitpackParam` for a slice of native little-endian integer
/// bytes, or returns `None` if values exceed the 32-bit BITPACK domain (caller falls back to
/// `NONE` or `LZ4`).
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
        }));
    }

    if is_unsigned_int(dtype_id) {
        let max_v: u64 = match dtype_id {
            TYPE_BOOL | TYPE_U8 => native_bytes.iter().copied().max().unwrap_or(0) as u64,
            TYPE_U16 => native_bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]) as u64)
                .max()
                .unwrap_or(0),
            TYPE_U32 => native_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as u64)
                .max()
                .unwrap_or(0),
            TYPE_U64 => {
                let mut m = 0u64;
                for c in native_bytes.chunks_exact(8) {
                    let v = u64::from_le_bytes(c.try_into().unwrap());
                    if v > u32::MAX as u64 {
                        return Ok(None);
                    }
                    m = m.max(v);
                }
                m
            }
            _ => unreachable!(),
        };
        let bits = if max_v == 0 {
            1
        } else {
            (64 - max_v.leading_zeros()) as u8
        };
        Ok(Some(BitpackParam {
            bit_width: bits,
            zigzag: false,
        }))
    } else {
        let (min_v, max_v): (i64, i64) = match dtype_id {
            TYPE_I8 => {
                let mut lo = i8::MAX;
                let mut hi = i8::MIN;
                for &b in native_bytes {
                    let v = b as i8;
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                (lo as i64, hi as i64)
            }
            TYPE_I16 => {
                let mut lo = i16::MAX;
                let mut hi = i16::MIN;
                for c in native_bytes.chunks_exact(2) {
                    let v = i16::from_le_bytes([c[0], c[1]]);
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                (lo as i64, hi as i64)
            }
            TYPE_I32 => {
                let mut lo = i32::MAX;
                let mut hi = i32::MIN;
                for c in native_bytes.chunks_exact(4) {
                    let v = i32::from_le_bytes(c.try_into().unwrap());
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                (lo as i64, hi as i64)
            }
            TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
                let mut lo = i64::MAX;
                let mut hi = i64::MIN;
                for c in native_bytes.chunks_exact(8) {
                    let v = i64::from_le_bytes(c.try_into().unwrap());
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                (lo, hi)
            }
            _ => unreachable!(),
        };
        let type_bits = (elem_w * 8) as u8;
        if min_v >= 0 {
            let max_unsigned_limit = bit_mask((type_bits - 1).min(32));
            if (max_v as u64) <= max_unsigned_limit {
                let bits = if max_v == 0 {
                    1
                } else {
                    (64 - (max_v as u64).leading_zeros()) as u8
                };
                return Ok(Some(BitpackParam {
                    bit_width: bits,
                    zigzag: false,
                }));
            }
        }
        if min_v < i32::MIN as i64 || max_v > i32::MAX as i64 {
            return Ok(None);
        }
        // Monotonicity of zigzag: max(zigzag(v)) over [min_v, max_v] is max(zigzag(min_v), zigzag(max_v))!
        let max_zz = zigzag_encode_i32(min_v as i32).max(zigzag_encode_i32(max_v as i32));
        let bits = if max_zz == 0 {
            1
        } else {
            (32 - max_zz.leading_zeros()) as u8
        };
        Ok(Some(BitpackParam {
            bit_width: bits,
            zigzag: true,
        }))
    }
}

/// Monomorphized inner loop for encoding native little-endian elements into BITPACK wire bytes.
#[inline]
fn bitpack_encode_loop<F>(
    native_bytes: &[u8],
    elem_w: usize,
    w: u8,
    out: &mut [u8],
    mut convert: F,
) -> Ldv2Result<()>
where
    F: FnMut(&[u8]) -> Ldv2Result<u32>,
{
    let w_usize = w as usize;
    let block_in_bytes = 8 * elem_w;
    let full_blocks = native_bytes.len() / block_in_bytes;
    let mut vals = [0u32; 8];
    for bi in 0..full_blocks {
        let base = bi * block_in_bytes;
        for (k, slot) in vals.iter_mut().enumerate() {
            let off = base + k * elem_w;
            *slot = convert(&native_bytes[off..off + elem_w])?;
        }
        pack_block8(&vals, w, &mut out[bi * w_usize..(bi + 1) * w_usize]);
    }
    let rem_start = full_blocks * block_in_bytes;
    if rem_start < native_bytes.len() {
        vals = [0u32; 8];
        for (k, chunk) in native_bytes[rem_start..].chunks_exact(elem_w).enumerate() {
            vals[k] = convert(chunk)?;
        }
        pack_block8(
            &vals,
            w,
            &mut out[full_blocks * w_usize..(full_blocks + 1) * w_usize],
        );
    }
    Ok(())
}

/// Encodes native little-endian integer bytes directly into a pre-allocated BITPACK output slice.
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
            "native_bytes not a multiple of element width".into(),
        ));
    }
    let count = native_bytes.len() / elem_w;
    let w = param.bit_width;
    let out_len = bitpack_encoded_len(count, w);
    if out.len() != out_len {
        return Err(Ldv2Error::InvalidArgument(format!(
            "bitpack_encode_into output slice len {} != expected {out_len}",
            out.len()
        )));
    }
    let mask = bit_mask(w);
    let mask32 = mask as u32;
    let err_u = |v: u64| {
        Ldv2Error::InvalidArgument(format!(
            "unsigned value {v} exceeds {w}-bit BITPACK mask {mask}"
        ))
    };
    let err_s = |v: i64| {
        Ldv2Error::InvalidArgument(format!(
            "signed value {v} outside UNSIGNED {w}-bit BITPACK range [0..={mask}]"
        ))
    };
    let err_zz_dom = |v: i64| {
        Ldv2Error::InvalidArgument(format!("signed value {v} outside 32-bit ZIGZAG domain"))
    };
    let err_zz_mask = |zz: u32, v: i64| {
        Ldv2Error::InvalidArgument(format!(
            "zigzag value {zz} (from {v}) exceeds {w}-bit BITPACK mask {mask}"
        ))
    };

    match (dtype_id, param.zigzag) {
        (TYPE_BOOL | TYPE_U8, _) => bitpack_encode_loop(native_bytes, 1, w, out, |c| {
            let v = c[0] as u32;
            if v > mask32 {
                return Err(err_u(v as u64));
            }
            Ok(v)
        }),
        (TYPE_U16, _) => bitpack_encode_loop(native_bytes, 2, w, out, |c| {
            let v = u16::from_le_bytes([c[0], c[1]]) as u32;
            if v > mask32 {
                return Err(err_u(v as u64));
            }
            Ok(v)
        }),
        (TYPE_U32, _) => bitpack_encode_loop(native_bytes, 4, w, out, |c| {
            let v = u32::from_le_bytes(c.try_into().unwrap());
            if v > mask32 {
                return Err(err_u(v as u64));
            }
            Ok(v)
        }),
        (TYPE_U64, _) => bitpack_encode_loop(native_bytes, 8, w, out, |c| {
            let v = u64::from_le_bytes(c.try_into().unwrap());
            if v > mask {
                return Err(err_u(v));
            }
            Ok(v as u32)
        }),
        (TYPE_I8, false) => bitpack_encode_loop(native_bytes, 1, w, out, |c| {
            let v = c[0] as i8;
            if v < 0 || (v as u32) > mask32 {
                return Err(err_s(v as i64));
            }
            Ok(v as u32)
        }),
        (TYPE_I16, false) => bitpack_encode_loop(native_bytes, 2, w, out, |c| {
            let v = i16::from_le_bytes([c[0], c[1]]);
            if v < 0 || (v as u32) > mask32 {
                return Err(err_s(v as i64));
            }
            Ok(v as u32)
        }),
        (TYPE_I32, false) => bitpack_encode_loop(native_bytes, 4, w, out, |c| {
            let v = i32::from_le_bytes(c.try_into().unwrap());
            if v < 0 || (v as u32) > mask32 {
                return Err(err_s(v as i64));
            }
            Ok(v as u32)
        }),
        (TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS, false) => {
            bitpack_encode_loop(native_bytes, 8, w, out, |c| {
                let v = i64::from_le_bytes(c.try_into().unwrap());
                if v < 0 || (v as u64) > mask {
                    return Err(err_s(v));
                }
                Ok(v as u32)
            })
        }
        (TYPE_I8, true) => bitpack_encode_loop(native_bytes, 1, w, out, |c| {
            let v = (c[0] as i8) as i32;
            let zz = zigzag_encode_i32(v);
            if zz > mask32 {
                return Err(err_zz_mask(zz, v as i64));
            }
            Ok(zz)
        }),
        (TYPE_I16, true) => bitpack_encode_loop(native_bytes, 2, w, out, |c| {
            let v = i16::from_le_bytes([c[0], c[1]]) as i32;
            let zz = zigzag_encode_i32(v);
            if zz > mask32 {
                return Err(err_zz_mask(zz, v as i64));
            }
            Ok(zz)
        }),
        (TYPE_I32, true) => bitpack_encode_loop(native_bytes, 4, w, out, |c| {
            let v = i32::from_le_bytes(c.try_into().unwrap());
            let zz = zigzag_encode_i32(v);
            if zz > mask32 {
                return Err(err_zz_mask(zz, v as i64));
            }
            Ok(zz)
        }),
        (TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS, true) => {
            bitpack_encode_loop(native_bytes, 8, w, out, |c| {
                let v = i64::from_le_bytes(c.try_into().unwrap());
                if v < i32::MIN as i64 || v > i32::MAX as i64 {
                    return Err(err_zz_dom(v));
                }
                let zz = zigzag_encode_i32(v as i32);
                if zz > mask32 {
                    return Err(err_zz_mask(zz, v));
                }
                Ok(zz)
            })
        }
        _ => unreachable!(),
    }
}

/// Encodes native little-endian integer bytes into BITPACK wire bytes (8-element LSB-first blocks).
pub fn bitpack_encode(
    dtype_id: u16,
    param: BitpackParam,
    native_bytes: &[u8],
) -> Ldv2Result<Vec<u8>> {
    param.validate_for_dtype(dtype_id, false)?;
    let elem_w = primitive_byte_width(dtype_id).unwrap();
    if !native_bytes.len().is_multiple_of(elem_w) {
        return Err(Ldv2Error::InvalidArgument(
            "native_bytes not a multiple of element width".into(),
        ));
    }
    let count = native_bytes.len() / elem_w;
    let out_len = bitpack_encoded_len(count, param.bit_width);
    let mut out = vec![0u8; out_len];
    bitpack_encode_into(dtype_id, param, native_bytes, &mut out)?;
    Ok(out)
}

/// Monomorphized inner loop for decoding BITPACK blocks directly into a pre-allocated output slice.
#[inline]
fn bitpack_decode_loop<const ELEM_W: usize, F>(
    packed: &[u8],
    w: u8,
    elem_count: usize,
    out: &mut [u8],
    mut write_elem: F,
) -> Ldv2Result<()>
where
    F: FnMut(u32, &mut [u8]),
{
    let w_usize = w as usize;
    let full_blocks = elem_count / 8;
    let mut block_vals = [0u32; 8];

    for bi in 0..full_blocks {
        unpack_block8(
            &packed[bi * w_usize..(bi + 1) * w_usize],
            w,
            &mut block_vals,
        );
        let dst_base = bi * 8 * ELEM_W;
        for (k, &u) in block_vals.iter().enumerate() {
            let off = dst_base + k * ELEM_W;
            write_elem(u, &mut out[off..off + ELEM_W]);
        }
    }

    let rem = elem_count - full_blocks * 8;
    if rem > 0 {
        unpack_block8(
            &packed[full_blocks * w_usize..(full_blocks + 1) * w_usize],
            w,
            &mut block_vals,
        );
        let dst_base = full_blocks * 8 * ELEM_W;
        for (k, &u) in block_vals[..rem].iter().enumerate() {
            let off = dst_base + k * ELEM_W;
            write_elem(u, &mut out[off..off + ELEM_W]);
        }
        // Reject non-zero trailing padded slots in partial final block.
        for &pad in &block_vals[rem..8] {
            if pad != 0 {
                return Err(Ldv2Error::InvalidFormat(
                    "non-zero trailing element padding in partial BITPACK block".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Decodes BITPACK wire bytes directly into a pre-allocated native little-endian output slice.
pub fn bitpack_decode_into(
    dtype_id: u16,
    param: BitpackParam,
    packed: &[u8],
    elem_count: usize,
    out: &mut [u8],
) -> Ldv2Result<()> {
    param.validate_for_dtype(dtype_id, false)?;
    let elem_w = primitive_byte_width(dtype_id).unwrap();
    let w = param.bit_width;
    let expected_len = bitpack_encoded_len(elem_count, w);
    if packed.len() != expected_len {
        return Err(Ldv2Error::InvalidFormat(format!(
            "BITPACK byte length mismatch: expected {expected_len}, got {}",
            packed.len()
        )));
    }
    let expected_out = elem_count
        .checked_mul(elem_w)
        .ok_or_else(|| Ldv2Error::InvalidFormat("bitpack_decode size overflow".into()))?;
    if out.len() != expected_out {
        return Err(Ldv2Error::InvalidArgument(format!(
            "bitpack_decode_into output slice len {} != expected {expected_out}",
            out.len()
        )));
    }

    match (dtype_id, param.zigzag) {
        (TYPE_U8, _) => bitpack_decode_loop::<1, _>(packed, w, elem_count, out, |u, dst| {
            dst[0] = u as u8;
        }),
        (TYPE_U16, _) => bitpack_decode_loop::<2, _>(packed, w, elem_count, out, |u, dst| {
            dst.copy_from_slice(&(u as u16).to_le_bytes());
        }),
        (TYPE_U32, _) => bitpack_decode_loop::<4, _>(packed, w, elem_count, out, |u, dst| {
            dst.copy_from_slice(&u.to_le_bytes());
        }),
        (TYPE_U64, _) => bitpack_decode_loop::<8, _>(packed, w, elem_count, out, |u, dst| {
            dst.copy_from_slice(&(u as u64).to_le_bytes());
        }),
        (TYPE_I8, false) => bitpack_decode_loop::<1, _>(packed, w, elem_count, out, |u, dst| {
            dst[0] = u as u8;
        }),
        (TYPE_I8, true) => bitpack_decode_loop::<1, _>(packed, w, elem_count, out, |u, dst| {
            dst[0] = (zigzag_decode_i32(u) as i8) as u8;
        }),
        (TYPE_I16, false) => bitpack_decode_loop::<2, _>(packed, w, elem_count, out, |u, dst| {
            dst.copy_from_slice(&(u as i16).to_le_bytes());
        }),
        (TYPE_I16, true) => bitpack_decode_loop::<2, _>(packed, w, elem_count, out, |u, dst| {
            dst.copy_from_slice(&(zigzag_decode_i32(u) as i16).to_le_bytes());
        }),
        (TYPE_I32, false) => bitpack_decode_loop::<4, _>(packed, w, elem_count, out, |u, dst| {
            dst.copy_from_slice(&(u as i32).to_le_bytes());
        }),
        (TYPE_I32, true) => bitpack_decode_loop::<4, _>(packed, w, elem_count, out, |u, dst| {
            dst.copy_from_slice(&zigzag_decode_i32(u).to_le_bytes());
        }),
        (TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS, false) => {
            bitpack_decode_loop::<8, _>(packed, w, elem_count, out, |u, dst| {
                dst.copy_from_slice(&(u as i64).to_le_bytes());
            })
        }
        (TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS, true) => {
            bitpack_decode_loop::<8, _>(packed, w, elem_count, out, |u, dst| {
                dst.copy_from_slice(&(zigzag_decode_i32(u) as i64).to_le_bytes());
            })
        }
        _ => unreachable!(),
    }
}

/// Decodes BITPACK wire bytes back into `elem_count` native little-endian elements.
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

/// Compresses one frame payload. For `LZ4`/`ZSTD`, falls back to `CODEC_NONE` if compressed
/// output is not strictly smaller than `raw` (returning `(actual_codec_id, actual_codec_param, bytes)`).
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
            let effective = if requested.bit_width == 0 {
                match choose_bitpack_param(dtype, raw)? {
                    Some(p) => p,
                    None => return Ok((CODEC_NONE, 0, raw.to_vec())),
                }
            } else {
                requested
            };
            let packed = bitpack_encode(dtype, effective, raw)?;
            if requested.bit_width == 0 && packed.len() >= raw.len() {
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
            let elem_w = primitive_byte_width(dtype).unwrap();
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

// =============================================================================
// 4 MiB Stripe CRCs (Contract 1 §4.2)
// =============================================================================

pub fn compute_stripe_crcs(data: &[u8]) -> Vec<u32> {
    if data.is_empty() {
        return Vec::new();
    }
    data.chunks(STRIPE_SIZE_BYTES).map(crc32c::crc32c).collect()
}

pub fn verify_stripe_crcs(data: &[u8], stored_crcs: &[u32]) -> Ldv2Result<()> {
    let expected_count = data.len().div_ceil(STRIPE_SIZE_BYTES);
    if stored_crcs.len() != expected_count {
        return Err(Ldv2Error::InvalidFormat(format!(
            "stripe CRC count {} != expected {expected_count}",
            stored_crcs.len()
        )));
    }
    for (i, (stripe, &stored)) in data
        .chunks(STRIPE_SIZE_BYTES)
        .zip(stored_crcs.iter())
        .enumerate()
    {
        let computed = crc32c::crc32c(stripe);
        if computed != stored {
            return Err(Ldv2Error::Corruption(format!(
                "stripe {i} CRC32C mismatch: stored={stored:#010x}, computed={computed:#010x}"
            )));
        }
    }
    Ok(())
}

// =============================================================================
// Scalar ZoneMaps & Sound Filter Pushdown (Contract 1 §4.2)
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ZoneMapStats {
    pub flags: u16, // COL_FLAG_HAS_ZONE_MAP | COL_FLAG_ZONE_HAS_NULLS | COL_FLAG_ZONE_ALL_NULL | COL_FLAG_ZONE_HAS_NAN
    pub min: [u8; 8],
    pub max: [u8; 8],
}

/// Computes scalar `ZoneMapStats` for `<= 8 B` scalar columns over non-null, non-NaN values.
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

    let mut has_nulls = false;
    let mut has_nan = false;
    let mut non_null_count = 0u32;
    let mut valid_value_count = 0u32;

    let mut min_u64 = u64::MAX;
    let mut max_u64 = u64::MIN;
    let mut min_i64 = i64::MAX;
    let mut max_i64 = i64::MIN;
    let mut min_f64 = f64::INFINITY;
    let mut max_f64 = f64::NEG_INFINITY;
    let mut min_raw = [0u8; 8];
    let mut max_raw = [0u8; 8];

    for row in 0..num_rows as usize {
        if let Some(bm) = validity_bitmap {
            let valid = (bm[row >> 3] >> (row & 7)) & 1;
            if valid == 0 {
                has_nulls = true;
                continue;
            }
        }
        non_null_count += 1;

        match logical_type_id {
            TYPE_BOOL => {
                let v = if is_bitpacked_bool {
                    (raw_bytes[row >> 3] >> (row & 7)) & 1
                } else {
                    raw_bytes[row]
                } as u64;
                min_u64 = min_u64.min(v);
                max_u64 = max_u64.max(v);
                valid_value_count += 1;
            }
            TYPE_U8 | TYPE_U16 | TYPE_U32 | TYPE_U64 => {
                let v =
                    read_unsigned_le(logical_type_id, &raw_bytes[row * width..(row + 1) * width]);
                min_u64 = min_u64.min(v);
                max_u64 = max_u64.max(v);
                valid_value_count += 1;
            }
            TYPE_I8 | TYPE_I16 | TYPE_I32 | TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
                let v = read_signed_le(logical_type_id, &raw_bytes[row * width..(row + 1) * width]);
                min_i64 = min_i64.min(v);
                max_i64 = max_i64.max(v);
                valid_value_count += 1;
            }
            TYPE_F16 | TYPE_BF16 | TYPE_F32 | TYPE_F64 | TYPE_FP8_E4M3FN | TYPE_FP8_E5M2 => {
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
            _ => unreachable!(),
        }
    }

    let mut flags = COL_FLAG_HAS_ZONE_MAP;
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
        // Non-null rows exist, all NaN.
        return Ok(ZoneMapStats {
            flags,
            min: [0; 8],
            max: [0; 8],
        });
    }

    let (min, max) = match logical_type_id {
        TYPE_BOOL | TYPE_U8 | TYPE_U16 | TYPE_U32 | TYPE_U64 => {
            let mut mn = [0u8; 8];
            let mut mx = [0u8; 8];
            mn[..width].copy_from_slice(&min_u64.to_le_bytes()[..width]);
            mx[..width].copy_from_slice(&max_u64.to_le_bytes()[..width]);
            (mn, mx)
        }
        TYPE_I8 | TYPE_I16 | TYPE_I32 | TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
            let mut mn = [0u8; 8];
            let mut mx = [0u8; 8];
            mn[..width].copy_from_slice(&min_i64.to_le_bytes()[..width]);
            mx[..width].copy_from_slice(&max_i64.to_le_bytes()[..width]);
            (mn, mx)
        }
        _ => (min_raw, max_raw),
    };

    Ok(ZoneMapStats { flags, min, max })
}

/// Decodes IEEE-754 F16 / BF16 / F32 / F64 and OCP FP8_E4M3FN / FP8_E5M2 to `f64`.
pub fn decode_float_to_f64(type_id: u16, bytes: &[u8]) -> f64 {
    match type_id {
        TYPE_F32 => f32::from_le_bytes(bytes[..4].try_into().unwrap()) as f64,
        TYPE_F64 => f64::from_le_bytes(bytes[..8].try_into().unwrap()),
        TYPE_BF16 => {
            let upper = u16::from_le_bytes(bytes[..2].try_into().unwrap()) as u32;
            f32::from_bits(upper << 16) as f64
        }
        TYPE_F16 => f16_to_f32(u16::from_le_bytes(bytes[..2].try_into().unwrap())) as f64,
        TYPE_FP8_E4M3FN => fp8_e4m3fn_to_f32(bytes[0]) as f64,
        TYPE_FP8_E5M2 => fp8_e5m2_to_f32(bytes[0]) as f64,
        _ => f64::NAN,
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16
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
    // IEEE 1-5-2 shares exact exponent bias (15) with IEEE binary16!
    f16_to_f32((b as u16) << 8)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ZonePredicate {
    Eq(f64),
    Ne(f64),
    Lt(f64),
    Le(f64),
    Gt(f64),
    Ge(f64),
    IsNull,
    IsNotNull,
    IsNan,
    /// Negation of an inner predicate (`~pred`), preserving IEEE-754 `~(NaN > c) == true`.
    Not(SimpleZoneOp),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SimpleZoneOp {
    Eq(f64),
    Ne(f64),
    Lt(f64),
    Le(f64),
    Gt(f64),
    Ge(f64),
}

/// Returns `true` iff a chunk with `stats` can be **soundly skipped** (guaranteed 0 matching rows).
/// Conservative: returns `false` whenever any row could possibly match.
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
    let (mn, mx) = match logical_type_id {
        TYPE_BOOL | TYPE_U8 | TYPE_U16 | TYPE_U32 | TYPE_U64 => {
            let a = read_unsigned_le(logical_type_id, &stats.min[..width]);
            let b = read_unsigned_le(logical_type_id, &stats.max[..width]);
            if a > (1u64 << 53) || b > (1u64 << 53) {
                return false;
            }
            (a as f64, b as f64)
        }
        TYPE_I8 | TYPE_I16 | TYPE_I32 | TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
            // Guard against f64 precision loss above 2^53 for i64/timestamps.
            let a = read_signed_le(logical_type_id, &stats.min[..width]);
            let b = read_signed_le(logical_type_id, &stats.max[..width]);
            if a.unsigned_abs() > (1u64 << 53) || b.unsigned_abs() > (1u64 << 53) {
                return false;
            }
            (a as f64, b as f64)
        }
        _ => (
            decode_float_to_f64(logical_type_id, &stats.min[..width]),
            decode_float_to_f64(logical_type_id, &stats.max[..width]),
        ),
    };

    // Normalize -0.0 == +0.0 (IEEE-754 equality already satisfies -0.0 == +0.0 in Rust!).
    match pred {
        ZonePredicate::Eq(v) => {
            if v.is_nan() {
                true
            } else {
                v < mn || v > mx
            }
        }
        ZonePredicate::Ne(v) => !has_nan && mn == mx && mn == v,
        ZonePredicate::Lt(v) => !v.is_nan() && mn >= v,
        ZonePredicate::Le(v) => !v.is_nan() && mn > v,
        ZonePredicate::Gt(v) => !v.is_nan() && mx <= v,
        ZonePredicate::Ge(v) => !v.is_nan() && mx < v,
        ZonePredicate::IsNull
        | ZonePredicate::IsNotNull
        | ZonePredicate::IsNan
        | ZonePredicate::Not(_) => {
            unreachable!()
        }
    }
}
