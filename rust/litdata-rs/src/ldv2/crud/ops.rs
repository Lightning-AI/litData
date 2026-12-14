//! Core zero-copy Rust column operations for LDV2 CRUD:
//! - Predicate AST evaluation (`evaluate_pred`)
//! - Sparse row-patch overlay merge & take (`merge_sparse_overlay_column`, `take_merged_sparse_overlay`)
//! - Direct buffer patching (`patch_decoded_column_broadcast`, `patch_decoded_column_sparse`, `build_sparse_patch_column`)
//! - Multi-chunk column concatenation (`concat_decoded_columns`)
//! - Default synthesis & `DecodedColumn` -> `ColumnInput` conversion

use std::collections::{HashMap, HashSet};

use roaring::RoaringBitmap;

use crate::ldv2::codecs::{decode_float_to_f64, f16_to_f32, f64_to_bf16_rne, f64_to_f16_rne};
use crate::ldv2::crud::{CmpOp, ColSchemaSpec, CrudPred, ScalarValue};
use crate::ldv2::format::{
    is_integer_or_timestamp, is_sub_byte_dtype, primitive_byte_width, tensor_row_byte_width,
    Ldv2Error, Ldv2Result, CODEC_BITPACK, CODEC_NONE, TYPE_ARROW_PASSTHROUGH, TYPE_BF16,
    TYPE_BINARY, TYPE_BLOB_REF, TYPE_BOOL, TYPE_COMPLEX128, TYPE_COMPLEX64, TYPE_F16, TYPE_F32,
    TYPE_F64, TYPE_FIXED_TENSOR, TYPE_FP8_E4M3FN, TYPE_FP8_E4M3FNUZ, TYPE_FP8_E5M2,
    TYPE_FP8_E5M2FNUZ, TYPE_FP8_E8M0, TYPE_I16, TYPE_I32, TYPE_I64, TYPE_I8, TYPE_LIST,
    TYPE_TEMPORAL_ARRAY, TYPE_TIMESTAMP_NS, TYPE_TIMESTAMP_US, TYPE_U16, TYPE_U32, TYPE_U64,
    TYPE_U8, TYPE_UTF8, TYPE_VAR_TENSOR, TYPE_VIDEO_SEGMENT,
};
use crate::ldv2::reader::{slice_decoded_column, ChunkReaderV2, DecodedColumn, DecodedValues};
use crate::ldv2::writer::{ColumnInput, ColumnPayload};

/// Packs per-row `0/1` validity flags into an LSB-first validity bitmap.
pub fn pack_u8_to_bitmap(flags: &[u8]) -> Vec<u8> {
    let nbytes = flags.len().div_ceil(8);
    let mut bm = vec![0u8; nbytes];
    for (i, &f) in flags.iter().enumerate() {
        if f != 0 {
            bm[i >> 3] |= 1u8 << (i & 7);
        }
    }
    bm
}

#[inline]
pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn invert_cmp_op(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Eq => CmpOp::Eq,
        CmpOp::Ne => CmpOp::Ne,
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Le => CmpOp::Ge,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Ge => CmpOp::Le,
    }
}

#[inline]
fn cmp_ord<T: PartialOrd>(a: T, b: T, op: CmpOp) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

/// Exact comparison between an `i128` integer (`i64`/`u64` range) and an IEEE-754 `f64`
/// with zero precision loss above `2^53`.
#[inline]
/// Exact comparison of an `i128` integer against an `f64` without precision loss above `2^53`.
pub(crate) fn cmp_i128_f64(x: i128, rhs_f: f64, op: CmpOp) -> bool {
    if rhs_f.is_nan() {
        return matches!(op, CmpOp::Ne);
    }
    if rhs_f.is_infinite() {
        return if rhs_f.is_sign_positive() {
            matches!(op, CmpOp::Lt | CmpOp::Le | CmpOp::Ne)
        } else {
            matches!(op, CmpOp::Gt | CmpOp::Ge | CmpOp::Ne)
        };
    }
    // Every finite f64 with magnitude >= 2^64 lies strictly outside [i64::MIN, u64::MAX].
    if rhs_f < (i128::MIN as f64) {
        return matches!(op, CmpOp::Gt | CmpOp::Ge | CmpOp::Ne);
    }
    if rhs_f >= 170_141_183_460_469_231_731_687_303_715_884_105_728.0 {
        return matches!(op, CmpOp::Lt | CmpOp::Le | CmpOp::Ne);
    }
    let f_floor = rhs_f.floor();
    let fi = f_floor as i128;
    if rhs_f == f_floor {
        cmp_ord(x, fi, op)
    } else {
        // fi < rhs_f < fi + 1, so x != rhs_f always; x <= fi <=> x < rhs_f.
        match op {
            CmpOp::Eq => false,
            CmpOp::Ne => true,
            CmpOp::Lt | CmpOp::Le => x <= fi,
            CmpOp::Gt | CmpOp::Ge => x > fi,
        }
    }
}

fn scalar_as_f64(v: &ScalarValue) -> Option<f64> {
    match v {
        ScalarValue::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        ScalarValue::I64(x) => Some(*x as f64),
        ScalarValue::U64(x) => Some(*x as f64),
        ScalarValue::F64(x) => Some(*x),
        _ => None,
    }
}

fn scalar_as_i128(v: &ScalarValue) -> Option<i128> {
    match v {
        ScalarValue::Bool(b) => Some(if *b { 1 } else { 0 }),
        ScalarValue::I64(x) => Some(*x as i128),
        ScalarValue::U64(x) => Some(*x as i128),
        _ => None,
    }
}

fn fill_cross_type_cmp(
    out: &mut [bool],
    validity: Option<&[u8]>,
    op: CmpOp,
    col_name: &str,
) -> Ldv2Result<()> {
    match op {
        CmpOp::Eq => Ok(()),
        CmpOp::Ne => {
            for (i, slot) in out.iter_mut().enumerate() {
                if validity.is_none_or(|v| v[i] != 0) {
                    *slot = true;
                }
            }
            Ok(())
        }
        _ => Err(Ldv2Error::UnsupportedFeature(format!(
            "cannot order-compare column '{col_name}' against incompatible type"
        ))),
    }
}

/// Evaluates a single-column comparison predicate directly on raw `DecodedColumn` bytes.
fn eval_cmp_scalar(col: &DecodedColumn, op: CmpOp, val: &ScalarValue) -> Ldv2Result<Vec<bool>> {
    let n = col.num_rows;
    let mut out = vec![false; n];
    if n == 0 || matches!(val, ScalarValue::Null) {
        return Ok(out);
    }
    let validity = col.validity.as_deref();

    match &col.values {
        DecodedValues::Fixed { data, .. } => {
            macro_rules! cmp_int_loop {
                ($ty:ty, $width:expr) => {{
                    if let Some(rhs_i) = scalar_as_i128(val) {
                        for i in 0..n {
                            if validity.is_some_and(|v| v[i] == 0) {
                                continue;
                            }
                            let x = <$ty>::from_le_bytes(
                                data[i * $width..(i + 1) * $width].try_into().unwrap(),
                            ) as i128;
                            out[i] = cmp_ord(x, rhs_i, op);
                        }
                    } else if let Some(rhs_f) = scalar_as_f64(val) {
                        for i in 0..n {
                            if validity.is_some_and(|v| v[i] == 0) {
                                continue;
                            }
                            let x = <$ty>::from_le_bytes(
                                data[i * $width..(i + 1) * $width].try_into().unwrap(),
                            ) as i128;
                            out[i] = cmp_i128_f64(x, rhs_f, op);
                        }
                    } else {
                        fill_cross_type_cmp(&mut out, validity, op, &col.name)?;
                    }
                }};
            }

            match col.logical_type_id {
                TYPE_BOOL => {
                    if let Some(rhs) = scalar_as_i128(val) {
                        for i in 0..n {
                            if validity.is_some_and(|v| v[i] == 0) {
                                continue;
                            }
                            let x = if data[i] != 0 { 1i128 } else { 0i128 };
                            out[i] = cmp_ord(x, rhs, op);
                        }
                    } else if let Some(rhs_f) = scalar_as_f64(val) {
                        for i in 0..n {
                            if validity.is_some_and(|v| v[i] == 0) {
                                continue;
                            }
                            let x = if data[i] != 0 { 1i128 } else { 0i128 };
                            out[i] = cmp_i128_f64(x, rhs_f, op);
                        }
                    } else {
                        fill_cross_type_cmp(&mut out, validity, op, &col.name)?;
                    }
                }
                TYPE_I8 => cmp_int_loop!(i8, 1),
                TYPE_I16 => cmp_int_loop!(i16, 2),
                TYPE_I32 => cmp_int_loop!(i32, 4),
                TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => cmp_int_loop!(i64, 8),
                TYPE_U8 => cmp_int_loop!(u8, 1),
                TYPE_U16 => cmp_int_loop!(u16, 2),
                TYPE_U32 => cmp_int_loop!(u32, 4),
                TYPE_U64 => cmp_int_loop!(u64, 8),
                TYPE_F16 => {
                    if let Some(rhs_i) = scalar_as_i128(val) {
                        let rev = invert_cmp_op(op);
                        for i in 0..n {
                            if validity.is_some_and(|v| v[i] == 0) {
                                continue;
                            }
                            let bits =
                                u16::from_le_bytes(data[i * 2..i * 2 + 2].try_into().unwrap());
                            let x = f16_to_f32(bits) as f64;
                            out[i] = cmp_i128_f64(rhs_i, x, rev);
                        }
                    } else if let Some(rhs_f64) = scalar_as_f64(val) {
                        let qbits = f64_to_f16_rne(rhs_f64);
                        let use_f16 = rhs_f64.is_finite() && (qbits & 0x7FFF) < 0x7C00;
                        let rhs_f16 = f16_to_f32(qbits);
                        for i in 0..n {
                            if validity.is_some_and(|v| v[i] == 0) {
                                continue;
                            }
                            let bits =
                                u16::from_le_bytes(data[i * 2..i * 2 + 2].try_into().unwrap());
                            let x = f16_to_f32(bits);
                            out[i] = if use_f16 {
                                cmp_ord(x, rhs_f16, op)
                            } else {
                                cmp_ord(x as f64, rhs_f64, op)
                            };
                        }
                    } else {
                        fill_cross_type_cmp(&mut out, validity, op, &col.name)?;
                    }
                }
                TYPE_BF16 => {
                    if let Some(rhs_i) = scalar_as_i128(val) {
                        let rev = invert_cmp_op(op);
                        for i in 0..n {
                            if validity.is_some_and(|v| v[i] == 0) {
                                continue;
                            }
                            let bits =
                                u16::from_le_bytes(data[i * 2..i * 2 + 2].try_into().unwrap());
                            let x = bf16_to_f32(bits) as f64;
                            out[i] = cmp_i128_f64(rhs_i, x, rev);
                        }
                    } else if let Some(rhs_f64) = scalar_as_f64(val) {
                        let qbits = f64_to_bf16_rne(rhs_f64);
                        let use_bf16 = rhs_f64.is_finite() && (qbits & 0x7FFF) < 0x7F80;
                        let rhs_bf16 = bf16_to_f32(qbits);
                        for i in 0..n {
                            if validity.is_some_and(|v| v[i] == 0) {
                                continue;
                            }
                            let bits =
                                u16::from_le_bytes(data[i * 2..i * 2 + 2].try_into().unwrap());
                            let x = bf16_to_f32(bits);
                            out[i] = if use_bf16 {
                                cmp_ord(x, rhs_bf16, op)
                            } else {
                                cmp_ord(x as f64, rhs_f64, op)
                            };
                        }
                    } else {
                        fill_cross_type_cmp(&mut out, validity, op, &col.name)?;
                    }
                }
                TYPE_F32 => {
                    if let Some(rhs_i) = scalar_as_i128(val) {
                        let rev = invert_cmp_op(op);
                        for i in 0..n {
                            if validity.is_some_and(|v| v[i] == 0) {
                                continue;
                            }
                            let x = f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap())
                                as f64;
                            out[i] = cmp_i128_f64(rhs_i, x, rev);
                        }
                    } else if let Some(rhs_f64) = scalar_as_f64(val) {
                        // Match NumPy 2.x NEP 50: float32 array vs Python float compares at f32 precision when within f32 range.
                        let rhs_f32 = rhs_f64 as f32;
                        let use_f32 = rhs_f64.is_finite() && rhs_f32.is_finite();
                        for i in 0..n {
                            if validity.is_some_and(|v| v[i] == 0) {
                                continue;
                            }
                            let x = f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
                            out[i] = if use_f32 {
                                cmp_ord(x, rhs_f32, op)
                            } else {
                                cmp_ord(x as f64, rhs_f64, op)
                            };
                        }
                    } else {
                        fill_cross_type_cmp(&mut out, validity, op, &col.name)?;
                    }
                }
                TYPE_F64 => {
                    if let Some(rhs_i) = scalar_as_i128(val) {
                        let rev = invert_cmp_op(op);
                        for i in 0..n {
                            if validity.is_some_and(|v| v[i] == 0) {
                                continue;
                            }
                            let x = f64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap());
                            out[i] = cmp_i128_f64(rhs_i, x, rev);
                        }
                    } else if let Some(rhs_f64) = scalar_as_f64(val) {
                        for i in 0..n {
                            if validity.is_some_and(|v| v[i] == 0) {
                                continue;
                            }
                            let x = f64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap());
                            out[i] = cmp_ord(x, rhs_f64, op);
                        }
                    } else {
                        fill_cross_type_cmp(&mut out, validity, op, &col.name)?;
                    }
                }
                other => {
                    return Err(Ldv2Error::UnsupportedFeature(format!(
                        "Rust CRUD comparison unsupported for logical_type_id={other}"
                    )));
                }
            }
        }
        DecodedValues::VarLen {
            is_utf8,
            offsets,
            data,
        } => {
            let rhs_bytes: Option<&[u8]> = match (is_utf8, val) {
                (true, ScalarValue::Utf8(s)) => Some(s.as_bytes()),
                (false, ScalarValue::Binary(b)) => Some(b.as_slice()),
                _ => None,
            };
            if let Some(rhs) = rhs_bytes {
                for i in 0..n {
                    if validity.is_some_and(|v| v[i] == 0) {
                        continue;
                    }
                    let slice = &data[offsets[i] as usize..offsets[i + 1] as usize];
                    out[i] = cmp_ord(slice, rhs, op);
                }
            } else {
                fill_cross_type_cmp(&mut out, validity, op, &col.name)?;
            }
        }
        _ => {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "Rust CRUD comparison unsupported for column '{}' (type {})",
                col.name, col.logical_type_id
            )));
        }
    }
    Ok(out)
}

fn fixed_tensor_rows_eq(elem_dtype_id: u16, a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    match elem_dtype_id {
        TYPE_F16 => a
            .as_chunks::<2>()
            .0
            .iter()
            .zip(b.as_chunks::<2>().0.iter())
            .all(|(x, y)| {
                let fx = f16_to_f32(u16::from_le_bytes(*x));
                let fy = f16_to_f32(u16::from_le_bytes(*y));
                fx == fy
            }),
        TYPE_BF16 => a
            .as_chunks::<2>()
            .0
            .iter()
            .zip(b.as_chunks::<2>().0.iter())
            .all(|(x, y)| {
                let fx = bf16_to_f32(u16::from_le_bytes(*x));
                let fy = bf16_to_f32(u16::from_le_bytes(*y));
                fx == fy
            }),
        TYPE_F32 | TYPE_COMPLEX64 => a
            .as_chunks::<4>()
            .0
            .iter()
            .zip(b.as_chunks::<4>().0.iter())
            .all(|(x, y)| {
                let fx = f32::from_le_bytes(*x);
                let fy = f32::from_le_bytes(*y);
                fx == fy
            }),
        TYPE_F64 | TYPE_COMPLEX128 => a
            .as_chunks::<8>()
            .0
            .iter()
            .zip(b.as_chunks::<8>().0.iter())
            .all(|(x, y)| {
                let fx = f64::from_le_bytes(*x);
                let fy = f64::from_le_bytes(*y);
                fx == fy
            }),
        TYPE_FP8_E4M3FN | TYPE_FP8_E5M2 | TYPE_FP8_E4M3FNUZ | TYPE_FP8_E5M2FNUZ | TYPE_FP8_E8M0 => {
            a.iter().zip(b.iter()).all(|(&x, &y)| {
                let fx = decode_float_to_f64(elem_dtype_id, &[x]);
                let fy = decode_float_to_f64(elem_dtype_id, &[y]);
                fx == fy
            })
        }
        _ => a == b,
    }
}

enum NumCell {
    Int(i128),
    Float(f64),
}

#[inline]
fn read_num_cell(
    logical_type_id: u16,
    data: &[u8],
    row_byte_width: usize,
    row: usize,
) -> Option<NumCell> {
    let b = &data[row * row_byte_width..(row + 1) * row_byte_width];
    match logical_type_id {
        TYPE_BOOL => Some(NumCell::Int(i128::from(b[0] != 0))),
        TYPE_I8 => Some(NumCell::Int(i128::from(b[0] as i8))),
        TYPE_I16 => Some(NumCell::Int(i128::from(i16::from_le_bytes(
            b.try_into().ok()?,
        )))),
        TYPE_I32 => Some(NumCell::Int(i128::from(i32::from_le_bytes(
            b.try_into().ok()?,
        )))),
        TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => Some(NumCell::Int(i128::from(
            i64::from_le_bytes(b.try_into().ok()?),
        ))),
        TYPE_U8 => Some(NumCell::Int(i128::from(b[0]))),
        TYPE_U16 => Some(NumCell::Int(i128::from(u16::from_le_bytes(
            b.try_into().ok()?,
        )))),
        TYPE_U32 => Some(NumCell::Int(i128::from(u32::from_le_bytes(
            b.try_into().ok()?,
        )))),
        TYPE_U64 => Some(NumCell::Int(i128::from(u64::from_le_bytes(
            b.try_into().ok()?,
        )))),
        TYPE_F16 => Some(NumCell::Float(
            f16_to_f32(u16::from_le_bytes(b.try_into().ok()?)) as f64,
        )),
        TYPE_BF16 => Some(NumCell::Float(
            bf16_to_f32(u16::from_le_bytes(b.try_into().ok()?)) as f64,
        )),
        TYPE_F32 => Some(NumCell::Float(f32::from_le_bytes(b.try_into().ok()?) as f64)),
        TYPE_F64 => Some(NumCell::Float(f64::from_le_bytes(b.try_into().ok()?))),
        _ => None,
    }
}

fn eval_cmp_cols(left: &DecodedColumn, op: CmpOp, right: &DecodedColumn) -> Ldv2Result<Vec<bool>> {
    let n = left.num_rows;
    if right.num_rows != n {
        return Err(Ldv2Error::InvalidArgument(
            "column row count mismatch in CmpCols".into(),
        ));
    }
    let mut out = vec![false; n];
    let lv = left.validity.as_deref();
    let rv = right.validity.as_deref();

    match (&left.values, &right.values) {
        // Zero-allocation VarLen vs VarLen comparison
        (
            DecodedValues::VarLen {
                is_utf8: lu,
                offsets: lo,
                data: ld,
            },
            DecodedValues::VarLen {
                is_utf8: ru,
                offsets: ro,
                data: rd,
            },
        ) if lu == ru => {
            for i in 0..n {
                if lv.is_some_and(|v| v[i] == 0) || rv.is_some_and(|v| v[i] == 0) {
                    continue;
                }
                let a = &ld[lo[i] as usize..lo[i + 1] as usize];
                let b = &rd[ro[i] as usize..ro[i + 1] as usize];
                out[i] = cmp_ord(a, b, op);
            }
            return Ok(out);
        }
        // Zero-allocation FIXED_TENSOR vs FIXED_TENSOR / scalar comparison (IEEE-754 aware for float dtypes!)
        (
            DecodedValues::Fixed {
                row_byte_width: lrw,
                shape: lshape,
                data: ld,
            },
            DecodedValues::Fixed {
                row_byte_width: rrw,
                shape: rshape,
                data: rd,
            },
        ) if left.logical_type_id == TYPE_FIXED_TENSOR
            || right.logical_type_id == TYPE_FIXED_TENSOR =>
        {
            if !matches!(op, CmpOp::Eq | CmpOp::Ne) {
                return Err(Ldv2Error::UnsupportedFeature(
                    "ordering CmpCols unsupported for RawFixed/tensor columns".into(),
                ));
            }
            if left.logical_type_id != right.logical_type_id {
                // Tensor vs non-tensor scalar are never equal on non-null rows.
                let res = matches!(op, CmpOp::Ne);
                for i in 0..n {
                    if lv.is_some_and(|v| v[i] == 0) || rv.is_some_and(|v| v[i] == 0) {
                        continue;
                    }
                    out[i] = res;
                }
                return Ok(out);
            }
            let same_shape = lshape == rshape;
            if left.elem_dtype_id == right.elem_dtype_id {
                let same_layout = same_shape && lrw == rrw;
                for i in 0..n {
                    if lv.is_some_and(|v| v[i] == 0) || rv.is_some_and(|v| v[i] == 0) {
                        continue;
                    }
                    let eq = if same_layout {
                        let a = &ld[i * *lrw..(i + 1) * *lrw];
                        let b = &rd[i * *rrw..(i + 1) * *rrw];
                        fixed_tensor_rows_eq(left.elem_dtype_id, a, b)
                    } else {
                        false
                    };
                    out[i] = if matches!(op, CmpOp::Eq) { eq } else { !eq };
                }
                return Ok(out);
            }
            // Cross-dtype FIXED_TENSOR comparison (e.g. f32 tensor vs f64 tensor, i32 vs i64):
            let lew = primitive_byte_width(left.elem_dtype_id);
            let rew = primitive_byte_width(right.elem_dtype_id);
            let num_elems: usize = lshape.iter().map(|&d| d as usize).product();
            for i in 0..n {
                if lv.is_some_and(|v| v[i] == 0) || rv.is_some_and(|v| v[i] == 0) {
                    continue;
                }
                let eq = if same_shape {
                    if let (Some(lw), Some(rw)) = (lew, rew) {
                        let a = &ld[i * *lrw..(i + 1) * *lrw];
                        let b = &rd[i * *rrw..(i + 1) * *rrw];
                        if a.len() == num_elems * lw && b.len() == num_elems * rw {
                            (0..num_elems).all(|e| {
                                match (
                                    read_num_cell(left.elem_dtype_id, a, lw, e),
                                    read_num_cell(right.elem_dtype_id, b, rw, e),
                                ) {
                                    (Some(NumCell::Int(x)), Some(NumCell::Int(y))) => x == y,
                                    (Some(NumCell::Float(x)), Some(NumCell::Float(y))) => x == y,
                                    (Some(NumCell::Int(x)), Some(NumCell::Float(y))) => {
                                        cmp_i128_f64(x, y, CmpOp::Eq)
                                    }
                                    (Some(NumCell::Float(x)), Some(NumCell::Int(y))) => {
                                        cmp_i128_f64(y, x, CmpOp::Eq)
                                    }
                                    _ => false,
                                }
                            })
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                out[i] = if matches!(op, CmpOp::Eq) { eq } else { !eq };
            }
            return Ok(out);
        }
        // Zero-allocation primitive Fixed vs Fixed comparison
        (
            DecodedValues::Fixed {
                row_byte_width: lrw,
                data: ld,
                ..
            },
            DecodedValues::Fixed {
                row_byte_width: rrw,
                data: rd,
                ..
            },
        ) => {
            let rev = invert_cmp_op(op);
            for i in 0..n {
                if lv.is_some_and(|v| v[i] == 0) || rv.is_some_and(|v| v[i] == 0) {
                    continue;
                }
                let Some(ca) = read_num_cell(left.logical_type_id, ld, *lrw, i) else {
                    return Err(Ldv2Error::UnsupportedFeature(format!(
                        "CmpCols unsupported for fixed type {}",
                        left.logical_type_id
                    )));
                };
                let Some(cb) = read_num_cell(right.logical_type_id, rd, *rrw, i) else {
                    return Err(Ldv2Error::UnsupportedFeature(format!(
                        "CmpCols unsupported for fixed type {}",
                        right.logical_type_id
                    )));
                };
                out[i] = match (ca, cb) {
                    (NumCell::Int(ia), NumCell::Int(ib)) => cmp_ord(ia, ib, op),
                    (NumCell::Int(ia), NumCell::Float(fb)) => cmp_i128_f64(ia, fb, op),
                    (NumCell::Float(fa), NumCell::Int(ib)) => cmp_i128_f64(ib, fa, rev),
                    (NumCell::Float(fa), NumCell::Float(fb)) => cmp_ord(fa, fb, op),
                };
            }
            return Ok(out);
        }
        _ => {}
    }

    for i in 0..n {
        if lv.is_some_and(|v| v[i] == 0) || rv.is_some_and(|v| v[i] == 0) {
            continue;
        }
        let a = read_cell_as_scalar(left, i)?;
        let b = read_cell_as_scalar(right, i)?;
        out[i] = match (&a, &b) {
            (ScalarValue::Utf8(sa), ScalarValue::Utf8(sb)) => cmp_ord(sa.as_str(), sb.as_str(), op),
            (ScalarValue::Binary(ba), ScalarValue::Binary(bb)) => {
                cmp_ord(ba.as_slice(), bb.as_slice(), op)
            }
            _ => {
                if let (Some(ia), Some(ib)) = (scalar_as_i128(&a), scalar_as_i128(&b)) {
                    cmp_ord(ia, ib, op)
                } else if let (Some(ia), Some(fb)) = (scalar_as_i128(&a), scalar_as_f64(&b)) {
                    cmp_i128_f64(ia, fb, op)
                } else if let (Some(fa), Some(ib)) = (scalar_as_f64(&a), scalar_as_i128(&b)) {
                    cmp_i128_f64(ib, fa, invert_cmp_op(op))
                } else if let (Some(fa), Some(fb)) = (scalar_as_f64(&a), scalar_as_f64(&b)) {
                    cmp_ord(fa, fb, op)
                } else {
                    match op {
                        CmpOp::Eq => false,
                        CmpOp::Ne => true,
                        _ => {
                            return Err(Ldv2Error::UnsupportedFeature(format!(
                                "cannot order-compare columns '{}' and '{}' with incompatible types",
                                left.name, right.name
                            )));
                        }
                    }
                }
            }
        };
    }
    Ok(out)
}

fn eval_isin(col: &DecodedColumn, vals: &[ScalarValue]) -> Ldv2Result<Vec<bool>> {
    let n = col.num_rows;
    let mut out = vec![false; n];
    if n == 0 || vals.is_empty() {
        return Ok(out);
    }
    let validity = col.validity.as_deref();

    match &col.values {
        DecodedValues::Fixed { data, .. } => {
            macro_rules! isin_int_loop {
                ($ty:ty, $width:expr) => {{
                    let mut int_set: HashSet<i128> = HashSet::with_capacity(vals.len());
                    for v in vals {
                        if let Some(iv) = scalar_as_i128(v) {
                            int_set.insert(iv);
                        } else if let Some(fv) = scalar_as_f64(v) {
                            if fv.is_finite()
                                && fv.fract() == 0.0
                                && fv >= (i128::MIN as f64)
                                && fv < 170_141_183_460_469_231_731_687_303_715_884_105_728.0
                            {
                                int_set.insert(fv as i128);
                            }
                        }
                    }
                    for i in 0..n {
                        if validity.is_some_and(|v| v[i] == 0) {
                            continue;
                        }
                        let x = <$ty>::from_le_bytes(
                            data[i * $width..(i + 1) * $width].try_into().unwrap(),
                        ) as i128;
                        out[i] = int_set.contains(&x);
                    }
                }};
            }

            match col.logical_type_id {
                TYPE_BOOL => {
                    let mut want_false = false;
                    let mut want_true = false;
                    for v in vals {
                        if let Some(iv) = scalar_as_i128(v) {
                            if iv == 0 {
                                want_false = true;
                            } else if iv == 1 {
                                want_true = true;
                            }
                        } else if let Some(fv) = scalar_as_f64(v) {
                            if fv == 0.0 {
                                want_false = true;
                            } else if fv == 1.0 {
                                want_true = true;
                            }
                        }
                    }
                    for i in 0..n {
                        if validity.is_some_and(|v| v[i] == 0) {
                            continue;
                        }
                        out[i] = if data[i] != 0 { want_true } else { want_false };
                    }
                }
                TYPE_I8 => isin_int_loop!(i8, 1),
                TYPE_I16 => isin_int_loop!(i16, 2),
                TYPE_I32 => isin_int_loop!(i32, 4),
                TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => isin_int_loop!(i64, 8),
                TYPE_U8 => isin_int_loop!(u8, 1),
                TYPE_U16 => isin_int_loop!(u16, 2),
                TYPE_U32 => isin_int_loop!(u32, 4),
                TYPE_U64 => isin_int_loop!(u64, 8),
                TYPE_F16 => {
                    let set: HashSet<u32> = vals
                        .iter()
                        .filter_map(|v| {
                            if let Some(iv) = scalar_as_i128(v) {
                                if iv.unsigned_abs() > 65504 {
                                    return None;
                                }
                                let f = iv as f64;
                                let qbits = f64_to_f16_rne(f);
                                if (qbits & 0x7FFF) >= 0x7C00 {
                                    return None;
                                }
                                let q = f16_to_f32(qbits);
                                if cmp_i128_f64(iv, q as f64, CmpOp::Eq) {
                                    return Some(if q == 0.0 {
                                        0.0f32.to_bits()
                                    } else {
                                        q.to_bits()
                                    });
                                }
                                return None;
                            }
                            scalar_as_f64(v).and_then(|f| {
                                if f.is_nan() {
                                    return None;
                                }
                                let qbits = f64_to_f16_rne(f);
                                if f.is_finite() && (qbits & 0x7FFF) >= 0x7C00 {
                                    None // Finite f64 overflowing f16 must NOT alias to ±Inf!
                                } else {
                                    let q = f16_to_f32(qbits);
                                    Some(if q == 0.0 {
                                        0.0f32.to_bits()
                                    } else {
                                        q.to_bits()
                                    })
                                }
                            })
                        })
                        .collect();
                    for i in 0..n {
                        if validity.is_some_and(|v| v[i] == 0) {
                            continue;
                        }
                        let x = f16_to_f32(u16::from_le_bytes(
                            data[i * 2..i * 2 + 2].try_into().unwrap(),
                        ));
                        if !x.is_nan() {
                            let bits = if x == 0.0 {
                                0.0f32.to_bits()
                            } else {
                                x.to_bits()
                            };
                            out[i] = set.contains(&bits);
                        }
                    }
                }
                TYPE_BF16 => {
                    let set: HashSet<u32> = vals
                        .iter()
                        .filter_map(|v| {
                            if let Some(iv) = scalar_as_i128(v) {
                                let f = iv as f64;
                                let qbits = f64_to_bf16_rne(f);
                                if (qbits & 0x7FFF) >= 0x7F80 {
                                    return None;
                                }
                                let q = bf16_to_f32(qbits);
                                if cmp_i128_f64(iv, q as f64, CmpOp::Eq) {
                                    return Some(if q == 0.0 {
                                        0.0f32.to_bits()
                                    } else {
                                        q.to_bits()
                                    });
                                }
                                return None;
                            }
                            scalar_as_f64(v).and_then(|f| {
                                if f.is_nan() {
                                    return None;
                                }
                                let qbits = f64_to_bf16_rne(f);
                                if f.is_finite() && (qbits & 0x7FFF) >= 0x7F80 {
                                    None // Finite f64 overflowing bf16 must NOT alias to ±Inf!
                                } else {
                                    let q = bf16_to_f32(qbits);
                                    Some(if q == 0.0 {
                                        0.0f32.to_bits()
                                    } else {
                                        q.to_bits()
                                    })
                                }
                            })
                        })
                        .collect();
                    for i in 0..n {
                        if validity.is_some_and(|v| v[i] == 0) {
                            continue;
                        }
                        let x = bf16_to_f32(u16::from_le_bytes(
                            data[i * 2..i * 2 + 2].try_into().unwrap(),
                        ));
                        if !x.is_nan() {
                            let bits = if x == 0.0 {
                                0.0f32.to_bits()
                            } else {
                                x.to_bits()
                            };
                            out[i] = set.contains(&bits);
                        }
                    }
                }
                TYPE_F32 => {
                    let set: HashSet<u32> = vals
                        .iter()
                        .filter_map(|v| {
                            if let Some(iv) = scalar_as_i128(v) {
                                let f32v = (iv as f64) as f32;
                                if f32v.is_finite() && cmp_i128_f64(iv, f32v as f64, CmpOp::Eq) {
                                    return Some(if f32v == 0.0 {
                                        0.0f32.to_bits()
                                    } else {
                                        f32v.to_bits()
                                    });
                                }
                                return None;
                            }
                            scalar_as_f64(v).and_then(|f| {
                                if f.is_nan() {
                                    return None;
                                }
                                let f32v = f as f32;
                                if f.is_finite() && !f32v.is_finite() {
                                    None // Finite f64 > f32::MAX must NOT alias to +Inf/-Inf!
                                } else {
                                    Some(if f32v == 0.0 {
                                        0.0f32.to_bits()
                                    } else {
                                        f32v.to_bits()
                                    })
                                }
                            })
                        })
                        .collect();
                    for i in 0..n {
                        if validity.is_some_and(|v| v[i] == 0) {
                            continue;
                        }
                        let x = f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
                        if !x.is_nan() {
                            let bits = if x == 0.0 {
                                0.0f32.to_bits()
                            } else {
                                x.to_bits()
                            };
                            out[i] = set.contains(&bits);
                        }
                    }
                }
                TYPE_F64 => {
                    let set: HashSet<u64> = vals
                        .iter()
                        .filter_map(|v| {
                            if let Some(iv) = scalar_as_i128(v) {
                                let fv = iv as f64;
                                // Exact membership: an integer > 2^53 that is not exactly representable
                                // as f64 can never equal any f64 column value.
                                if cmp_i128_f64(iv, fv, CmpOp::Eq) {
                                    Some(if fv == 0.0 {
                                        0.0f64.to_bits()
                                    } else {
                                        fv.to_bits()
                                    })
                                } else {
                                    None
                                }
                            } else {
                                scalar_as_f64(v).and_then(|f| {
                                    if f.is_nan() {
                                        None
                                    } else {
                                        Some(if f == 0.0 {
                                            0.0f64.to_bits()
                                        } else {
                                            f.to_bits()
                                        })
                                    }
                                })
                            }
                        })
                        .collect();
                    for i in 0..n {
                        if validity.is_some_and(|v| v[i] == 0) {
                            continue;
                        }
                        let x = f64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap());
                        if !x.is_nan() {
                            let bits = if x == 0.0 {
                                0.0f64.to_bits()
                            } else {
                                x.to_bits()
                            };
                            out[i] = set.contains(&bits);
                        }
                    }
                }
                other => {
                    return Err(Ldv2Error::UnsupportedFeature(format!(
                        "Rust CRUD isin unsupported for logical_type_id={other}"
                    )));
                }
            }
        }
        DecodedValues::VarLen {
            is_utf8,
            offsets,
            data,
        } => {
            let set: HashSet<&[u8]> = vals
                .iter()
                .filter_map(|v| match (is_utf8, v) {
                    (true, ScalarValue::Utf8(s)) => Some(s.as_bytes()),
                    (false, ScalarValue::Binary(b)) => Some(b.as_slice()),
                    _ => None,
                })
                .collect();
            for i in 0..n {
                if validity.is_some_and(|v| v[i] == 0) {
                    continue;
                }
                let slice = &data[offsets[i] as usize..offsets[i + 1] as usize];
                out[i] = set.contains(slice);
            }
        }
        _ => {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "Rust CRUD isin unsupported for column '{}'",
                col.name
            )));
        }
    }
    Ok(out)
}

/// Evaluates a full `CrudPred` tree against decoded columns.
pub fn evaluate_pred(
    pred: &CrudPred,
    cols: &HashMap<String, DecodedColumn>,
    num_rows: usize,
) -> Ldv2Result<Vec<bool>> {
    match pred {
        CrudPred::AlwaysTrue => Ok(vec![true; num_rows]),
        CrudPred::AlwaysFalse => Ok(vec![false; num_rows]),
        CrudPred::And { left, right } => {
            let mut a = evaluate_pred(left, cols, num_rows)?;
            let b = evaluate_pred(right, cols, num_rows)?;
            for (x, y) in a.iter_mut().zip(b.iter()) {
                *x = *x && *y;
            }
            Ok(a)
        }
        CrudPred::Or { left, right } => {
            let mut a = evaluate_pred(left, cols, num_rows)?;
            let b = evaluate_pred(right, cols, num_rows)?;
            for (x, y) in a.iter_mut().zip(b.iter()) {
                *x = *x || *y;
            }
            Ok(a)
        }
        CrudPred::Not { inner } => {
            let mut a = evaluate_pred(inner, cols, num_rows)?;
            for x in &mut a {
                *x = !*x;
            }
            Ok(a)
        }
        CrudPred::Cmp { col, cmp, val } => {
            let c = cols
                .get(col)
                .ok_or_else(|| Ldv2Error::InvalidArgument(format!("missing pred col '{col}'")))?;
            eval_cmp_scalar(c, *cmp, val)
        }
        CrudPred::CmpCols { left, cmp, right } => {
            let lc = cols
                .get(left)
                .ok_or_else(|| Ldv2Error::InvalidArgument(format!("missing pred col '{left}'")))?;
            let rc = cols
                .get(right)
                .ok_or_else(|| Ldv2Error::InvalidArgument(format!("missing pred col '{right}'")))?;
            eval_cmp_cols(lc, *cmp, rc)
        }
        CrudPred::IsIn { col, vals } => {
            let c = cols
                .get(col)
                .ok_or_else(|| Ldv2Error::InvalidArgument(format!("missing pred col '{col}'")))?;
            eval_isin(c, vals)
        }
        CrudPred::IsNull { col } => {
            let c = cols
                .get(col)
                .ok_or_else(|| Ldv2Error::InvalidArgument(format!("missing pred col '{col}'")))?;
            Ok(match &c.validity {
                Some(v) => v.iter().map(|&b| b == 0).collect(),
                None => vec![false; num_rows],
            })
        }
        CrudPred::IsNotNull { col } => {
            let c = cols
                .get(col)
                .ok_or_else(|| Ldv2Error::InvalidArgument(format!("missing pred col '{col}'")))?;
            Ok(match &c.validity {
                Some(v) => v.iter().map(|&b| b != 0).collect(),
                None => vec![true; num_rows],
            })
        }
    }
}

/// Reads a single cell of a `DecodedColumn` as a `ScalarValue` (used for key hashing & col-vs-col cmp).
pub fn read_cell_as_scalar(col: &DecodedColumn, row: usize) -> Ldv2Result<ScalarValue> {
    if col.validity.as_deref().is_some_and(|v| v[row] == 0) {
        return Ok(ScalarValue::Null);
    }
    match &col.values {
        DecodedValues::Fixed {
            row_byte_width,
            data,
            ..
        } => {
            let s = row * row_byte_width;
            let bytes = &data[s..s + row_byte_width];
            Ok(match col.logical_type_id {
                TYPE_BOOL => ScalarValue::Bool(bytes[0] != 0),
                TYPE_I8 => ScalarValue::I64(bytes[0] as i8 as i64),
                TYPE_I16 => ScalarValue::I64(i16::from_le_bytes(bytes.try_into().unwrap()) as i64),
                TYPE_I32 => ScalarValue::I64(i32::from_le_bytes(bytes.try_into().unwrap()) as i64),
                TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
                    ScalarValue::I64(i64::from_le_bytes(bytes.try_into().unwrap()))
                }
                TYPE_U8 => ScalarValue::U64(bytes[0] as u64),
                TYPE_U16 => ScalarValue::U64(u16::from_le_bytes(bytes.try_into().unwrap()) as u64),
                TYPE_U32 => ScalarValue::U64(u32::from_le_bytes(bytes.try_into().unwrap()) as u64),
                TYPE_U64 => ScalarValue::U64(u64::from_le_bytes(bytes.try_into().unwrap())),
                TYPE_F16 => ScalarValue::F64(f16_to_f32(u16::from_le_bytes(
                    bytes.try_into().unwrap(),
                )) as f64),
                TYPE_BF16 => ScalarValue::F64(bf16_to_f32(u16::from_le_bytes(
                    bytes.try_into().unwrap(),
                )) as f64),
                TYPE_F32 => ScalarValue::F64(f32::from_le_bytes(bytes.try_into().unwrap()) as f64),
                TYPE_F64 => ScalarValue::F64(f64::from_le_bytes(bytes.try_into().unwrap())),
                _ => ScalarValue::RawFixed(bytes.to_vec()),
            })
        }
        DecodedValues::VarLen {
            is_utf8,
            offsets,
            data,
        } => {
            let slice = &data[offsets[row] as usize..offsets[row + 1] as usize];
            if *is_utf8 {
                let s = std::str::from_utf8(slice)
                    .map_err(|e| Ldv2Error::InvalidFormat(format!("invalid UTF-8: {e}")))?;
                Ok(ScalarValue::Utf8(s.to_string()))
            } else {
                Ok(ScalarValue::Binary(slice.to_vec()))
            }
        }
        _ => Err(Ldv2Error::UnsupportedFeature(format!(
            "cell read unsupported for column '{}' (type {})",
            col.name, col.logical_type_id
        ))),
    }
}

/// Zero-allocation encoding of a non-null `ScalarValue` directly into `dst` (len == `row_byte_width`).
pub fn encode_fixed_scalar_into(
    logical_type_id: u16,
    val: &ScalarValue,
    dst: &mut [u8],
) -> Ldv2Result<()> {
    let row_byte_width = dst.len();
    if let ScalarValue::RawFixed(b) = val {
        if b.len() != row_byte_width {
            return Err(Ldv2Error::InvalidArgument(format!(
                "RawFixed len {} != row_byte_width {row_byte_width}",
                b.len()
            )));
        }
        dst.copy_from_slice(b);
        return Ok(());
    }
    macro_rules! encode_int {
        ($ty:ty) => {{
            let iv = scalar_as_i128(val).ok_or_else(|| {
                Ldv2Error::InvalidArgument(format!(
                    "cannot encode {val:?} into integer type {logical_type_id}"
                ))
            })?;
            let narrowed = <$ty>::try_from(iv).map_err(|_| {
                Ldv2Error::InvalidArgument(format!(
                    "value {iv} out of range for logical_type_id={logical_type_id}"
                ))
            })?;
            dst.copy_from_slice(&narrowed.to_le_bytes());
            Ok(())
        }};
    }
    match logical_type_id {
        TYPE_BOOL => {
            let b = match val {
                ScalarValue::Bool(x) => *x,
                ScalarValue::I64(x) => *x != 0,
                ScalarValue::U64(x) => *x != 0,
                _ => {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "cannot encode {val:?} as BOOL"
                    )))
                }
            };
            dst[0] = u8::from(b);
            Ok(())
        }
        TYPE_I8 => encode_int!(i8),
        TYPE_I16 => encode_int!(i16),
        TYPE_I32 => encode_int!(i32),
        TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => encode_int!(i64),
        TYPE_U8 => encode_int!(u8),
        TYPE_U16 => encode_int!(u16),
        TYPE_U32 => encode_int!(u32),
        TYPE_U64 => encode_int!(u64),
        TYPE_F16 => {
            let f = scalar_as_f64(val).ok_or_else(|| {
                Ldv2Error::InvalidArgument(format!("cannot encode {val:?} as F16"))
            })?;
            dst.copy_from_slice(&f64_to_f16_rne(f).to_le_bytes());
            Ok(())
        }
        TYPE_BF16 => {
            let f = scalar_as_f64(val).ok_or_else(|| {
                Ldv2Error::InvalidArgument(format!("cannot encode {val:?} as BF16"))
            })?;
            dst.copy_from_slice(&f64_to_bf16_rne(f).to_le_bytes());
            Ok(())
        }
        TYPE_F32 => {
            let f = scalar_as_f64(val).ok_or_else(|| {
                Ldv2Error::InvalidArgument(format!("cannot encode {val:?} as F32"))
            })?;
            dst.copy_from_slice(&(f as f32).to_le_bytes());
            Ok(())
        }
        TYPE_F64 => {
            let f = scalar_as_f64(val).ok_or_else(|| {
                Ldv2Error::InvalidArgument(format!("cannot encode {val:?} as F64"))
            })?;
            dst.copy_from_slice(&f.to_le_bytes());
            Ok(())
        }
        other => Err(Ldv2Error::InvalidArgument(format!(
            "cannot encode scalar {val:?} into fixed type {other}"
        ))),
    }
}

/// Encodes a non-null `ScalarValue` into exact fixed-width little-endian bytes for `logical_type_id`.
pub fn encode_fixed_scalar(
    logical_type_id: u16,
    row_byte_width: usize,
    val: &ScalarValue,
) -> Ldv2Result<Vec<u8>> {
    let mut buf = vec![0u8; row_byte_width];
    encode_fixed_scalar_into(logical_type_id, val, &mut buf)?;
    Ok(buf)
}

fn encode_varlen_scalar(is_utf8: bool, val: &ScalarValue) -> Ldv2Result<&[u8]> {
    match (is_utf8, val) {
        (true, ScalarValue::Utf8(s)) => Ok(s.as_bytes()),
        (false, ScalarValue::Binary(b)) => Ok(b.as_slice()),
        _ => Err(Ldv2Error::InvalidArgument(format!(
            "type mismatch patching varlen (is_utf8={is_utf8}) with {val:?}"
        ))),
    }
}

/// Builds a `DecodedColumn` containing ONLY `rows.len()` values for a sparse `.col.ld2` patch
/// (zero base-column I/O required!).
pub fn build_sparse_patch_column(
    spec: &ColSchemaSpec,
    vals: &[ScalarValue],
) -> Ldv2Result<DecodedColumn> {
    let n = vals.len();
    let has_null = vals.iter().any(|v| matches!(v, ScalarValue::Null));
    let mut validity = if spec.nullable || has_null {
        Some(vec![1u8; n])
    } else {
        None
    };

    let values = match spec.logical_type_id {
        TYPE_UTF8 | TYPE_BINARY => {
            let is_utf8 = spec.logical_type_id == TYPE_UTF8;
            let mut total_bytes = 0usize;
            for v in vals {
                if !matches!(v, ScalarValue::Null) {
                    total_bytes += encode_varlen_scalar(is_utf8, v)?.len();
                }
            }
            let mut offsets = Vec::with_capacity(n + 1);
            offsets.push(0u64);
            let mut data = Vec::with_capacity(total_bytes);
            for (i, v) in vals.iter().enumerate() {
                if matches!(v, ScalarValue::Null) {
                    if let Some(ref mut vm) = validity {
                        vm[i] = 0;
                    }
                } else {
                    data.extend_from_slice(encode_varlen_scalar(is_utf8, v)?);
                }
                offsets.push(data.len() as u64);
            }
            DecodedValues::VarLen {
                is_utf8,
                offsets,
                data,
            }
        }
        TYPE_FIXED_TENSOR => {
            let mut num_elems = 1usize;
            for &d in &spec.shape {
                num_elems = num_elems.checked_mul(d as usize).ok_or_else(|| {
                    Ldv2Error::InvalidArgument("FIXED_TENSOR shape product overflow".into())
                })?;
            }
            let row_w = tensor_row_byte_width(spec.elem_dtype_id, num_elems).ok_or_else(|| {
                Ldv2Error::InvalidArgument(format!(
                    "invalid FIXED_TENSOR spec elem_dtype={} shape={:?}",
                    spec.elem_dtype_id, spec.shape
                ))
            })?;
            let mut data = vec![0u8; n * row_w];
            for (i, v) in vals.iter().enumerate() {
                if matches!(v, ScalarValue::Null) {
                    if let Some(ref mut vm) = validity {
                        vm[i] = 0;
                    }
                } else {
                    encode_fixed_scalar_into(
                        TYPE_FIXED_TENSOR,
                        v,
                        &mut data[i * row_w..(i + 1) * row_w],
                    )?;
                }
            }
            DecodedValues::Fixed {
                row_byte_width: row_w,
                shape: spec.shape.clone(),
                data,
            }
        }
        tid => {
            let row_w = primitive_byte_width(tid).ok_or_else(|| {
                Ldv2Error::UnsupportedFeature(format!(
                    "sparse patch column unsupported for logical_type_id={tid}"
                ))
            })?;
            let mut data = vec![0u8; n * row_w];
            for (i, v) in vals.iter().enumerate() {
                if matches!(v, ScalarValue::Null) {
                    if let Some(ref mut vm) = validity {
                        vm[i] = 0;
                    }
                } else {
                    encode_fixed_scalar_into(tid, v, &mut data[i * row_w..(i + 1) * row_w])?;
                }
            }
            DecodedValues::Fixed {
                row_byte_width: row_w,
                shape: Vec::new(),
                data,
            }
        }
    };

    Ok(DecodedColumn {
        column_id: spec.file_local_column_id,
        name: spec.name.clone(),
        logical_type_id: spec.logical_type_id,
        elem_dtype_id: spec.elem_dtype_id,
        num_rows: n,
        validity,
        values,
    })
}

/// Patches all rows where `mask[i] == true` in `col` with `val` in-place.
pub fn patch_decoded_column_broadcast(
    col: &mut DecodedColumn,
    mask: &[bool],
    val: &ScalarValue,
) -> Ldv2Result<usize> {
    let n = col.num_rows;
    if mask.len() != n {
        return Err(Ldv2Error::InvalidArgument(
            "patch mask length mismatch".into(),
        ));
    }
    let count = mask.iter().filter(|&&b| b).count();
    if count == 0 {
        return Ok(0);
    }

    if matches!(val, ScalarValue::Null) {
        let vm = col.validity.get_or_insert_with(|| vec![1u8; n]);
        for (i, &m) in mask.iter().enumerate() {
            if m {
                vm[i] = 0;
            }
        }
        return Ok(count);
    }

    if let Some(ref mut vm) = col.validity {
        for (i, &m) in mask.iter().enumerate() {
            if m {
                vm[i] = 1;
            }
        }
    }

    match &mut col.values {
        DecodedValues::Fixed {
            row_byte_width,
            data,
            ..
        } => {
            let enc = encode_fixed_scalar(col.logical_type_id, *row_byte_width, val)?;
            let w = *row_byte_width;
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    data[i * w..(i + 1) * w].copy_from_slice(&enc);
                }
            }
            Ok(count)
        }
        DecodedValues::VarLen {
            is_utf8,
            offsets,
            data,
        } => {
            let repl = encode_varlen_scalar(*is_utf8, val)?;
            let mut total = 0usize;
            for i in 0..n {
                total += if mask[i] {
                    repl.len()
                } else {
                    (offsets[i + 1] - offsets[i]) as usize
                };
            }
            let mut new_offs = Vec::with_capacity(n + 1);
            new_offs.push(0u64);
            let mut new_data = Vec::with_capacity(total);
            for i in 0..n {
                if mask[i] {
                    new_data.extend_from_slice(repl);
                } else {
                    new_data.extend_from_slice(&data[offsets[i] as usize..offsets[i + 1] as usize]);
                }
                new_offs.push(new_data.len() as u64);
            }
            *offsets = new_offs;
            *data = new_data;
            Ok(count)
        }
        _ => Err(Ldv2Error::UnsupportedFeature(format!(
            "Rust CRUD broadcast patch unsupported for column '{}' (type {})",
            col.name, col.logical_type_id
        ))),
    }
}

/// Patches specific `(local_row, val)` pairs in `col`.
pub fn patch_decoded_column_sparse(
    col: &mut DecodedColumn,
    patches: &[(u32, ScalarValue)],
) -> Ldv2Result<usize> {
    if patches.is_empty() {
        return Ok(0);
    }
    let n = col.num_rows;
    let any_null = patches.iter().any(|(_, v)| matches!(v, ScalarValue::Null));
    if any_null && col.validity.is_none() {
        col.validity = Some(vec![1u8; n]);
    }

    match &mut col.values {
        DecodedValues::Fixed {
            row_byte_width,
            data,
            ..
        } => {
            let w = *row_byte_width;
            for (r, v) in patches {
                let ri = *r as usize;
                if ri >= n {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "patch row {ri} >= num_rows {n}"
                    )));
                }
                if matches!(v, ScalarValue::Null) {
                    if let Some(ref mut vm) = col.validity {
                        vm[ri] = 0;
                    }
                } else {
                    encode_fixed_scalar_into(
                        col.logical_type_id,
                        v,
                        &mut data[ri * w..(ri + 1) * w],
                    )?;
                    if let Some(ref mut vm) = col.validity {
                        vm[ri] = 1;
                    }
                }
            }
            Ok(patches.len())
        }
        DecodedValues::VarLen {
            is_utf8,
            offsets,
            data,
        } => {
            let mut map: HashMap<usize, &ScalarValue> = HashMap::with_capacity(patches.len());
            for (r, v) in patches {
                let ri = *r as usize;
                if ri >= n {
                    return Err(Ldv2Error::InvalidArgument(format!(
                        "patch row {ri} >= num_rows {n}"
                    )));
                }
                map.insert(ri, v);
            }
            let mut total = 0usize;
            for i in 0..n {
                if let Some(v) = map.get(&i) {
                    if !matches!(v, ScalarValue::Null) {
                        total += encode_varlen_scalar(*is_utf8, v)?.len();
                    }
                } else {
                    total += (offsets[i + 1] - offsets[i]) as usize;
                }
            }
            let mut new_offs = Vec::with_capacity(n + 1);
            new_offs.push(0u64);
            let mut new_data = Vec::with_capacity(total);
            for i in 0..n {
                if let Some(v) = map.get(&i) {
                    if matches!(v, ScalarValue::Null) {
                        if let Some(ref mut vm) = col.validity {
                            vm[i] = 0;
                        }
                    } else {
                        new_data.extend_from_slice(encode_varlen_scalar(*is_utf8, v)?);
                        if let Some(ref mut vm) = col.validity {
                            vm[i] = 1;
                        }
                    }
                } else {
                    new_data.extend_from_slice(&data[offsets[i] as usize..offsets[i + 1] as usize]);
                }
                new_offs.push(new_data.len() as u64);
            }
            *offsets = new_offs;
            *data = new_data;
            Ok(map.len())
        }
        _ => Err(Ldv2Error::UnsupportedFeature(format!(
            "Rust CRUD sparse patch unsupported for column '{}' (type {})",
            col.name, col.logical_type_id
        ))),
    }
}

/// Widens a single primitive scalar value from `src_tid` bytes to `dst_tid` bytes (lossless `SAFE_WIDENINGS`).
fn is_safe_primitive_widening(src_tid: u16, dst_tid: u16) -> bool {
    matches!(
        (src_tid, dst_tid),
        (
            TYPE_BOOL,
            TYPE_I8
                | TYPE_I16
                | TYPE_I32
                | TYPE_I64
                | TYPE_U8
                | TYPE_U16
                | TYPE_U32
                | TYPE_U64
                | TYPE_F32
                | TYPE_F64
        ) | (
            TYPE_I8,
            TYPE_I16 | TYPE_I32 | TYPE_I64 | TYPE_F32 | TYPE_F64
        ) | (TYPE_I16, TYPE_I32 | TYPE_I64 | TYPE_F32 | TYPE_F64)
            | (TYPE_I32, TYPE_I64 | TYPE_F64)
            | (
                TYPE_U8,
                TYPE_U16
                    | TYPE_U32
                    | TYPE_U64
                    | TYPE_I16
                    | TYPE_I32
                    | TYPE_I64
                    | TYPE_F32
                    | TYPE_F64
            )
            | (
                TYPE_U16,
                TYPE_U32 | TYPE_U64 | TYPE_I32 | TYPE_I64 | TYPE_F32 | TYPE_F64
            )
            | (TYPE_U32, TYPE_U64 | TYPE_I64 | TYPE_F64)
            | (TYPE_F16 | TYPE_BF16, TYPE_F32 | TYPE_F64)
            | (TYPE_F32, TYPE_F64)
    )
}

fn widen_primitive_slice(
    src_tid: u16,
    dst_tid: u16,
    src_data: &[u8],
    num_elems: usize,
) -> Ldv2Result<Vec<u8>> {
    if src_tid == dst_tid {
        return Ok(src_data.to_vec());
    }
    if !is_safe_primitive_widening(src_tid, dst_tid) {
        return Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported widening {src_tid} -> {dst_tid}"
        )));
    }
    let sw = primitive_byte_width(src_tid).ok_or_else(|| {
        Ldv2Error::UnsupportedFeature(format!("cannot widen source type {src_tid}"))
    })?;
    let dw = primitive_byte_width(dst_tid).ok_or_else(|| {
        Ldv2Error::UnsupportedFeature(format!("cannot widen target type {dst_tid}"))
    })?;
    if src_data.len() != num_elems * sw {
        return Err(Ldv2Error::InvalidFormat(format!(
            "widen_primitive_slice byte len {} != {num_elems} * {sw}",
            src_data.len()
        )));
    }
    let mut dst = vec![0u8; num_elems * dw];
    let write_i64 = |dst: &mut [u8], idx: usize, v: i64| -> Ldv2Result<()> {
        let s = idx * dw;
        match dst_tid {
            TYPE_I16 => dst[s..s + 2].copy_from_slice(&(v as i16).to_le_bytes()),
            TYPE_I32 => dst[s..s + 4].copy_from_slice(&(v as i32).to_le_bytes()),
            TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
                dst[s..s + 8].copy_from_slice(&v.to_le_bytes())
            }
            TYPE_F32 => dst[s..s + 4].copy_from_slice(&(v as f32).to_le_bytes()),
            TYPE_F64 => dst[s..s + 8].copy_from_slice(&(v as f64).to_le_bytes()),
            _ => {
                return Err(Ldv2Error::UnsupportedFeature(format!(
                    "unsupported widening {src_tid} -> {dst_tid}"
                )))
            }
        }
        Ok(())
    };
    let write_u64 = |dst: &mut [u8], idx: usize, v: u64| -> Ldv2Result<()> {
        let s = idx * dw;
        match dst_tid {
            TYPE_U16 => dst[s..s + 2].copy_from_slice(&(v as u16).to_le_bytes()),
            TYPE_U32 => dst[s..s + 4].copy_from_slice(&(v as u32).to_le_bytes()),
            TYPE_U64 => dst[s..s + 8].copy_from_slice(&v.to_le_bytes()),
            TYPE_I16 => dst[s..s + 2].copy_from_slice(&(v as i16).to_le_bytes()),
            TYPE_I32 => dst[s..s + 4].copy_from_slice(&(v as i32).to_le_bytes()),
            TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
                dst[s..s + 8].copy_from_slice(&(v as i64).to_le_bytes())
            }
            TYPE_F32 => dst[s..s + 4].copy_from_slice(&(v as f32).to_le_bytes()),
            TYPE_F64 => dst[s..s + 8].copy_from_slice(&(v as f64).to_le_bytes()),
            _ => {
                return Err(Ldv2Error::UnsupportedFeature(format!(
                    "unsupported widening {src_tid} -> {dst_tid}"
                )))
            }
        }
        Ok(())
    };
    let write_f64 = |dst: &mut [u8], idx: usize, v: f64| -> Ldv2Result<()> {
        let s = idx * dw;
        match dst_tid {
            TYPE_F32 => dst[s..s + 4].copy_from_slice(&(v as f32).to_le_bytes()),
            TYPE_F64 => dst[s..s + 8].copy_from_slice(&v.to_le_bytes()),
            _ => {
                return Err(Ldv2Error::UnsupportedFeature(format!(
                    "unsupported float widening {src_tid} -> {dst_tid}"
                )))
            }
        }
        Ok(())
    };

    for i in 0..num_elems {
        let b = &src_data[i * sw..(i + 1) * sw];
        match src_tid {
            TYPE_BOOL => {
                let u = u64::from(b[0] != 0);
                if dst_tid == TYPE_I8 || dst_tid == TYPE_U8 {
                    dst[i] = u as u8;
                } else {
                    write_u64(&mut dst, i, u)?;
                }
            }
            TYPE_I8 => write_i64(&mut dst, i, (b[0] as i8) as i64)?,
            TYPE_I16 => write_i64(
                &mut dst,
                i,
                i16::from_le_bytes(b.try_into().unwrap()) as i64,
            )?,
            TYPE_I32 => write_i64(
                &mut dst,
                i,
                i32::from_le_bytes(b.try_into().unwrap()) as i64,
            )?,
            TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => {
                write_i64(&mut dst, i, i64::from_le_bytes(b.try_into().unwrap()))?
            }
            TYPE_U8 => write_u64(&mut dst, i, b[0] as u64)?,
            TYPE_U16 => write_u64(
                &mut dst,
                i,
                u16::from_le_bytes(b.try_into().unwrap()) as u64,
            )?,
            TYPE_U32 => write_u64(
                &mut dst,
                i,
                u32::from_le_bytes(b.try_into().unwrap()) as u64,
            )?,
            TYPE_U64 => write_u64(&mut dst, i, u64::from_le_bytes(b.try_into().unwrap()))?,
            TYPE_F16 => {
                let f = f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())) as f64;
                write_f64(&mut dst, i, f)?;
            }
            TYPE_BF16 => {
                let f = bf16_to_f32(u16::from_le_bytes(b.try_into().unwrap())) as f64;
                write_f64(&mut dst, i, f)?;
            }
            TYPE_F32 => {
                let f = f32::from_le_bytes(b.try_into().unwrap()) as f64;
                write_f64(&mut dst, i, f)?;
            }
            _ => {
                return Err(Ldv2Error::UnsupportedFeature(format!(
                    "unsupported widening {src_tid} -> {dst_tid}"
                )));
            }
        }
    }
    Ok(dst)
}

/// Returns `true` if every row in `col` is NULL (e.g., all-null placeholder chunk written as empty UTF8).
fn is_all_null_column(col: &DecodedColumn) -> bool {
    col.num_rows > 0
        && col
            .validity
            .as_deref()
            .is_some_and(|v| v.iter().all(|&b| b == 0))
}

/// Synthesizes an all-null `DecodedColumn` for any LDV2 logical type (including complex/nested types).
pub fn synthesize_all_null_column(
    spec: &ColSchemaSpec,
    num_rows: usize,
) -> Ldv2Result<DecodedColumn> {
    let validity = Some(vec![0u8; num_rows]);
    let values = match spec.logical_type_id {
        TYPE_UTF8 | TYPE_BINARY => DecodedValues::VarLen {
            is_utf8: spec.logical_type_id == TYPE_UTF8,
            offsets: vec![0u64; num_rows + 1],
            data: Vec::new(),
        },
        TYPE_FIXED_TENSOR => {
            let mut num_elems = 1usize;
            for &d in &spec.shape {
                num_elems = num_elems.checked_mul(d as usize).ok_or_else(|| {
                    Ldv2Error::InvalidArgument("FIXED_TENSOR shape product overflow".into())
                })?;
            }
            let row_w = tensor_row_byte_width(spec.elem_dtype_id, num_elems).ok_or_else(|| {
                Ldv2Error::InvalidArgument(format!(
                    "invalid FIXED_TENSOR spec elem_dtype={} shape={:?}",
                    spec.elem_dtype_id, spec.shape
                ))
            })?;
            DecodedValues::Fixed {
                row_byte_width: row_w,
                shape: spec.shape.clone(),
                data: vec![0u8; num_rows * row_w],
            }
        }
        TYPE_LIST => {
            let depth = spec.list_depth.max(1) as usize;
            let k = depth + usize::from(matches!(spec.elem_dtype_id, TYPE_UTF8 | TYPE_BINARY));
            let mut offset_levels = Vec::with_capacity(k);
            offset_levels.push(vec![0u64; num_rows + 1]);
            for _ in 1..k {
                offset_levels.push(vec![0u64]);
            }
            DecodedValues::ListVarLen {
                elem_dtype_id: spec.elem_dtype_id,
                list_depth: depth as u8,
                offset_levels,
                data: Vec::new(),
            }
        }
        TYPE_VAR_TENSOR => {
            let rank = spec.shape.len().max(1);
            let shape_dims: Vec<u32> = vec![0u32; rank];
            DecodedValues::VarTensor {
                elem_dtype_id: spec.elem_dtype_id,
                shape_dims,
                row_offsets: vec![0u64; num_rows + 1],
                row_shapes: vec![0u32; num_rows * rank],
                data: Vec::new(),
            }
        }
        TYPE_BLOB_REF => DecodedValues::BlobRef(vec![Default::default(); num_rows]),
        TYPE_VIDEO_SEGMENT => DecodedValues::VideoSegment(vec![Default::default(); num_rows]),
        TYPE_TEMPORAL_ARRAY => DecodedValues::TemporalArray {
            clip_offsets: vec![0u64; num_rows + 1],
            frame_offsets: vec![0u64],
            data: Vec::new(),
        },
        TYPE_ARROW_PASSTHROUGH => {
            if num_rows == 0 {
                DecodedValues::ArrowPassthrough(Vec::new())
            } else {
                return Err(Ldv2Error::UnsupportedFeature(
                    "all-null synthesis unsupported for TYPE_ARROW_PASSTHROUGH".into(),
                ));
            }
        }
        tid => {
            let row_w = primitive_byte_width(tid).ok_or_else(|| {
                Ldv2Error::UnsupportedFeature(format!(
                    "all-null synthesis unsupported for logical_type_id={tid}"
                ))
            })?;
            DecodedValues::Fixed {
                row_byte_width: row_w,
                shape: Vec::new(),
                data: vec![0u8; num_rows * row_w],
            }
        }
    };
    Ok(DecodedColumn {
        column_id: spec.file_local_column_id,
        name: spec.name.clone(),
        logical_type_id: spec.logical_type_id,
        elem_dtype_id: spec.elem_dtype_id,
        num_rows,
        validity,
        values,
    })
}

/// Losslessly widens/promotes a `DecodedColumn` to match `target_spec` (handling `cast_columns`,
/// schema widening across chunks, all-null placeholder chunks, and `FIXED_TENSOR -> VAR_TENSOR`).
pub fn widen_decoded_column(
    col: DecodedColumn,
    target_spec: &ColSchemaSpec,
) -> Ldv2Result<DecodedColumn> {
    let same_tid = col.logical_type_id == target_spec.logical_type_id;
    let same_elem = if matches!(
        target_spec.logical_type_id,
        TYPE_FIXED_TENSOR | TYPE_VAR_TENSOR | TYPE_LIST
    ) {
        col.elem_dtype_id == target_spec.elem_dtype_id
    } else {
        true
    };
    let same_shape = if target_spec.logical_type_id == TYPE_FIXED_TENSOR {
        match &col.values {
            DecodedValues::Fixed { shape, .. } => {
                target_spec.shape.is_empty() || *shape == target_spec.shape
            }
            _ => false,
        }
    } else {
        true
    };
    let same_list_depth = if target_spec.logical_type_id == TYPE_LIST && target_spec.list_depth > 0
    {
        match &col.values {
            DecodedValues::ListVarLen { list_depth, .. } => *list_depth == target_spec.list_depth,
            _ => false,
        }
    } else {
        true
    };
    if same_tid && same_elem && same_shape && same_list_depth {
        return Ok(col);
    }

    // 0-row chunks: retype cleanly to target_spec while preserving nullable validity metadata.
    if col.num_rows == 0 {
        let mut empty = synthesize_all_null_column(target_spec, 0)?;
        empty.column_id = col.column_id;
        empty.name = col.name;
        empty.validity = if col.validity.is_some() {
            Some(Vec::new())
        } else {
            None
        };
        return Ok(empty);
    }

    // All-null placeholder chunks (e.g. written as empty UTF8 before schema widened to int/tensor)
    if is_all_null_column(&col) {
        return synthesize_all_null_column(target_spec, col.num_rows);
    }

    let n = col.num_rows;
    match (col.logical_type_id, target_spec.logical_type_id) {
        // Scalar -> Scalar widening (e.g. i32 -> i64, f32 -> f64, i32 -> f64, bool -> i64)
        (src_tid, dst_tid)
            if primitive_byte_width(src_tid).is_some()
                && primitive_byte_width(dst_tid).is_some() =>
        {
            let DecodedValues::Fixed { data, .. } = col.values else {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "expected Fixed values for scalar type {src_tid}"
                )));
            };
            let widened = widen_primitive_slice(src_tid, dst_tid, &data, n)?;
            let dw = primitive_byte_width(dst_tid).unwrap();
            Ok(DecodedColumn {
                column_id: col.column_id,
                name: col.name,
                logical_type_id: dst_tid,
                elem_dtype_id: 0,
                num_rows: n,
                validity: col.validity,
                values: DecodedValues::Fixed {
                    row_byte_width: dw,
                    shape: Vec::new(),
                    data: widened,
                },
            })
        }
        // FIXED_TENSOR -> FIXED_TENSOR element dtype widening (same shape)
        (TYPE_FIXED_TENSOR, TYPE_FIXED_TENSOR) => {
            let DecodedValues::Fixed { shape, data, .. } = col.values else {
                return Err(Ldv2Error::InvalidFormat(
                    "expected Fixed values for TYPE_FIXED_TENSOR".into(),
                ));
            };
            if !target_spec.shape.is_empty() && shape != target_spec.shape {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "FIXED_TENSOR shape mismatch {:?} vs {:?}",
                    shape, target_spec.shape
                )));
            }
            let per_row_elems: usize = shape.iter().map(|&d| d as usize).product();
            let total_elems = n.checked_mul(per_row_elems).ok_or_else(|| {
                Ldv2Error::InvalidFormat("FIXED_TENSOR element count overflow".into())
            })?;
            let widened = widen_primitive_slice(
                col.elem_dtype_id,
                target_spec.elem_dtype_id,
                &data,
                total_elems,
            )?;
            let new_rw = tensor_row_byte_width(target_spec.elem_dtype_id, per_row_elems)
                .ok_or_else(|| {
                    Ldv2Error::InvalidArgument(format!(
                        "invalid widened FIXED_TENSOR elem_dtype={}",
                        target_spec.elem_dtype_id
                    ))
                })?;
            Ok(DecodedColumn {
                column_id: col.column_id,
                name: col.name,
                logical_type_id: TYPE_FIXED_TENSOR,
                elem_dtype_id: target_spec.elem_dtype_id,
                num_rows: n,
                validity: col.validity,
                values: DecodedValues::Fixed {
                    row_byte_width: new_rw,
                    shape,
                    data: widened,
                },
            })
        }
        // FIXED_TENSOR -> VAR_TENSOR promotion (e.g., mixed shapes across compacted chunks!)
        (TYPE_FIXED_TENSOR, TYPE_VAR_TENSOR) => {
            let DecodedValues::Fixed { shape, data, .. } = col.values else {
                return Err(Ldv2Error::InvalidFormat(
                    "expected Fixed values for TYPE_FIXED_TENSOR".into(),
                ));
            };
            let per_row_elems: usize = shape.iter().map(|&d| d as usize).product();
            let total_elems = n.checked_mul(per_row_elems).ok_or_else(|| {
                Ldv2Error::InvalidFormat("FIXED_TENSOR element count overflow".into())
            })?;
            let target_elem = if target_spec.elem_dtype_id != 0 {
                target_spec.elem_dtype_id
            } else {
                col.elem_dtype_id
            };
            let widened = if col.elem_dtype_id != target_elem {
                widen_primitive_slice(col.elem_dtype_id, target_elem, &data, total_elems)?
            } else {
                data
            };
            if is_sub_byte_dtype(target_elem) && !per_row_elems.is_multiple_of(2) {
                return Err(Ldv2Error::UnsupportedFeature(format!(
                    "VAR_TENSOR promotion requires even element count per row for 4-bit elem_dtype={target_elem} (got {per_row_elems})"
                )));
            }
            let row_bytes = tensor_row_byte_width(target_elem, per_row_elems).ok_or_else(|| {
                Ldv2Error::UnsupportedFeature(format!(
                    "VAR_TENSOR promotion unsupported for elem_dtype={target_elem}"
                ))
            })?;
            let mut row_offsets = Vec::with_capacity(n + 1);
            let mut row_shapes = Vec::with_capacity(n * shape.len());
            let mut out_data = Vec::with_capacity(widened.len());
            let mut elem_cursor = 0u64;
            row_offsets.push(0u64);
            for i in 0..n {
                if col.validity.as_deref().is_some_and(|v| v[i] == 0) {
                    row_shapes.extend(std::iter::repeat_n(0u32, shape.len()));
                } else {
                    row_shapes.extend_from_slice(&shape);
                    out_data.extend_from_slice(&widened[i * row_bytes..(i + 1) * row_bytes]);
                    elem_cursor += per_row_elems as u64;
                }
                row_offsets.push(elem_cursor);
            }
            let shape_dims: Vec<u32> = vec![0u32; shape.len()];
            Ok(DecodedColumn {
                column_id: col.column_id,
                name: col.name,
                logical_type_id: TYPE_VAR_TENSOR,
                elem_dtype_id: target_elem,
                num_rows: n,
                validity: col.validity,
                values: DecodedValues::VarTensor {
                    elem_dtype_id: target_elem,
                    shape_dims,
                    row_offsets,
                    row_shapes,
                    data: out_data,
                },
            })
        }
        // VAR_TENSOR -> VAR_TENSOR elem_dtype widening (row_offsets are element offsets — invariant!)
        (TYPE_VAR_TENSOR, TYPE_VAR_TENSOR) if col.elem_dtype_id != target_spec.elem_dtype_id => {
            let DecodedValues::VarTensor {
                elem_dtype_id: src_elem,
                shape_dims,
                row_offsets,
                row_shapes,
                data,
            } = col.values
            else {
                return Err(Ldv2Error::InvalidFormat("expected VarTensor values".into()));
            };
            let sw = primitive_byte_width(src_elem).ok_or_else(|| {
                Ldv2Error::UnsupportedFeature(format!("cannot widen VAR_TENSOR elem {src_elem}"))
            })?;
            let total_elems = data.len() / sw;
            let widened =
                widen_primitive_slice(src_elem, target_spec.elem_dtype_id, &data, total_elems)?;
            Ok(DecodedColumn {
                column_id: col.column_id,
                name: col.name,
                logical_type_id: TYPE_VAR_TENSOR,
                elem_dtype_id: target_spec.elem_dtype_id,
                num_rows: n,
                validity: col.validity,
                values: DecodedValues::VarTensor {
                    elem_dtype_id: target_spec.elem_dtype_id,
                    shape_dims,
                    row_offsets,
                    row_shapes,
                    data: widened,
                },
            })
        }
        // All-empty TYPE_LIST placeholder -> JSON UTF-8 (when another chunk serialized nested/nullable list as JSON)
        (TYPE_LIST, TYPE_UTF8) => {
            let DecodedValues::ListVarLen {
                offset_levels,
                data,
                ..
            } = col.values
            else {
                return Err(Ldv2Error::InvalidFormat(
                    "expected ListVarLen values for TYPE_LIST".into(),
                ));
            };
            let all_empty = data.is_empty()
                && offset_levels
                    .iter()
                    .all(|lvl| lvl.last().copied() == Some(0));
            if !all_empty {
                return Err(Ldv2Error::UnsupportedFeature(
                    "cannot widen non-empty TYPE_LIST to TYPE_UTF8".into(),
                ));
            }
            let mut offsets = Vec::with_capacity(n + 1);
            let mut out_data = Vec::with_capacity(n * 2);
            offsets.push(0u64);
            for i in 0..n {
                if col.validity.as_ref().is_none_or(|v| v[i] != 0) {
                    out_data.extend_from_slice(b"[]");
                }
                offsets.push(out_data.len() as u64);
            }
            Ok(DecodedColumn {
                column_id: col.column_id,
                name: col.name,
                logical_type_id: TYPE_UTF8,
                elem_dtype_id: 0,
                num_rows: n,
                validity: col.validity,
                values: DecodedValues::VarLen {
                    is_utf8: true,
                    offsets,
                    data: out_data,
                },
            })
        }
        // TYPE_LIST -> TYPE_LIST (empty-list placeholder retagging, depth promotion, + primitive widening)
        (TYPE_LIST, TYPE_LIST)
            if target_spec.elem_dtype_id != 0
                && (col.elem_dtype_id != target_spec.elem_dtype_id || !same_list_depth) =>
        {
            let DecodedValues::ListVarLen {
                elem_dtype_id: src_elem,
                list_depth,
                mut offset_levels,
                data,
            } = col.values
            else {
                return Err(Ldv2Error::InvalidFormat(
                    "expected ListVarLen values for TYPE_LIST".into(),
                ));
            };
            let all_empty = data.is_empty()
                && offset_levels
                    .iter()
                    .all(|lvl| lvl.last().copied() == Some(0));
            if all_empty {
                let target_depth = target_spec.list_depth.max(list_depth).max(1) as usize;
                let expected_k = target_depth
                    + usize::from(matches!(target_spec.elem_dtype_id, TYPE_UTF8 | TYPE_BINARY));
                while offset_levels.len() < expected_k {
                    offset_levels.push(vec![0u64]);
                }
                offset_levels.truncate(expected_k);
                return Ok(DecodedColumn {
                    column_id: col.column_id,
                    name: col.name,
                    logical_type_id: TYPE_LIST,
                    elem_dtype_id: target_spec.elem_dtype_id,
                    num_rows: n,
                    validity: col.validity,
                    values: DecodedValues::ListVarLen {
                        elem_dtype_id: target_spec.elem_dtype_id,
                        list_depth: target_depth as u8,
                        offset_levels,
                        data: Vec::new(),
                    },
                });
            }
            if !same_list_depth {
                return Err(Ldv2Error::UnsupportedFeature(format!(
                    "cannot widen non-empty TYPE_LIST depth {list_depth} -> {}",
                    target_spec.list_depth
                )));
            }
            let sw = primitive_byte_width(src_elem).ok_or_else(|| {
                Ldv2Error::UnsupportedFeature(format!(
                    "cannot widen TYPE_LIST elem {src_elem} -> {}",
                    target_spec.elem_dtype_id
                ))
            })?;
            if !data.len().is_multiple_of(sw) {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "TYPE_LIST data len {} not divisible by elem width {sw}",
                    data.len()
                )));
            }
            let total_elems = data.len() / sw;
            let widened =
                widen_primitive_slice(src_elem, target_spec.elem_dtype_id, &data, total_elems)?;
            Ok(DecodedColumn {
                column_id: col.column_id,
                name: col.name,
                logical_type_id: TYPE_LIST,
                elem_dtype_id: target_spec.elem_dtype_id,
                num_rows: n,
                validity: col.validity,
                values: DecodedValues::ListVarLen {
                    elem_dtype_id: target_spec.elem_dtype_id,
                    list_depth,
                    offset_levels,
                    data: widened,
                },
            })
        }
        (src_tid, dst_tid) => Err(Ldv2Error::UnsupportedFeature(format!(
            "unsupported column widening for '{}': type {} (elem {}) -> type {} (elem {})",
            col.name, src_tid, col.elem_dtype_id, dst_tid, target_spec.elem_dtype_id
        ))),
    }
}

fn spec_from_decoded(col: &DecodedColumn) -> ColSchemaSpec {
    let (shape, list_depth) = match &col.values {
        DecodedValues::Fixed { shape, .. } => (shape.clone(), 0),
        DecodedValues::ListVarLen { list_depth, .. } => (Vec::new(), *list_depth),
        DecodedValues::VarTensor { shape_dims, .. } => (vec![0u32; shape_dims.len()], 0),
        _ => (Vec::new(), 0),
    };
    ColSchemaSpec {
        name: col.name.clone(),
        file_local_column_id: col.column_id,
        logical_type_id: col.logical_type_id,
        elem_dtype_id: col.elem_dtype_id,
        shape,
        list_depth,
        nullable: col.validity.is_some(),
        default_val: None,
        codec_id: None,
        codec_param: None,
    }
}

/// Merges a sparse row-patch `.col.ld2` column (`patch`, `K` rows) on top of a full `base` column (`N` rows).
pub fn merge_sparse_overlay_column(
    base: &DecodedColumn,
    patch: &DecodedColumn,
    sparse_map: &RoaringBitmap,
) -> Ldv2Result<DecodedColumn> {
    let n = base.num_rows;
    let k = patch.num_rows;
    if sparse_map.len() != k as u64 {
        return Err(Ldv2Error::InvalidFormat(format!(
            "sparse_map len {} != patch.num_rows {k}",
            sparse_map.len()
        )));
    }
    // If base chunk was physically narrower (e.g. int32 before cast_columns("int64")) or all-null
    // placeholder, or shape/list_depth differs, widen base losslessly to match patch before splicing!
    let shape_or_depth_differs = match (&base.values, &patch.values) {
        (DecodedValues::Fixed { shape: bs, .. }, DecodedValues::Fixed { shape: ps, .. }) => {
            bs != ps
        }
        (
            DecodedValues::ListVarLen { list_depth: bd, .. },
            DecodedValues::ListVarLen { list_depth: pd, .. },
        ) => bd != pd,
        _ => false,
    };
    let needs_widen = base.logical_type_id != patch.logical_type_id
        || (matches!(
            base.logical_type_id,
            TYPE_FIXED_TENSOR | TYPE_VAR_TENSOR | TYPE_LIST
        ) && base.elem_dtype_id != patch.elem_dtype_id)
        || shape_or_depth_differs;
    if k == 0 {
        if needs_widen {
            let pspec = spec_from_decoded(patch);
            return widen_decoded_column(base.clone(), &pspec);
        }
        return Ok(base.clone());
    }
    if let Some(max_r) = sparse_map.max() {
        if (max_r as usize) >= n {
            return Err(Ldv2Error::InvalidFormat(format!(
                "sparse row {max_r} >= base num_rows {n}"
            )));
        }
    }

    let widened_holder;
    let base_ref: &DecodedColumn = if needs_widen {
        let pspec = spec_from_decoded(patch);
        widened_holder = widen_decoded_column(base.clone(), &pspec)?;
        &widened_holder
    } else {
        base
    };

    let validity = match (&base_ref.validity, &patch.validity) {
        (None, None) => None,
        (b_opt, p_opt) => {
            let mut out_v = match b_opt {
                Some(bv) => bv.clone(),
                None => vec![1u8; n],
            };
            for (p_idx, base_r) in sparse_map.iter().enumerate() {
                let ri = base_r as usize;
                out_v[ri] = match p_opt {
                    Some(pv) => pv[p_idx],
                    None => 1,
                };
            }
            Some(out_v)
        }
    };

    let values = match (&base_ref.values, &patch.values) {
        (
            DecodedValues::Fixed {
                row_byte_width: bw,
                shape,
                data: bdata,
            },
            DecodedValues::Fixed {
                row_byte_width: pw,
                data: pdata,
                ..
            },
        ) => {
            if bw != pw {
                return Err(Ldv2Error::InvalidFormat(format!(
                    "sparse overlay row_byte_width mismatch ({pw} vs base {bw})"
                )));
            }
            let w = *bw;
            let mut out = bdata.clone();
            for (p_idx, base_r) in sparse_map.iter().enumerate() {
                let ri = base_r as usize;
                out[ri * w..(ri + 1) * w].copy_from_slice(&pdata[p_idx * w..(p_idx + 1) * w]);
            }
            DecodedValues::Fixed {
                row_byte_width: w,
                shape: shape.clone(),
                data: out,
            }
        }
        (
            DecodedValues::VarLen {
                is_utf8,
                offsets: boffs,
                data: bdata,
            },
            DecodedValues::VarLen {
                offsets: poffs,
                data: pdata,
                ..
            },
        ) => {
            // Single linear pass splicing sorted sparse rows.
            let sparse_rows: Vec<u32> = sparse_map.iter().collect();
            let mut total = bdata.len();
            for (p_idx, &br) in sparse_rows.iter().enumerate() {
                let ri = br as usize;
                let old_len = (boffs[ri + 1] - boffs[ri]) as usize;
                let new_len = (poffs[p_idx + 1] - poffs[p_idx]) as usize;
                total = total + new_len - old_len;
            }
            let mut out_offs = Vec::with_capacity(n + 1);
            out_offs.push(0u64);
            let mut out_data = Vec::with_capacity(total);
            let mut sp = 0usize;
            for i in 0..n {
                if sp < sparse_rows.len() && sparse_rows[sp] as usize == i {
                    let s = poffs[sp] as usize;
                    let e = poffs[sp + 1] as usize;
                    out_data.extend_from_slice(&pdata[s..e]);
                    sp += 1;
                } else {
                    let s = boffs[i] as usize;
                    let e = boffs[i + 1] as usize;
                    out_data.extend_from_slice(&bdata[s..e]);
                }
                out_offs.push(out_data.len() as u64);
            }
            DecodedValues::VarLen {
                is_utf8: *is_utf8,
                offsets: out_offs,
                data: out_data,
            }
        }
        (DecodedValues::BlobRef(brows), DecodedValues::BlobRef(prows)) => {
            let mut out = brows.clone();
            for (p_idx, base_r) in sparse_map.iter().enumerate() {
                out[base_r as usize] = prows[p_idx];
            }
            DecodedValues::BlobRef(out)
        }
        (DecodedValues::VideoSegment(brows), DecodedValues::VideoSegment(prows)) => {
            let mut out = brows.clone();
            for (p_idx, base_r) in sparse_map.iter().enumerate() {
                out[base_r as usize] = prows[p_idx];
            }
            DecodedValues::VideoSegment(out)
        }
        _ => {
            return Err(Ldv2Error::UnsupportedFeature(format!(
                "sparse overlay merge unsupported for column '{}' (type {})",
                base_ref.name, base_ref.logical_type_id
            )));
        }
    };

    Ok(DecodedColumn {
        column_id: base_ref.column_id,
        name: base_ref.name.clone(),
        logical_type_id: base_ref.logical_type_id,
        elem_dtype_id: base_ref.elem_dtype_id,
        num_rows: n,
        validity,
        values,
    })
}

/// Targeted random-row read across a base chunk + sparse `.col.ld2` patch overlay!
/// Never touches the base chunk if all requested rows are satisfied by the sparse patch.
pub fn take_merged_sparse_overlay(
    base_reader: &ChunkReaderV2,
    base_col_id: u32,
    sparse_reader: &ChunkReaderV2,
    sparse_col_id: u32,
    row_indices: Option<&[u32]>,
) -> Ldv2Result<DecodedColumn> {
    let &base_idx = base_reader.id_to_index.get(&base_col_id).ok_or_else(|| {
        Ldv2Error::InvalidArgument(format!("base column_id {base_col_id} not found"))
    })?;
    let &sparse_idx = sparse_reader
        .id_to_index
        .get(&sparse_col_id)
        .ok_or_else(|| {
            Ldv2Error::InvalidArgument(format!("sparse column_id {sparse_col_id} not found"))
        })?;
    let base_name = &base_reader.column_names[base_idx];
    let sparse_name = &sparse_reader.column_names[sparse_idx];

    let Some(sparse_map) = sparse_reader.sparse_row_map.as_ref() else {
        // Dense sidecar — read directly without touching base!
        return match row_indices {
            None => sparse_reader.read_column_by_index(sparse_idx),
            Some(rows) => sparse_reader.take_column_rows(sparse_name, rows),
        };
    };

    let is_blob_or_video = matches!(
        base_reader.columns[base_idx].logical_type_id,
        TYPE_BLOB_REF | TYPE_VIDEO_SEGMENT
    ) || matches!(
        sparse_reader.columns[sparse_idx].logical_type_id,
        TYPE_BLOB_REF | TYPE_VIDEO_SEGMENT
    );
    let blob_tables_differ = base_reader.blob_ref_tables != sparse_reader.blob_ref_tables;

    let Some(rows) = row_indices else {
        if is_blob_or_video && blob_tables_differ && !sparse_map.is_empty() {
            return Err(Ldv2Error::UnsupportedFeature(
                "sparse overlay read on BLOB_REF/VIDEO_SEGMENT with distinct blob_ref_tables is unsupported"
                    .into(),
            ));
        }
        let base_col = base_reader.read_column_by_index(base_idx)?;
        let patch_col = sparse_reader.read_column_by_index(sparse_idx)?;
        return merge_sparse_overlay_column(&base_col, &patch_col, sparse_map);
    };

    if rows.is_empty() {
        let mut empty_sp = sparse_reader.take_column_rows(sparse_name, &[])?;
        empty_sp.column_id = base_reader.columns[base_idx].column_id;
        empty_sp.name = base_name.to_string();
        return Ok(empty_sp);
    }

    // Partition requested rows into unpatched (base) vs patched (sparse, via rank-1).
    let mut base_req: Vec<u32> = Vec::new();
    let mut patch_req: Vec<u32> = Vec::new();
    let mut from_patch: Vec<bool> = Vec::with_capacity(rows.len());
    for &r in rows {
        if sparse_map.contains(r) {
            let p_idx = (sparse_map.rank(r) - 1) as u32;
            patch_req.push(p_idx);
            from_patch.push(true);
        } else {
            base_req.push(r);
            from_patch.push(false);
        }
    }

    if let Some(max_r) = sparse_map.max() {
        if max_r >= base_reader.header.num_rows {
            return Err(Ldv2Error::InvalidFormat(format!(
                "sparse row {max_r} >= base num_rows {}",
                base_reader.header.num_rows
            )));
        }
    }

    if patch_req.is_empty() {
        let base_sub = base_reader.take_column_rows(base_name, &base_req)?;
        let sp_desc = &sparse_reader.columns[sparse_idx];
        let sp_shape = sparse_reader.column_shape_slice(sp_desc);
        let shape_or_depth_differs = match &base_sub.values {
            DecodedValues::Fixed { shape: bs, .. }
                if sp_desc.logical_type_id == TYPE_FIXED_TENSOR =>
            {
                bs.as_slice() != sp_shape
            }
            DecodedValues::ListVarLen { list_depth: bd, .. }
                if sp_desc.logical_type_id == TYPE_LIST =>
            {
                *bd != sp_desc.list_depth
            }
            _ => false,
        };
        if base_sub.logical_type_id != sp_desc.logical_type_id
            || (matches!(
                base_sub.logical_type_id,
                TYPE_FIXED_TENSOR | TYPE_VAR_TENSOR | TYPE_LIST
            ) && base_sub.elem_dtype_id != sp_desc.elem_dtype_id)
            || shape_or_depth_differs
        {
            let sp_empty = sparse_reader.take_column_rows(sparse_name, &[])?;
            let mut target_spec = spec_from_decoded(&sp_empty);
            target_spec.name = base_sub.name.clone();
            target_spec.file_local_column_id = base_sub.column_id;
            target_spec.nullable = base_sub.validity.is_some();
            return widen_decoded_column(base_sub, &target_spec);
        }
        return Ok(base_sub);
    }
    if is_blob_or_video && blob_tables_differ {
        return Err(Ldv2Error::UnsupportedFeature(
            "sparse overlay read on BLOB_REF/VIDEO_SEGMENT with distinct blob_ref_tables is unsupported"
                .into(),
        ));
    }
    if base_req.is_empty() {
        let mut patch_sub = sparse_reader.take_column_rows(sparse_name, &patch_req)?;
        patch_sub.column_id = base_reader.columns[base_idx].column_id;
        patch_sub.name = base_name.to_string();
        return Ok(patch_sub);
    }

    let mut base_sub = base_reader.take_column_rows(base_name, &base_req)?;
    let patch_sub = sparse_reader.take_column_rows(sparse_name, &patch_req)?;

    // Widen base_sub to patch_sub if schema widened after base chunk creation (e.g. cast_columns).
    let shape_or_depth_differs = match (&base_sub.values, &patch_sub.values) {
        (DecodedValues::Fixed { shape: bs, .. }, DecodedValues::Fixed { shape: ps, .. }) => {
            bs != ps
        }
        (
            DecodedValues::ListVarLen { list_depth: bd, .. },
            DecodedValues::ListVarLen { list_depth: pd, .. },
        ) => bd != pd,
        _ => false,
    };
    if base_sub.logical_type_id != patch_sub.logical_type_id
        || (matches!(
            base_sub.logical_type_id,
            TYPE_FIXED_TENSOR | TYPE_VAR_TENSOR | TYPE_LIST
        ) && base_sub.elem_dtype_id != patch_sub.elem_dtype_id)
        || shape_or_depth_differs
    {
        let pspec = spec_from_decoded(&patch_sub);
        base_sub = widen_decoded_column(base_sub, &pspec)?;
    }

    // Interleave base_sub and patch_sub in exact `from_patch` order.
    let n = rows.len();
    let validity = match (&base_sub.validity, &patch_sub.validity) {
        (None, None) => None,
        (bv, pv) => {
            let mut out = Vec::with_capacity(n);
            let (mut bi, mut pi) = (0usize, 0usize);
            for &is_p in &from_patch {
                if is_p {
                    out.push(pv.as_deref().map_or(1, |v| v[pi]));
                    pi += 1;
                } else {
                    out.push(bv.as_deref().map_or(1, |v| v[bi]));
                    bi += 1;
                }
            }
            Some(out)
        }
    };

    let values = match (&base_sub.values, &patch_sub.values) {
        (
            DecodedValues::Fixed {
                row_byte_width: w,
                shape,
                data: bdata,
            },
            DecodedValues::Fixed {
                row_byte_width: pw,
                data: pdata,
                ..
            },
        ) => {
            if w != pw {
                return Err(Ldv2Error::InvalidFormat(
                    "sparse take row_byte_width mismatch".into(),
                ));
            }
            let w = *w;
            let mut out = Vec::with_capacity(n * w);
            let (mut bi, mut pi) = (0usize, 0usize);
            for &is_p in &from_patch {
                if is_p {
                    out.extend_from_slice(&pdata[pi * w..(pi + 1) * w]);
                    pi += 1;
                } else {
                    out.extend_from_slice(&bdata[bi * w..(bi + 1) * w]);
                    bi += 1;
                }
            }
            DecodedValues::Fixed {
                row_byte_width: w,
                shape: shape.clone(),
                data: out,
            }
        }
        (
            DecodedValues::VarLen {
                is_utf8,
                offsets: boffs,
                data: bdata,
            },
            DecodedValues::VarLen {
                offsets: poffs,
                data: pdata,
                ..
            },
        ) => {
            let mut out_offs = Vec::with_capacity(n + 1);
            out_offs.push(0u64);
            let mut out_data = Vec::with_capacity(bdata.len() + pdata.len());
            let (mut bi, mut pi) = (0usize, 0usize);
            for &is_p in &from_patch {
                if is_p {
                    out_data.extend_from_slice(&pdata[poffs[pi] as usize..poffs[pi + 1] as usize]);
                    pi += 1;
                } else {
                    out_data.extend_from_slice(&bdata[boffs[bi] as usize..boffs[bi + 1] as usize]);
                    bi += 1;
                }
                out_offs.push(out_data.len() as u64);
            }
            DecodedValues::VarLen {
                is_utf8: *is_utf8,
                offsets: out_offs,
                data: out_data,
            }
        }
        (DecodedValues::BlobRef(brows), DecodedValues::BlobRef(prows)) => {
            if !patch_req.is_empty() && base_reader.blob_ref_tables != sparse_reader.blob_ref_tables
            {
                return Err(Ldv2Error::UnsupportedFeature(
                    "sparse overlay read on BLOB_REF with distinct blob_ref_tables is unsupported"
                        .into(),
                ));
            }
            let mut out = Vec::with_capacity(n);
            let (mut bi, mut pi) = (0usize, 0usize);
            for &is_p in &from_patch {
                if is_p {
                    out.push(prows[pi]);
                    pi += 1;
                } else {
                    out.push(brows[bi]);
                    bi += 1;
                }
            }
            DecodedValues::BlobRef(out)
        }
        (DecodedValues::VideoSegment(brows), DecodedValues::VideoSegment(prows)) => {
            if !patch_req.is_empty() && base_reader.blob_ref_tables != sparse_reader.blob_ref_tables
            {
                return Err(Ldv2Error::UnsupportedFeature(
                    "sparse overlay read on VIDEO_SEGMENT with distinct blob_ref_tables is unsupported"
                        .into(),
                ));
            }
            let mut out = Vec::with_capacity(n);
            let (mut bi, mut pi) = (0usize, 0usize);
            for &is_p in &from_patch {
                if is_p {
                    out.push(prows[pi]);
                    pi += 1;
                } else {
                    out.push(brows[bi]);
                    bi += 1;
                }
            }
            DecodedValues::VideoSegment(out)
        }
        _ => {
            // Fallback: full merge then slice.
            let base_full = base_reader.read_column_by_index(base_idx)?;
            let patch_full = sparse_reader.read_column_by_index(sparse_idx)?;
            let merged = merge_sparse_overlay_column(&base_full, &patch_full, sparse_map)?;
            return slice_decoded_column(&merged, rows);
        }
    };

    Ok(DecodedColumn {
        column_id: base_sub.column_id,
        name: base_sub.name,
        logical_type_id: base_sub.logical_type_id,
        elem_dtype_id: base_sub.elem_dtype_id,
        num_rows: n,
        validity,
        values,
    })
}

/// Concatenates 1..N `DecodedColumn`s into a single contiguous `DecodedColumn` (for `compact()`).
/// Takes ownership so the common 1-chunk case is a zero-copy O(1) move!
pub fn concat_decoded_columns(mut cols: Vec<DecodedColumn>) -> Ldv2Result<DecodedColumn> {
    if cols.is_empty() {
        return Err(Ldv2Error::InvalidArgument(
            "concat_decoded_columns requires at least 1 column".into(),
        ));
    }
    if cols.len() == 1 {
        return Ok(cols.pop().unwrap());
    }
    let first = &cols[0];
    for c in &cols[1..] {
        if c.logical_type_id != first.logical_type_id || c.elem_dtype_id != first.elem_dtype_id {
            return Err(Ldv2Error::InvalidFormat(format!(
                "column '{}' type mismatch in concat: ({}, {}) vs ({}, {})",
                first.name,
                first.logical_type_id,
                first.elem_dtype_id,
                c.logical_type_id,
                c.elem_dtype_id
            )));
        }
    }
    let total_rows: usize = cols.iter().map(|c| c.num_rows).sum();
    let any_nullable = cols.iter().any(|c| c.validity.is_some());
    let validity = if any_nullable {
        let mut out_v = Vec::with_capacity(total_rows);
        for c in &cols {
            match &c.validity {
                Some(v) => out_v.extend_from_slice(v),
                None => out_v.resize(out_v.len() + c.num_rows, 1u8),
            }
        }
        Some(out_v)
    } else {
        None
    };

    let values = match &first.values {
        DecodedValues::Fixed {
            row_byte_width,
            shape,
            ..
        } => {
            let mut total_bytes = 0usize;
            for c in &cols {
                match &c.values {
                    DecodedValues::Fixed {
                        row_byte_width: rw,
                        shape: sh,
                        data,
                    } => {
                        if rw != row_byte_width || sh != shape {
                            return Err(Ldv2Error::InvalidFormat(format!(
                                "mismatched Fixed layout in concat for '{}': width {rw} vs {row_byte_width}, shape {sh:?} vs {shape:?}",
                                first.name
                            )));
                        }
                        total_bytes += data.len();
                    }
                    _ => {
                        return Err(Ldv2Error::InvalidFormat(
                            "mismatched Fixed variant in concat".into(),
                        ))
                    }
                }
            }
            let mut out = Vec::with_capacity(total_bytes);
            for c in &cols {
                if let DecodedValues::Fixed { data, .. } = &c.values {
                    out.extend_from_slice(data);
                }
            }
            DecodedValues::Fixed {
                row_byte_width: *row_byte_width,
                shape: shape.clone(),
                data: out,
            }
        }
        DecodedValues::VarLen { is_utf8, .. } => {
            let mut total_bytes = 0usize;
            for c in &cols {
                match &c.values {
                    DecodedValues::VarLen {
                        is_utf8: u, data, ..
                    } => {
                        if u != is_utf8 {
                            return Err(Ldv2Error::InvalidFormat(
                                "mismatched VarLen utf8 flag in concat".into(),
                            ));
                        }
                        total_bytes += data.len();
                    }
                    _ => {
                        return Err(Ldv2Error::InvalidFormat(
                            "mismatched VarLen variant in concat".into(),
                        ))
                    }
                }
            }
            let mut out_offs = Vec::with_capacity(total_rows + 1);
            out_offs.push(0u64);
            let mut out_data = Vec::with_capacity(total_bytes);
            for c in &cols {
                if let DecodedValues::VarLen { offsets, data, .. } = &c.values {
                    let base = out_data.len() as u64;
                    out_data.extend_from_slice(data);
                    for &o in &offsets[1..] {
                        out_offs.push(base + o);
                    }
                }
            }
            DecodedValues::VarLen {
                is_utf8: *is_utf8,
                offsets: out_offs,
                data: out_data,
            }
        }
        DecodedValues::ListVarLen {
            elem_dtype_id,
            list_depth,
            offset_levels,
            ..
        } => {
            let k = offset_levels.len();
            let mut out_levels: Vec<Vec<u64>> = (0..k).map(|_| vec![0u64]).collect();
            let mut out_data = Vec::new();
            for c in &cols {
                if let DecodedValues::ListVarLen {
                    elem_dtype_id: ed,
                    list_depth: ld,
                    offset_levels: lvls,
                    data,
                } = &c.values
                {
                    if ed != elem_dtype_id || ld != list_depth || lvls.len() != k {
                        return Err(Ldv2Error::InvalidFormat(
                            "mismatched ListVarLen depth/elem in concat".into(),
                        ));
                    }
                    for li in 0..k {
                        let base = *out_levels[li].last().unwrap();
                        for &v in &lvls[li][1..] {
                            out_levels[li].push(base + v);
                        }
                    }
                    out_data.extend_from_slice(data);
                } else {
                    return Err(Ldv2Error::InvalidFormat(
                        "mismatched ListVarLen variant in concat".into(),
                    ));
                }
            }
            DecodedValues::ListVarLen {
                elem_dtype_id: *elem_dtype_id,
                list_depth: *list_depth,
                offset_levels: out_levels,
                data: out_data,
            }
        }
        DecodedValues::VarTensor {
            elem_dtype_id,
            shape_dims,
            ..
        } => {
            let mut merged_dims = shape_dims.clone();
            let mut out_offs = Vec::with_capacity(total_rows + 1);
            out_offs.push(0u64);
            let mut out_shapes = Vec::with_capacity(total_rows * shape_dims.len());
            let mut out_data = Vec::new();
            for c in &cols {
                if let DecodedValues::VarTensor {
                    elem_dtype_id: ed,
                    shape_dims: sd,
                    row_offsets,
                    row_shapes,
                    data,
                } = &c.values
                {
                    if ed != elem_dtype_id || sd.len() != shape_dims.len() {
                        return Err(Ldv2Error::InvalidFormat(
                            "mismatched VarTensor rank/elem in concat".into(),
                        ));
                    }
                    for (md, &d) in merged_dims.iter_mut().zip(sd.iter()) {
                        if *md != d {
                            *md = 0;
                        }
                    }
                    let base = *out_offs.last().unwrap();
                    for &o in &row_offsets[1..] {
                        out_offs.push(base + o);
                    }
                    out_shapes.extend_from_slice(row_shapes);
                    out_data.extend_from_slice(data);
                } else {
                    return Err(Ldv2Error::InvalidFormat(
                        "mismatched VarTensor variant in concat".into(),
                    ));
                }
            }
            DecodedValues::VarTensor {
                elem_dtype_id: *elem_dtype_id,
                shape_dims: merged_dims,
                row_offsets: out_offs,
                row_shapes: out_shapes,
                data: out_data,
            }
        }
        DecodedValues::BlobRef(_) => {
            let mut out = Vec::with_capacity(total_rows);
            for c in &cols {
                if let DecodedValues::BlobRef(r) = &c.values {
                    out.extend_from_slice(r);
                } else {
                    return Err(Ldv2Error::InvalidFormat(
                        "mismatched BlobRef variant in concat".into(),
                    ));
                }
            }
            DecodedValues::BlobRef(out)
        }
        DecodedValues::VideoSegment(_) => {
            let mut out = Vec::with_capacity(total_rows);
            for c in &cols {
                if let DecodedValues::VideoSegment(r) = &c.values {
                    out.extend_from_slice(r);
                } else {
                    return Err(Ldv2Error::InvalidFormat(
                        "mismatched VideoSegment variant in concat".into(),
                    ));
                }
            }
            DecodedValues::VideoSegment(out)
        }
        DecodedValues::TemporalArray { .. } => {
            let mut out_clips = vec![0u64];
            let mut out_frames = vec![0u64];
            let mut out_data = Vec::new();
            for c in &cols {
                if let DecodedValues::TemporalArray {
                    clip_offsets,
                    frame_offsets,
                    data,
                } = &c.values
                {
                    let cbase = *out_clips.last().unwrap();
                    for &v in &clip_offsets[1..] {
                        out_clips.push(cbase + v);
                    }
                    let fbase = *out_frames.last().unwrap();
                    for &v in &frame_offsets[1..] {
                        out_frames.push(fbase + v);
                    }
                    out_data.extend_from_slice(data);
                } else {
                    return Err(Ldv2Error::InvalidFormat(
                        "mismatched TemporalArray variant in concat".into(),
                    ));
                }
            }
            DecodedValues::TemporalArray {
                clip_offsets: out_clips,
                frame_offsets: out_frames,
                data: out_data,
            }
        }
        DecodedValues::ArrowPassthrough(_) => {
            let mut out = Vec::new();
            for c in &cols {
                if let DecodedValues::ArrowPassthrough(fr) = &c.values {
                    out.extend_from_slice(fr);
                } else {
                    return Err(Ldv2Error::InvalidFormat(
                        "mismatched ArrowPassthrough variant in concat".into(),
                    ));
                }
            }
            DecodedValues::ArrowPassthrough(out)
        }
    };

    Ok(DecodedColumn {
        column_id: first.column_id,
        name: first.name.clone(),
        logical_type_id: first.logical_type_id,
        elem_dtype_id: first.elem_dtype_id,
        num_rows: total_rows,
        validity,
        values,
    })
}

/// Synthesizes a `DecodedColumn` of `num_rows` filled with the schema default (or NULLs).
pub fn synthesize_default_column(
    spec: &ColSchemaSpec,
    num_rows: usize,
) -> Ldv2Result<DecodedColumn> {
    let default_val = spec.default_val.clone().unwrap_or(ScalarValue::Null);
    if matches!(default_val, ScalarValue::Null) {
        return synthesize_all_null_column(spec, num_rows);
    }
    let vals = vec![default_val; num_rows];
    build_sparse_patch_column(spec, &vals)
}

/// Converts a `DecodedColumn` directly into a writer `ColumnInput` (zero payload copy!).
pub fn decoded_column_to_input(
    col: DecodedColumn,
    column_id: u32,
    name: String,
    mut codec_id: u8,
    mut codec_param: u8,
    align_4k: bool,
) -> Ldv2Result<ColumnInput> {
    let validity_bm = col.validity.as_deref().map(pack_u8_to_bitmap);

    // Sanitize CODEC_BITPACK if column became nullable or is not integer/timestamp (check elem_dtype_id for FIXED_TENSOR).
    if codec_id == CODEC_BITPACK {
        let valid_bp_type = is_integer_or_timestamp(col.logical_type_id)
            || (col.logical_type_id == TYPE_FIXED_TENSOR
                && is_integer_or_timestamp(col.elem_dtype_id));
        if validity_bm.is_some() || !valid_bp_type {
            codec_id = CODEC_NONE;
            codec_param = 0;
        } else {
            // Reset fixed bit-width parameter so writer auto-recomputes bitwidth for updated data!
            codec_param = 0;
        }
    }

    let payload = match col.values {
        DecodedValues::Fixed { shape, data, .. } => {
            if col.logical_type_id == TYPE_FIXED_TENSOR {
                ColumnPayload::FixedTensor {
                    elem_dtype_id: col.elem_dtype_id,
                    shape,
                    data,
                }
            } else {
                ColumnPayload::Scalar {
                    logical_type_id: col.logical_type_id,
                    data,
                }
            }
        }
        DecodedValues::VarLen {
            is_utf8,
            offsets,
            data,
        } => ColumnPayload::VarLen {
            is_utf8,
            offsets,
            data,
        },
        DecodedValues::ListVarLen {
            elem_dtype_id,
            list_depth,
            offset_levels,
            data,
        } => ColumnPayload::ListVarLen {
            elem_dtype_id,
            list_depth,
            offset_levels,
            data,
        },
        DecodedValues::VarTensor {
            elem_dtype_id,
            shape_dims,
            row_offsets,
            row_shapes,
            data,
        } => ColumnPayload::VarTensor {
            elem_dtype_id,
            shape_dims,
            row_offsets,
            row_shapes,
            data,
        },
        DecodedValues::BlobRef(rows) => ColumnPayload::BlobRef { rows },
        DecodedValues::VideoSegment(rows) => ColumnPayload::VideoSegment { rows },
        DecodedValues::TemporalArray {
            clip_offsets,
            frame_offsets,
            data,
        } => ColumnPayload::TemporalArray {
            clip_offsets,
            frame_offsets,
            data,
        },
        DecodedValues::ArrowPassthrough(frames) => ColumnPayload::ArrowPassthrough { frames },
    };

    let _ = is_sub_byte_dtype;
    Ok(ColumnInput {
        column_id,
        name,
        payload,
        validity: validity_bm,
        codec_id,
        codec_param,
        force_standalone: false,
        explicit_group_id: None,
        align_4k,
    })
}
