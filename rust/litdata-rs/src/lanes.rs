//! Component #2B: O(1) Cycle-Walking 4-Round Balanced Feistel Permutation
//!
//! Provides exact bit-for-bit parity with `litdata.streaming.elastic.feistel_permute`
//! (SplitMix64 round function, even bit-width domain `[0, 2^(2*half))`, cycle-walking
//! onto `[0, n)`), plus GIL-free Rayon-parallel batch/range permutation.

use rayon::prelude::*;

const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
const MIX_MUL_1: u64 = 0xbf58_476d_1ce4_e5b9;
const MIX_MUL_2: u64 = 0x94d0_49bb_1331_11eb;
const PARALLEL_THRESHOLD: usize = 16_384;

#[inline(always)]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(GOLDEN_GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(MIX_MUL_1);
    z = (z ^ (z >> 27)).wrapping_mul(MIX_MUL_2);
    z ^ (z >> 31)
}

#[derive(Clone, Copy)]
struct FeistelParams {
    n: u64,
    half: u32,
    mask: u64,
    round_keys: [u64; 4],
}

impl FeistelParams {
    #[inline]
    fn new(n: u64, seed: u64) -> Result<Self, String> {
        if n == 0 {
            return Err("n must be > 0".to_string());
        }
        if n == 1 {
            return Ok(Self {
                n: 1,
                half: 1,
                mask: 1,
                round_keys: [0; 4],
            });
        }
        // Smallest even bit-width >= 2 such that 2^bits >= n (bits in 2..=64).
        let raw_bits = 64 - (n - 1).leading_zeros();
        let bits = ((raw_bits + 1) & !1).max(2);
        let half = bits / 2; // 1..=32, so u64::MAX >> (64 - half) never shifts by 64.
        let mask = u64::MAX >> (64 - half);
        let round_keys = [
            splitmix64(seed ^ 0u64.wrapping_mul(GOLDEN_GAMMA)),
            splitmix64(seed ^ 1u64.wrapping_mul(GOLDEN_GAMMA)),
            splitmix64(seed ^ 2u64.wrapping_mul(GOLDEN_GAMMA)),
            splitmix64(seed ^ 3u64.wrapping_mul(GOLDEN_GAMMA)),
        ];
        Ok(Self {
            n,
            half,
            mask,
            round_keys,
        })
    }

    #[inline(always)]
    fn forward(&self, mut x: u64) -> u64 {
        if self.n == 1 {
            return 0;
        }
        let half = self.half;
        let mask = self.mask;
        let rk = self.round_keys;
        loop {
            let mut l = (x >> half) & mask;
            let mut r = x & mask;
            for key in rk {
                let f = splitmix64(r ^ key) & mask;
                let next_l = r;
                let next_r = l ^ f;
                l = next_l;
                r = next_r;
            }
            x = (l << half) | r;
            if x < self.n {
                return x;
            }
        }
    }

    #[inline(always)]
    fn inverse(&self, mut x: u64) -> u64 {
        if self.n == 1 {
            return 0;
        }
        let half = self.half;
        let mask = self.mask;
        let rk = self.round_keys;
        loop {
            let mut l = (x >> half) & mask;
            let mut r = x & mask;
            for key in rk.into_iter().rev() {
                let old_r = l;
                let f = splitmix64(old_r ^ key) & mask;
                let old_l = r ^ f;
                l = old_l;
                r = old_r;
            }
            x = (l << half) | r;
            if x < self.n {
                return x;
            }
        }
    }
}

/// Permute a single index in `[0, n)` deterministically using a 4-round balanced Feistel cipher.
pub fn feistel_permute_u64(idx: u64, n: u64, seed: u64) -> Result<u64, String> {
    if n == 0 {
        return Err("n must be > 0".to_string());
    }
    if idx >= n {
        return Err(format!("idx {idx} out of bounds for n={n}"));
    }
    let params = FeistelParams::new(n, seed)?;
    Ok(params.forward(idx))
}

/// Exact inverse of `feistel_permute_u64`.
pub fn feistel_permute_inverse_u64(val: u64, n: u64, seed: u64) -> Result<u64, String> {
    if n == 0 {
        return Err("n must be > 0".to_string());
    }
    if val >= n {
        return Err(format!("val {val} out of bounds for n={n}"));
    }
    let params = FeistelParams::new(n, seed)?;
    Ok(params.inverse(val))
}

fn validate_i64_indices(indices: &[i64], n: u64) -> Result<(), String> {
    let n_i64 = i64::try_from(n).map_err(|_| "n exceeds i64::MAX for int64 buffer".to_string())?;
    for &v in indices {
        if v < 0 || v >= n_i64 {
            return Err(format!("index {v} out of range [0, {n})"));
        }
    }
    Ok(())
}

/// Permute a slice of `i64` indices into a disjoint output `i64` slice (parallelized via Rayon).
///
/// Validates all indices before writing any output element so errors never partially mutate `out`.
pub fn feistel_permute_i64_slice(
    indices: &[i64],
    out: &mut [i64],
    n: u64,
    seed: u64,
    inverse: bool,
) -> Result<(), String> {
    if indices.len() != out.len() {
        return Err(format!(
            "output length {} does not match input length {}",
            out.len(),
            indices.len()
        ));
    }
    let params = FeistelParams::new(n, seed)?;
    validate_i64_indices(indices, n)?;

    if indices.len() >= PARALLEL_THRESHOLD {
        indices
            .par_iter()
            .zip(out.par_iter_mut())
            .for_each(|(&src, dst)| {
                let res = if inverse {
                    params.inverse(src as u64)
                } else {
                    params.forward(src as u64)
                };
                *dst = res as i64;
            });
    } else {
        for (&src, dst) in indices.iter().zip(out.iter_mut()) {
            let res = if inverse {
                params.inverse(src as u64)
            } else {
                params.forward(src as u64)
            };
            *dst = res as i64;
        }
    }
    Ok(())
}

/// Permute an `i64` slice in-place with zero intermediate allocations (aliasing-safe).
///
/// Validates all indices before mutating any element.
pub fn feistel_permute_i64_inplace(
    buf: &mut [i64],
    n: u64,
    seed: u64,
    inverse: bool,
) -> Result<(), String> {
    let params = FeistelParams::new(n, seed)?;
    validate_i64_indices(buf, n)?;

    if buf.len() >= PARALLEL_THRESHOLD {
        buf.par_iter_mut().for_each(|elem| {
            let res = if inverse {
                params.inverse(*elem as u64)
            } else {
                params.forward(*elem as u64)
            };
            *elem = res as i64;
        });
    } else {
        for elem in buf.iter_mut() {
            let res = if inverse {
                params.inverse(*elem as u64)
            } else {
                params.forward(*elem as u64)
            };
            *elem = res as i64;
        }
    }
    Ok(())
}

/// Permute the contiguous range `[start, start + out.len())` directly into `out`.
pub fn feistel_permute_range_i64(
    start: u64,
    out: &mut [i64],
    n: u64,
    seed: u64,
    inverse: bool,
) -> Result<(), String> {
    if n == 0 {
        return Err("n must be > 0".to_string());
    }
    if n > i64::MAX as u64 {
        return Err("n exceeds i64::MAX for int64 buffer".to_string());
    }
    let count = out.len() as u64;
    if count == 0 {
        if start > n {
            return Err(format!("start {start} exceeds n={n}"));
        }
        return Ok(());
    }
    let end = start
        .checked_add(count)
        .ok_or_else(|| "start + count overflows u64".to_string())?;
    if end > n {
        return Err(format!("range [{start}, {end}) exceeds n={n}"));
    }
    let params = FeistelParams::new(n, seed)?;

    if out.len() >= PARALLEL_THRESHOLD {
        out.par_iter_mut().enumerate().for_each(|(i, dst)| {
            let idx = start + i as u64;
            let res = if inverse {
                params.inverse(idx)
            } else {
                params.forward(idx)
            };
            *dst = res as i64;
        });
    } else {
        for (i, dst) in out.iter_mut().enumerate() {
            let idx = start + i as u64;
            let res = if inverse {
                params.inverse(idx)
            } else {
                params.forward(idx)
            };
            *dst = res as i64;
        }
    }
    Ok(())
}

// ============================================================================
// Python bindings
// ============================================================================
#[cfg(feature = "python")]
pub mod py_bindings {
    use super::*;
    use crate::pybuf::{ranges_overlap, ReadOnlyPyBuf, WritablePyBuf};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyByteArray;

    #[pyfunction]
    #[pyo3(signature = (idx, n, seed))]
    pub fn feistel_permute(idx: u64, n: u64, seed: u64) -> PyResult<u64> {
        feistel_permute_u64(idx, n, seed).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (val, n, seed))]
    pub fn feistel_permute_inverse(val: u64, n: u64, seed: u64) -> PyResult<u64> {
        feistel_permute_inverse_u64(val, n, seed).map_err(PyValueError::new_err)
    }

    /// Vectorized GIL-free Feistel permutation of a native `int64` buffer (e.g. `np.ndarray[int64]`).
    ///
    /// If `out` is provided, writes `int64` results directly into `out` (supporting in-place
    /// `out is indices` safely with zero aliasing UB) and returns `None`.
    /// Otherwise returns a freshly allocated `bytearray` of `len(indices) * 8` bytes (native `int64`).
    #[pyfunction]
    #[pyo3(signature = (indices, n, seed, out=None, inverse=false))]
    pub fn feistel_permute_batch<'py>(
        py: Python<'py>,
        indices: &Bound<'py, PyAny>,
        n: u64,
        seed: u64,
        out: Option<&Bound<'py, PyAny>>,
        inverse: bool,
    ) -> PyResult<Option<Bound<'py, PyByteArray>>> {
        let in_buf = ReadOnlyPyBuf::acquire(indices)?;
        if !in_buf.is_native_i64_or_bytes() || !in_buf.len_bytes().is_multiple_of(8) {
            return Err(PyValueError::new_err(
                "indices must be a contiguous native int64 (or 8-byte-aligned byte) buffer",
            ));
        }
        let count = in_buf.len_bytes() / 8;
        let in_slice = in_buf.as_send_slice();

        if let Some(out_obj) = out {
            let out_buf = WritablePyBuf::acquire(out_obj)?;
            if !out_buf.is_native_i64_or_bytes() {
                return Err(PyValueError::new_err(
                    "out must be a writable contiguous native int64 (or byte) buffer",
                ));
            }
            if out_buf.len_bytes() != in_buf.len_bytes() {
                return Err(PyValueError::new_err(format!(
                    "out buffer length ({} bytes) must match indices length ({} bytes)",
                    out_buf.len_bytes(),
                    in_buf.len_bytes()
                )));
            }
            let out_slice = out_buf.as_send_slice();
            let res = py.detach(move || {
                if count == 0 {
                    let _ = FeistelParams::new(n, seed)?;
                    let _ = i64::try_from(n)
                        .map_err(|_| "n exceeds i64::MAX for int64 buffer".to_string())?;
                    return Ok(());
                }

                let in_aligned =
                    (in_slice.ptr as usize).is_multiple_of(std::mem::align_of::<i64>());
                let out_aligned =
                    (out_slice.ptr as usize).is_multiple_of(std::mem::align_of::<i64>());
                let overlaps =
                    ranges_overlap(in_slice.ptr, in_slice.len, out_slice.ptr, out_slice.len);

                if !overlaps && in_aligned && out_aligned {
                    // Fast path: disjoint, aligned buffers -> zero allocations, zero aliasing.
                    let typed_in =
                        unsafe { std::slice::from_raw_parts(in_slice.ptr as *const i64, count) };
                    let typed_out =
                        unsafe { std::slice::from_raw_parts_mut(out_slice.ptr as *mut i64, count) };
                    return feistel_permute_i64_slice(typed_in, typed_out, n, seed, inverse);
                }

                if std::ptr::eq(in_slice.ptr, out_slice.ptr) && out_aligned {
                    // Exact in-place path (`out is indices`) -> single mutable borrow, zero allocations.
                    let typed_buf =
                        unsafe { std::slice::from_raw_parts_mut(out_slice.ptr as *mut i64, count) };
                    return feistel_permute_i64_inplace(typed_buf, n, seed, inverse);
                }

                // Partial overlap or unaligned buffer(s): materialize input safely before writing `out`.
                let raw_in = unsafe { in_slice.as_bytes() };
                let mut tmp_in = Vec::with_capacity(count);
                for &chunk in raw_in.as_chunks::<8>().0 {
                    tmp_in.push(i64::from_ne_bytes(chunk));
                }
                if out_aligned {
                    let typed_out =
                        unsafe { std::slice::from_raw_parts_mut(out_slice.ptr as *mut i64, count) };
                    feistel_permute_i64_slice(&tmp_in, typed_out, n, seed, inverse)
                } else {
                    let mut tmp_out = vec![0i64; count];
                    feistel_permute_i64_slice(&tmp_in, &mut tmp_out, n, seed, inverse)?;
                    let out_bytes = unsafe {
                        std::slice::from_raw_parts(tmp_out.as_ptr() as *const u8, count * 8)
                    };
                    unsafe { out_slice.write_nonoverlapping(0, out_bytes) };
                    Ok(())
                }
            });
            drop(out_buf);
            drop(in_buf);
            res.map_err(PyValueError::new_err)?;
            return Ok(None);
        }

        let res_vec = py.detach(move || -> Result<Vec<i64>, String> {
            if count == 0 {
                let _ = FeistelParams::new(n, seed)?;
                let _ = i64::try_from(n)
                    .map_err(|_| "n exceeds i64::MAX for int64 buffer".to_string())?;
                return Ok(Vec::new());
            }
            let raw_in = unsafe { in_slice.as_bytes() };
            let mut tmp_out = vec![0i64; count];
            if (raw_in.as_ptr() as usize).is_multiple_of(std::mem::align_of::<i64>()) {
                let typed_in =
                    unsafe { std::slice::from_raw_parts(raw_in.as_ptr() as *const i64, count) };
                feistel_permute_i64_slice(typed_in, &mut tmp_out, n, seed, inverse)?;
            } else {
                let mut tmp_in = Vec::with_capacity(count);
                for &chunk in raw_in.as_chunks::<8>().0 {
                    tmp_in.push(i64::from_ne_bytes(chunk));
                }
                feistel_permute_i64_slice(&tmp_in, &mut tmp_out, n, seed, inverse)?;
            }
            Ok(tmp_out)
        });
        drop(in_buf);
        let vec = res_vec.map_err(PyValueError::new_err)?;
        if vec.is_empty() {
            return Ok(Some(PyByteArray::new(py, &[])));
        }
        let raw = unsafe { std::slice::from_raw_parts(vec.as_ptr() as *const u8, vec.len() * 8) };
        let ba = PyByteArray::new(py, raw);
        Ok(Some(ba))
    }

    /// Vectorized GIL-free Feistel permutation of the contiguous range `[start, start + count)`.
    #[pyfunction]
    #[pyo3(signature = (start, count, n, seed, out=None, inverse=false))]
    pub fn feistel_permute_range<'py>(
        py: Python<'py>,
        start: u64,
        count: usize,
        n: u64,
        seed: u64,
        out: Option<&Bound<'py, PyAny>>,
        inverse: bool,
    ) -> PyResult<Option<Bound<'py, PyByteArray>>> {
        let needed = count
            .checked_mul(8)
            .ok_or_else(|| PyValueError::new_err("count * 8 overflows usize"))?;

        if let Some(out_obj) = out {
            let out_buf = WritablePyBuf::acquire(out_obj)?;
            if !out_buf.is_native_i64_or_bytes() {
                return Err(PyValueError::new_err(
                    "out must be a writable contiguous native int64 (or byte) buffer",
                ));
            }
            if out_buf.len_bytes() != needed {
                return Err(PyValueError::new_err(format!(
                    "out buffer length ({} bytes) must be count * 8 ({needed} bytes)",
                    out_buf.len_bytes()
                )));
            }
            let out_slice = out_buf.as_send_slice();
            let res = py.detach(move || {
                if count == 0 {
                    return feistel_permute_range_i64(start, &mut [], n, seed, inverse);
                }
                let raw_out = unsafe { out_slice.as_mut_bytes() };
                if (raw_out.as_ptr() as usize).is_multiple_of(std::mem::align_of::<i64>()) {
                    let typed_out = unsafe {
                        std::slice::from_raw_parts_mut(raw_out.as_mut_ptr() as *mut i64, count)
                    };
                    feistel_permute_range_i64(start, typed_out, n, seed, inverse)
                } else {
                    let mut tmp = vec![0i64; count];
                    feistel_permute_range_i64(start, &mut tmp, n, seed, inverse)?;
                    let bytes =
                        unsafe { std::slice::from_raw_parts(tmp.as_ptr() as *const u8, needed) };
                    unsafe { out_slice.write_nonoverlapping(0, bytes) };
                    Ok(())
                }
            });
            drop(out_buf);
            res.map_err(PyValueError::new_err)?;
            return Ok(None);
        }

        let vec = py
            .detach(move || -> Result<Vec<i64>, String> {
                let mut tmp = vec![0i64; count];
                feistel_permute_range_i64(start, &mut tmp, n, seed, inverse)?;
                Ok(tmp)
            })
            .map_err(PyValueError::new_err)?;
        if vec.is_empty() {
            return Ok(Some(PyByteArray::new(py, &[])));
        }
        let raw = unsafe { std::slice::from_raw_parts(vec.as_ptr() as *const u8, vec.len() * 8) };
        let ba = PyByteArray::new(py, raw);
        Ok(Some(ba))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_feistel_bijection_small_and_non_pow2() {
        for n in [
            1u64, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100, 1000, 4096, 10_000,
        ] {
            for seed in [0u64, 42, 0xdead_beef_cafe_babe] {
                let mut seen = HashSet::with_capacity(n as usize);
                for i in 0..n {
                    let p = feistel_permute_u64(i, n, seed).unwrap();
                    assert!(p < n, "out of range: {p} >= {n}");
                    assert!(
                        seen.insert(p),
                        "duplicate output {p} for n={n}, seed={seed}"
                    );
                    let inv = feistel_permute_inverse_u64(p, n, seed).unwrap();
                    assert_eq!(inv, i, "inverse mismatch for i={i}, n={n}, seed={seed}");
                }
                assert_eq!(seen.len(), n as usize);
            }
        }
    }

    #[test]
    fn test_feistel_batch_range_and_inplace_parity() {
        let n = 50_000u64;
        let seed = 1337u64;
        let indices: Vec<i64> = (0..25_000i64).collect();
        let mut batch_out = vec![0i64; indices.len()];
        let mut range_out = vec![0i64; indices.len()];
        let mut inplace = indices.clone();
        feistel_permute_i64_slice(&indices, &mut batch_out, n, seed, false).unwrap();
        feistel_permute_range_i64(0, &mut range_out, n, seed, false).unwrap();
        feistel_permute_i64_inplace(&mut inplace, n, seed, false).unwrap();
        assert_eq!(batch_out, range_out);
        assert_eq!(batch_out, inplace);

        for (i, &val) in batch_out.iter().enumerate() {
            assert_eq!(val as u64, feistel_permute_u64(i as u64, n, seed).unwrap());
        }

        let mut inv_out = vec![0i64; indices.len()];
        feistel_permute_i64_slice(&batch_out, &mut inv_out, n, seed, true).unwrap();
        feistel_permute_i64_inplace(&mut inplace, n, seed, true).unwrap();
        assert_eq!(inv_out, indices);
        assert_eq!(inplace, indices);
    }

    #[test]
    fn test_feistel_bounds_checks_and_no_partial_mutation() {
        assert!(feistel_permute_u64(0, 0, 1).is_err());
        assert!(feistel_permute_u64(5, 5, 1).is_err());
        assert!(feistel_permute_inverse_u64(10, 5, 1).is_err());

        let mut out = vec![777i64; 3];
        assert!(feistel_permute_i64_slice(&[0, -1, 2], &mut out, 10, 1, false).is_err());
        assert_eq!(
            out,
            vec![777, 777, 777],
            "out must remain untouched on error"
        );

        assert!(feistel_permute_i64_slice(&[0, 10, 2], &mut out, 10, 1, false).is_err());
        assert_eq!(out, vec![777, 777, 777]);

        let mut inplace = vec![0i64, 1, -5];
        assert!(feistel_permute_i64_inplace(&mut inplace, 10, 1, false).is_err());
        assert_eq!(inplace, vec![0, 1, -5]);

        assert!(feistel_permute_range_i64(8, &mut out, 10, 1, false).is_err());
        assert!(feistel_permute_range_i64(11, &mut [], 10, 1, false).is_err());
    }

    #[test]
    fn test_feistel_large_64bit_domain() {
        for n in [(1u64 << 62) + 12345, 1u64 << 63, u64::MAX] {
            let seed = 999_999;
            for idx in [0, 1, 42, 1u64 << 40, n - 1] {
                let p = feistel_permute_u64(idx, n, seed).unwrap();
                assert!(p < n);
                assert_eq!(feistel_permute_inverse_u64(p, n, seed).unwrap(), idx);
            }
        }
    }
}
