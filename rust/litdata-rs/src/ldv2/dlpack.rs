//! Zero-copy DLPack v0.8 (`"dltensor"`) and v1.0 (`"dltensor_versioned"`) C ABI
//! and thread-safe reference-counted aligned buffer ownership for LDV2.
//!
//! Pure Rust implementation with zero external C/C++ dependencies. All `#[repr(C)]`
//! structures and enum values match the canonical DLPack v1.0+ specification
//! (`dlpack/dlpack.h`) byte-for-byte, verified with compile-time layout assertions.
//!
//! # Memory Safety & Free-Threaded Python 3.14t (`GIL=0`)
//!
//! - `AlignedBuffer` owns a raw heap allocation (transferred zero-copy from `Vec<u8>` or
//!   64-byte aligned via `std::alloc::Layout`) and enforces mutual exclusion between
//!   Rust `&[u8]` readers (`tobytes()`, read-only DLPack views) and writable external
//!   exports (PEP 3118 `__getbuffer__` views and writable DLPack tensors) via atomic
//!   `compare_exchange_weak` transitions on a packed `AtomicUsize`.
//! - Every DLPack `manager_ctx` owns ONLY pure-Rust handles (`Arc<AlignedBuffer>` or
//!   `Backing`, plus raw `Box<[i64]>` shape/strides allocations). Its `deleter` never
//!   acquires the Python GIL and is safe to invoke from any C++/Rust/consumer thread
//!   even after all Python wrapper objects have been garbage-collected.
//! - Each `PyCapsule` destructor checks `PyCapsule_IsValid(capsule, expected_name)`:
//!   if the consumer did not consume/rename the capsule (name is still `"dltensor"` or
//!   `"dltensor_versioned"`), the destructor invokes `managed.deleter(managed)` so
//!   unconsumed capsules never leak; if the consumer renamed the capsule (e.g.
//!   `"used_dltensor"` / `"used_dltensor_versioned"`), the destructor is a no-op.

use std::alloc::{alloc, dealloc, Layout};
use std::ffi::c_void;
use std::fmt;
use std::mem::{offset_of, size_of, ManuallyDrop};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(any(feature = "python", test))]
use std::sync::Arc;

use crate::ldv2::format::{
    TYPE_BF16, TYPE_BOOL, TYPE_COMPLEX128, TYPE_COMPLEX64, TYPE_F16, TYPE_F32, TYPE_F64,
    TYPE_FP8_E4M3FN, TYPE_FP8_E4M3FNUZ, TYPE_FP8_E5M2, TYPE_FP8_E5M2FNUZ, TYPE_FP8_E8M0, TYPE_I16,
    TYPE_I32, TYPE_I64, TYPE_I8, TYPE_TIMESTAMP_NS, TYPE_TIMESTAMP_US, TYPE_U16, TYPE_U32,
    TYPE_U64, TYPE_U8,
};
#[cfg(any(feature = "python", test))]
use crate::ldv2::reader::Backing;

// ============================================================================
// DLPack v0.8 / v1.0 C ABI Definitions (`dlpack/dlpack.h`)
// ============================================================================

/// Exported DLPack versioned ABI major version (`1.0`).
pub const DLPACK_MAJOR_VERSION: u32 = 1;
/// Exported DLPack versioned ABI minor version (`1.0`).
pub const DLPACK_MINOR_VERSION: u32 = 0;

/// DLDeviceType: CPU device (`kDLCPU = 1`).
pub const K_DL_CPU: i32 = 1;

/// DLDataTypeCode enum values per canonical DLPack v1.0+ `dlpack.h`.
pub const K_DL_INT: u8 = 0;
pub const K_DL_UINT: u8 = 1;
pub const K_DL_FLOAT: u8 = 2;
pub const K_DL_OPAQUE_HANDLE: u8 = 3;
pub const K_DL_BFLOAT: u8 = 4;
pub const K_DL_COMPLEX: u8 = 5;
pub const K_DL_BOOL: u8 = 6;
pub const K_DL_FLOAT8_E3M4: u8 = 7;
pub const K_DL_FLOAT8_E4M3: u8 = 8;
pub const K_DL_FLOAT8_E4M3B11FNUZ: u8 = 9;
pub const K_DL_FLOAT8_E4M3FN: u8 = 10;
pub const K_DL_FLOAT8_E4M3FNUZ: u8 = 11;
pub const K_DL_FLOAT8_E5M2: u8 = 12;
pub const K_DL_FLOAT8_E5M2FNUZ: u8 = 13;
pub const K_DL_FLOAT8_E8M0FNU: u8 = 14;
pub const K_DL_FLOAT6_E2M3FN: u8 = 15;
pub const K_DL_FLOAT6_E3M2FN: u8 = 16;
pub const K_DL_FLOAT4_E2M1FN: u8 = 17;

/// Bitmask flags on `DLManagedTensorVersioned.flags`.
pub const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 1 << 0;
pub const DLPACK_FLAG_BITMASK_IS_COPIED: u64 = 1 << 1;

/// Cache-line alignment (64 bytes) used for newly allocated DLPack copies.
pub const DLPACK_COPY_ALIGN: usize = 64;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLPackVersion {
    pub major: u32,
    pub minor: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

#[repr(C)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

#[repr(C)]
pub struct DLManagedTensorVersioned {
    pub version: DLPackVersion,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    pub flags: u64,
    pub dl_tensor: DLTensor,
}

// Compile-time ABI layout verification against canonical `dlpack/dlpack.h`.
const _: () = {
    assert!(size_of::<DLPackVersion>() == 8);
    assert!(offset_of!(DLPackVersion, major) == 0);
    assert!(offset_of!(DLPackVersion, minor) == 4);

    assert!(size_of::<DLDevice>() == 8);
    assert!(offset_of!(DLDevice, device_type) == 0);
    assert!(offset_of!(DLDevice, device_id) == 4);

    assert!(size_of::<DLDataType>() == 4);
    assert!(offset_of!(DLDataType, code) == 0);
    assert!(offset_of!(DLDataType, bits) == 1);
    assert!(offset_of!(DLDataType, lanes) == 2);

    #[cfg(target_pointer_width = "64")]
    {
        assert!(size_of::<DLTensor>() == 48);
        assert!(offset_of!(DLTensor, data) == 0);
        assert!(offset_of!(DLTensor, device) == 8);
        assert!(offset_of!(DLTensor, ndim) == 16);
        assert!(offset_of!(DLTensor, dtype) == 20);
        assert!(offset_of!(DLTensor, shape) == 24);
        assert!(offset_of!(DLTensor, strides) == 32);
        assert!(offset_of!(DLTensor, byte_offset) == 40);

        assert!(size_of::<DLManagedTensor>() == 64);
        assert!(offset_of!(DLManagedTensor, dl_tensor) == 0);
        assert!(offset_of!(DLManagedTensor, manager_ctx) == 48);
        assert!(offset_of!(DLManagedTensor, deleter) == 56);

        assert!(size_of::<DLManagedTensorVersioned>() == 80);
        assert!(offset_of!(DLManagedTensorVersioned, version) == 0);
        assert!(offset_of!(DLManagedTensorVersioned, manager_ctx) == 8);
        assert!(offset_of!(DLManagedTensorVersioned, deleter) == 16);
        assert!(offset_of!(DLManagedTensorVersioned, flags) == 24);
        assert!(offset_of!(DLManagedTensorVersioned, dl_tensor) == 32);
    }
};

// ============================================================================
// Errors & LDV2 -> DLPack DataType Mapping
// ============================================================================

/// Error type distinguishing `ValueError` (invalid arguments/dtype/shape) from
/// `BufferError` (unsupported device, read-only legacy export, alignment, or borrow conflict).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DlpackError {
    Value(String),
    Buffer(String),
}

impl fmt::Display for DlpackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Value(m) | Self::Buffer(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for DlpackError {}

/// Map an LDV2 Contract 1 `logical_type_id` to its exact DLPack `DLDataType`.
///
/// Returns `None` for variable-length, compound, or packed sub-byte (4-bit) types
/// that cannot be directly addressed as byte-aligned DLPack tensors.
#[inline]
pub const fn ldv2_dtype_to_dlpack(dtype_id: u16) -> Option<DLDataType> {
    let (code, bits) = match dtype_id {
        TYPE_BOOL => (K_DL_BOOL, 8),
        TYPE_I8 => (K_DL_INT, 8),
        TYPE_I16 => (K_DL_INT, 16),
        TYPE_I32 => (K_DL_INT, 32),
        TYPE_I64 | TYPE_TIMESTAMP_US | TYPE_TIMESTAMP_NS => (K_DL_INT, 64),
        TYPE_U8 => (K_DL_UINT, 8),
        TYPE_U16 => (K_DL_UINT, 16),
        TYPE_U32 => (K_DL_UINT, 32),
        TYPE_U64 => (K_DL_UINT, 64),
        TYPE_F16 => (K_DL_FLOAT, 16),
        TYPE_BF16 => (K_DL_BFLOAT, 16),
        TYPE_F32 => (K_DL_FLOAT, 32),
        TYPE_F64 => (K_DL_FLOAT, 64),
        TYPE_FP8_E4M3FN => (K_DL_FLOAT8_E4M3FN, 8),
        TYPE_FP8_E5M2 => (K_DL_FLOAT8_E5M2, 8),
        TYPE_FP8_E4M3FNUZ => (K_DL_FLOAT8_E4M3FNUZ, 8),
        TYPE_FP8_E5M2FNUZ => (K_DL_FLOAT8_E5M2FNUZ, 8),
        TYPE_FP8_E8M0 => (K_DL_FLOAT8_E8M0FNU, 8),
        TYPE_COMPLEX64 => (K_DL_COMPLEX, 64),
        TYPE_COMPLEX128 => (K_DL_COMPLEX, 128),
        _ => return None,
    };
    Some(DLDataType {
        code,
        bits,
        lanes: 1,
    })
}

/// Element byte size for a DLPack-supported LDV2 `logical_type_id`.
#[inline]
pub const fn ldv2_dlpack_itemsize(dtype_id: u16) -> Option<usize> {
    match ldv2_dtype_to_dlpack(dtype_id) {
        Some(dt) => Some((dt.bits as usize) / 8),
        None => None,
    }
}

/// Natural element alignment in bytes for a DLPack-supported LDV2 `logical_type_id`.
#[inline]
pub const fn ldv2_dlpack_elem_align(dtype_id: u16) -> Option<usize> {
    match dtype_id {
        TYPE_COMPLEX64 => Some(4),
        TYPE_COMPLEX128 => Some(8),
        _ => ldv2_dlpack_itemsize(dtype_id),
    }
}

/// Validated C-contiguous tensor layout over a backing byte buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedTensorLayout {
    pub dtype_id: u16,
    pub dtype: DLDataType,
    pub itemsize: usize,
    pub elem_align: usize,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
    pub numel: usize,
    pub nbytes: usize,
    pub byte_offset: usize,
}

/// Validate `(dtype_id, shape, byte_offset)` against `buf_len` using checked arithmetic
/// and compute C-contiguous element strides.
pub fn validate_tensor_layout(
    buf_len: usize,
    dtype_id: u16,
    shape: &[i64],
    byte_offset: usize,
) -> Result<ValidatedTensorLayout, DlpackError> {
    let dtype = ldv2_dtype_to_dlpack(dtype_id).ok_or_else(|| {
        DlpackError::Value(format!(
            "unsupported LDV2 logical_type_id {dtype_id} for DLPack export"
        ))
    })?;
    if cfg!(target_endian = "big") && dtype.bits > 8 {
        return Err(DlpackError::Buffer(
            "cannot export little-endian multi-byte LDV2 buffer via DLPack on a big-endian host"
                .into(),
        ));
    }
    if i32::try_from(shape.len()).is_err() {
        return Err(DlpackError::Value("tensor rank exceeds i32::MAX".into()));
    }

    let itemsize = (dtype.bits as usize) / 8;
    let elem_align = ldv2_dlpack_elem_align(dtype_id).unwrap_or(itemsize);

    let mut numel: usize = 1;
    for &dim in shape {
        if dim < 0 {
            return Err(DlpackError::Value(format!(
                "shape dimensions must be non-negative (got {dim})"
            )));
        }
        let dim_usize = usize::try_from(dim).map_err(|_| {
            DlpackError::Value(format!("shape dimension {dim} exceeds platform usize"))
        })?;
        numel = numel
            .checked_mul(dim_usize)
            .ok_or_else(|| DlpackError::Value("shape element count overflow".into()))?;
    }

    let nbytes = numel
        .checked_mul(itemsize)
        .ok_or_else(|| DlpackError::Value("tensor byte size overflow".into()))?;
    let end = byte_offset
        .checked_add(nbytes)
        .ok_or_else(|| DlpackError::Value("byte_offset + nbytes overflow".into()))?;
    if end > buf_len {
        return Err(DlpackError::Value(format!(
            "view range [{byte_offset}..{end}) exceeds buffer length {buf_len}"
        )));
    }
    if numel > 0 && !byte_offset.is_multiple_of(elem_align) {
        return Err(DlpackError::Value(format!(
            "byte_offset {byte_offset} is not aligned to {elem_align}-byte boundary for dtype_id {dtype_id}"
        )));
    }

    // Compute C-contiguous element strides (matching PyTorch convention for 0-sized dims:
    // dim == 0 preserves the running stride so all strides stay positive and valid).
    let mut strides = vec![0i64; shape.len()];
    let mut stride: i64 = 1;
    for i in (0..shape.len()).rev() {
        strides[i] = stride;
        let dim = shape[i];
        if dim > 0 {
            stride = stride
                .checked_mul(dim)
                .ok_or_else(|| DlpackError::Value("tensor stride overflow".into()))?;
        }
    }

    Ok(ValidatedTensorLayout {
        dtype_id,
        dtype,
        itemsize,
        elem_align,
        shape: shape.to_vec(),
        strides,
        numel,
        nbytes,
        byte_offset,
    })
}

// ============================================================================
// Reference-Counted Thread-Safe AlignedBuffer
// ============================================================================

const OWNED_BUF_READER_SHIFT: u32 = usize::BITS / 2;
const OWNED_BUF_EXPORT_MASK: usize = (1usize << OWNED_BUF_READER_SHIFT) - 1;
const OWNED_BUF_READER_STEP: usize = 1usize << OWNED_BUF_READER_SHIFT;
const OWNED_BUF_READER_MASK: usize = !OWNED_BUF_EXPORT_MASK;

enum AllocKind {
    Vec { cap: usize },
    Aligned { layout: Layout },
}

/// Thread-safe heap byte buffer with raw pointer ownership (`NonNull<u8>`),
/// shared across `Ldv2OwnedBuffer`, `Ldv2DlpackView`, and active DLPack tensors via `Arc`.
///
/// Uses raw allocation ownership instead of `Box<[u8]>` so handing out writable pointers
/// to NumPy (PEP 3118) or PyTorch/NumPy/JAX (DLPack) never aliases an immutable `&[u8]`
/// reference (sound under Stacked/Tree Borrows and free-threaded Python 3.14t).
pub struct AlignedBuffer {
    ptr: NonNull<u8>,
    len: usize,
    alloc: AllocKind,
    /// Packed reader/writer borrow counter:
    /// - Upper half (`OWNED_BUF_READER_MASK`): active `&[u8]` readers (`tobytes()` and read-only DLPack views).
    /// - Lower half (`OWNED_BUF_EXPORT_MASK`): active writable external exports (PEP 3118 and writable DLPack views).
    state: AtomicUsize,
}

// SAFETY: `AlignedBuffer` owns its heap allocation exclusively (freed only when the last `Arc`
// drops after all Python objects and DLPack `deleter`s finish). Readers and writable exports
// synchronize through atomic `compare_exchange_weak` transitions on `state`.
#[allow(unsafe_code)]
unsafe impl Send for AlignedBuffer {}
#[allow(unsafe_code)]
unsafe impl Sync for AlignedBuffer {}

/// RAII guard for a scoped immutable `&[u8]` borrow (e.g. `tobytes()`).
pub struct AlignedBufferReaderGuard<'a> {
    buf: &'a AlignedBuffer,
}

impl AlignedBufferReaderGuard<'_> {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: While this guard is alive, `(state & OWNED_BUF_EXPORT_MASK) == 0` and any
        // concurrent writable export is blocked; `ptr..ptr+len` is valid initialized memory.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts(self.buf.ptr.as_ptr(), self.buf.len)
        }
    }
}

impl Drop for AlignedBufferReaderGuard<'_> {
    fn drop(&mut self) {
        self.buf.release_reader_raw();
    }
}

impl AlignedBuffer {
    /// Create an empty buffer without allocating.
    #[inline]
    pub fn empty() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            alloc: AllocKind::Vec { cap: 0 },
            state: AtomicUsize::new(0),
        }
    }

    /// Take zero-copy ownership of an existing `Vec<u8>`.
    pub fn from_vec(v: Vec<u8>) -> Self {
        let mut md = ManuallyDrop::new(v);
        let len = md.len();
        let cap = md.capacity();
        let ptr = if cap == 0 {
            NonNull::dangling()
        } else {
            NonNull::new(md.as_mut_ptr()).expect("non-empty Vec pointer must be non-null")
        };
        Self {
            ptr,
            len,
            alloc: AllocKind::Vec { cap },
            state: AtomicUsize::new(0),
        }
    }

    /// Take ownership of `v` zero-copy when its data pointer already satisfies `min_align`,
    /// otherwise copy into a fresh 64-byte aligned buffer for strict DLPack alignment.
    pub fn from_vec_aligned(v: Vec<u8>, min_align: usize) -> Result<Self, DlpackError> {
        let align = min_align.max(1);
        if v.is_empty() || (v.as_ptr() as usize).is_multiple_of(align) {
            Ok(Self::from_vec(v))
        } else {
            Self::from_slice_aligned(&v)
        }
    }

    /// Allocate a fresh 64-byte aligned buffer initialized from `src`.
    pub fn from_slice_aligned(src: &[u8]) -> Result<Self, DlpackError> {
        if src.is_empty() {
            return Ok(Self::empty());
        }
        let layout = Layout::from_size_align(src.len(), DLPACK_COPY_ALIGN).map_err(|_| {
            DlpackError::Value("requested DLPack copy size exceeds layout limits".into())
        })?;
        // SAFETY: `layout.size() == src.len() > 0` and `DLPACK_COPY_ALIGN` is a valid power of two.
        #[allow(unsafe_code)]
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(DlpackError::Buffer(
                "out of memory allocating aligned DLPack copy".into(),
            ));
        };
        // SAFETY: `ptr` is freshly allocated for `src.len()` bytes and non-overlapping with `src`.
        #[allow(unsafe_code)]
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), ptr.as_ptr(), src.len());
        }
        Ok(Self {
            ptr,
            len: src.len(),
            alloc: AllocKind::Aligned { layout },
            state: AtomicUsize::new(0),
        })
    }

    /// Copy `offset..offset+len` into a fresh 64-byte aligned buffer under an immutable
    /// reader borrow, rejecting concurrent copies while writable buffer views are live.
    pub fn copy_range_aligned(&self, offset: usize, len: usize) -> Result<Self, DlpackError> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| DlpackError::Value("copy range overflow".into()))?;
        if end > self.len {
            return Err(DlpackError::Value(format!(
                "copy range [{offset}..{end}) exceeds buffer length {}",
                self.len
            )));
        }
        if len == 0 {
            return Ok(Self::empty());
        }
        let guard = self.acquire_reader()?;
        Self::from_slice_aligned(&guard.as_slice()[offset..end])
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn active_writable_exports(&self) -> usize {
        self.state.load(Ordering::Acquire) & OWNED_BUF_EXPORT_MASK
    }

    #[inline]
    pub fn active_readers(&self) -> usize {
        self.state.load(Ordering::Acquire) >> OWNED_BUF_READER_SHIFT
    }

    /// Acquire a raw immutable reader count (paired with `release_reader_raw`).
    pub fn acquire_reader_raw(&self) -> Result<(), DlpackError> {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if (cur & OWNED_BUF_EXPORT_MASK) != 0 {
                return Err(DlpackError::Buffer(
                    "cannot read or freeze buffer while writable buffer views are exported".into(),
                ));
            }
            let Some(next) = cur.checked_add(OWNED_BUF_READER_STEP) else {
                return Err(DlpackError::Buffer("buffer reader count overflow".into()));
            };
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Ok(()),
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    pub fn release_reader_raw(&self) {
        let mut cur = self.state.load(Ordering::Acquire);
        while (cur & OWNED_BUF_READER_MASK) != 0 {
            match self.state.compare_exchange_weak(
                cur,
                cur - OWNED_BUF_READER_STEP,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Acquire a scoped immutable `&[u8]` reader guard (used by `tobytes()`).
    pub fn acquire_reader(&self) -> Result<AlignedBufferReaderGuard<'_>, DlpackError> {
        self.acquire_reader_raw()?;
        Ok(AlignedBufferReaderGuard { buf: self })
    }

    /// Acquire one writable external export count (PEP 3118 or writable DLPack export).
    pub fn acquire_writable_export(&self) -> Result<(), DlpackError> {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if (cur & OWNED_BUF_READER_MASK) != 0 {
                return Err(DlpackError::Buffer(
                    "cannot export writable buffer view while read-only views or tobytes() are active"
                        .into(),
                ));
            }
            if (cur & OWNED_BUF_EXPORT_MASK) == OWNED_BUF_EXPORT_MASK {
                return Err(DlpackError::Buffer(
                    "writable buffer view export count overflow".into(),
                ));
            }
            match self.state.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(()),
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    pub fn release_writable_export(&self) {
        let mut cur = self.state.load(Ordering::Acquire);
        while (cur & OWNED_BUF_EXPORT_MASK) > 0 {
            match self.state.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        match self.alloc {
            AllocKind::Vec { cap } => {
                if cap > 0 {
                    // SAFETY: `(ptr, len, cap)` came from `ManuallyDrop::new(Vec<u8>)` in `from_vec`,
                    // and `Drop` runs only when the final `Arc` reference drops (all views released).
                    #[allow(unsafe_code)]
                    unsafe {
                        drop(Vec::from_raw_parts(self.ptr.as_ptr(), self.len, cap));
                    }
                }
            }
            AllocKind::Aligned { layout } => {
                // SAFETY: `ptr` was allocated with `std::alloc::alloc(layout)` in `from_slice_aligned`
                // or `copy_range_aligned`, and `Drop` runs only after the last `Arc` drops.
                #[allow(unsafe_code)]
                unsafe {
                    dealloc(self.ptr.as_ptr(), layout);
                }
            }
        }
    }
}

// ============================================================================
// Pure-Rust DLPack Backing & Manager Context (100% GIL-Free Drop)
// ============================================================================

/// Shared handle to either a writable `AlignedBuffer` or an immutable `Backing` slice.
#[cfg(any(feature = "python", test))]
#[derive(Clone)]
pub(crate) enum DlpackSource {
    Owned(Arc<AlignedBuffer>),
    ReadOnlySlice {
        backing: Backing,
        offset: usize,
        len: usize,
    },
}

#[cfg(any(feature = "python", test))]
impl DlpackSource {
    #[cfg(feature = "python")]
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(buf) => buf.len(),
            Self::ReadOnlySlice { len, .. } => *len,
        }
    }

    #[inline]
    pub fn is_inherently_readonly(&self) -> bool {
        matches!(self, Self::ReadOnlySlice { .. })
    }
}

/// Active DLPack backing owned inside `DlpackManagerCtx`; releasing it decrements any
/// borrow counters and drops the underlying `Arc` without touching Python or the GIL.
#[cfg(any(feature = "python", test))]
enum ActiveDlpackBacking {
    OwnedWritable(Arc<AlignedBuffer>),
    OwnedReadOnly(Arc<AlignedBuffer>),
    /// Held solely for RAII drop of the copied `Arc<AlignedBuffer>`.
    CopiedOwned {
        _buf: Arc<AlignedBuffer>,
    },
    /// Held solely for RAII drop of the immutable `Backing` (`Arc<Mmap>` / `Bytes`).
    ReadOnlyBacking {
        _backing: Backing,
    },
}

#[cfg(any(feature = "python", test))]
impl Drop for ActiveDlpackBacking {
    fn drop(&mut self) {
        match self {
            Self::OwnedWritable(buf) => buf.release_writable_export(),
            Self::OwnedReadOnly(buf) => buf.release_reader_raw(),
            Self::CopiedOwned { .. } | Self::ReadOnlyBacking { .. } => {}
        }
    }
}

/// Heap-allocated context pointed to by `DLManagedTensor.manager_ctx` and
/// `DLManagedTensorVersioned.manager_ctx`.
///
/// Shape and strides are stored as raw `Box::into_raw` pointers so moving them into
/// `DlpackManagerCtx` never retags or invalidates `DLTensor.{shape, strides}` under
/// Stacked/Tree Borrows.
#[cfg(any(feature = "python", test))]
struct DlpackManagerCtx {
    _backing: ActiveDlpackBacking,
    shape_raw: Option<NonNull<[i64]>>,
    strides_raw: Option<NonNull<[i64]>>,
}

#[cfg(any(feature = "python", test))]
impl Drop for DlpackManagerCtx {
    fn drop(&mut self) {
        if let Some(p) = self.shape_raw.take() {
            // SAFETY: `p` came from `Box::into_raw(shape.into_boxed_slice())` in `prepare_dl_tensor`.
            #[allow(unsafe_code)]
            unsafe {
                drop(Box::from_raw(p.as_ptr()));
            }
        }
        if let Some(p) = self.strides_raw.take() {
            // SAFETY: `p` came from `Box::into_raw(strides.into_boxed_slice())` in `prepare_dl_tensor`.
            #[allow(unsafe_code)]
            unsafe {
                drop(Box::from_raw(p.as_ptr()));
            }
        }
    }
}

/// Export options matching `__dlpack__(*, stream=None, max_version=None, dl_device=None, copy=None)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DlpackExportOpts {
    pub max_version: Option<(u32, u32)>,
    pub dl_device: Option<(i32, i32)>,
    pub copy: Option<bool>,
}

/// Exported pure-Rust DLPack managed tensor (either legacy v0.8 or versioned v1.0).
pub enum ExportedDlpack {
    V08(*mut DLManagedTensor),
    V10(*mut DLManagedTensorVersioned),
}

/// Validate `dl_device` and `max_version`, prepare the `DLTensor` and `DlpackManagerCtx`,
/// and construct either a v0.8 `*mut DLManagedTensor` or v1.0 `*mut DLManagedTensorVersioned`.
///
/// Caller assumes ownership of the returned raw pointer and MUST ensure its `deleter` is
/// invoked exactly once (either directly or via a `PyCapsule` consumer/destructor).
#[cfg(any(feature = "python", test))]
pub(crate) fn export_dlpack_raw(
    source: &DlpackSource,
    layout: &ValidatedTensorLayout,
    readonly: bool,
    opts: DlpackExportOpts,
) -> Result<ExportedDlpack, DlpackError> {
    if let Some((dev_type, dev_id)) = opts.dl_device {
        if dev_type != K_DL_CPU || dev_id != 0 {
            return Err(DlpackError::Buffer(format!(
                "unsupported DLPack device requested: ({dev_type}, {dev_id}); only CPU (1, 0) is supported"
            )));
        }
    }

    let versioned = matches!(opts.max_version, Some((major, _)) if major >= 1);
    let do_copy = opts.copy == Some(true);
    let effective_readonly = readonly || source.is_inherently_readonly();

    if !do_copy && effective_readonly && !versioned {
        return Err(DlpackError::Buffer(
            "cannot export read-only buffer via legacy DLPack v0.8 (pass max_version=(1, 0) or copy=True)"
                .into(),
        ));
    }

    let (active_backing, data_ptr, byte_offset, flags): (
        ActiveDlpackBacking,
        *mut c_void,
        u64,
        u64,
    ) = if do_copy {
        let copied = match source {
            DlpackSource::Owned(buf) => {
                Arc::new(buf.copy_range_aligned(layout.byte_offset, layout.nbytes)?)
            }
            DlpackSource::ReadOnlySlice {
                backing,
                offset,
                len,
            } => {
                let slice_end = layout
                    .byte_offset
                    .checked_add(layout.nbytes)
                    .ok_or_else(|| DlpackError::Value("copy range overflow".into()))?;
                if slice_end > *len {
                    return Err(DlpackError::Value(format!(
                        "view range [{}..{slice_end}) exceeds slice length {len}",
                        layout.byte_offset
                    )));
                }
                let start = offset
                    .checked_add(layout.byte_offset)
                    .ok_or_else(|| DlpackError::Value("slice offset overflow".into()))?;
                let end = start
                    .checked_add(layout.nbytes)
                    .ok_or_else(|| DlpackError::Value("backing slice end overflow".into()))?;
                let full = backing.as_slice();
                let src_slice = full
                    .get(start..end)
                    .ok_or_else(|| DlpackError::Value("backing slice out of bounds".into()))?;
                Arc::new(AlignedBuffer::from_slice_aligned(src_slice)?)
            }
        };
        let ptr = if layout.numel == 0 {
            ptr::null_mut()
        } else {
            copied.as_mut_ptr() as *mut c_void
        };
        (
            ActiveDlpackBacking::CopiedOwned { _buf: copied },
            ptr,
            0,
            DLPACK_FLAG_BITMASK_IS_COPIED,
        )
    } else {
        match source {
            DlpackSource::Owned(buf) => {
                let base_ptr = buf.as_mut_ptr();
                if layout.numel > 0 {
                    let effective_addr = (base_ptr as usize)
                        .checked_add(layout.byte_offset)
                        .ok_or_else(|| DlpackError::Buffer("pointer address overflow".into()))?;
                    if !effective_addr.is_multiple_of(layout.elem_align) {
                        return Err(DlpackError::Buffer(format!(
                            "buffer address 0x{effective_addr:x} is not aligned to {}-byte boundary for dtype_id {}",
                            layout.elem_align, layout.dtype_id
                        )));
                    }
                }
                let (backing_handle, fl) = if effective_readonly {
                    buf.acquire_reader_raw()?;
                    (
                        ActiveDlpackBacking::OwnedReadOnly(Arc::clone(buf)),
                        DLPACK_FLAG_BITMASK_READ_ONLY,
                    )
                } else {
                    buf.acquire_writable_export()?;
                    (ActiveDlpackBacking::OwnedWritable(Arc::clone(buf)), 0)
                };
                let (ptr, off) = if layout.numel == 0 {
                    (ptr::null_mut(), 0)
                } else {
                    // Fold CPU byte_offset directly into `data` with `byte_offset = 0` so consumers
                    // that require `byte_offset == 0` (e.g. PyTorch 0-D scalar import) work seamlessly.
                    // SAFETY: `layout.byte_offset + layout.nbytes <= buf.len()` was validated above.
                    #[allow(unsafe_code)]
                    let elem_ptr = unsafe { base_ptr.add(layout.byte_offset) };
                    (elem_ptr as *mut c_void, 0)
                };
                (backing_handle, ptr, off, fl)
            }
            DlpackSource::ReadOnlySlice {
                backing,
                offset,
                len,
            } => {
                let slice_end = layout
                    .byte_offset
                    .checked_add(layout.nbytes)
                    .ok_or_else(|| DlpackError::Value("slice range overflow".into()))?;
                if slice_end > *len {
                    return Err(DlpackError::Value(format!(
                        "view range [{}..{slice_end}) exceeds slice length {len}",
                        layout.byte_offset
                    )));
                }
                let total_offset = offset
                    .checked_add(layout.byte_offset)
                    .ok_or_else(|| DlpackError::Value("slice offset overflow".into()))?;
                let full = backing.as_slice();
                if total_offset
                    .checked_add(layout.nbytes)
                    .is_none_or(|e| e > full.len())
                {
                    return Err(DlpackError::Value("backing slice out of bounds".into()));
                }
                let base_ptr = full.as_ptr();
                if layout.numel > 0 {
                    let effective_addr = (base_ptr as usize)
                        .checked_add(total_offset)
                        .ok_or_else(|| DlpackError::Buffer("pointer address overflow".into()))?;
                    if !effective_addr.is_multiple_of(layout.elem_align) {
                        return Err(DlpackError::Buffer(format!(
                            "read-only buffer address 0x{effective_addr:x} is not aligned to {}-byte boundary for dtype_id {}",
                            layout.elem_align, layout.dtype_id
                        )));
                    }
                }
                let (ptr, off) = if layout.numel == 0 {
                    (ptr::null_mut(), 0)
                } else {
                    // SAFETY: `total_offset + layout.nbytes <= full.len()` was validated above.
                    #[allow(unsafe_code)]
                    let elem_ptr = unsafe { base_ptr.add(total_offset) };
                    (elem_ptr as *mut c_void, 0)
                };
                (
                    ActiveDlpackBacking::ReadOnlyBacking {
                        _backing: backing.clone(),
                    },
                    ptr,
                    off,
                    DLPACK_FLAG_BITMASK_READ_ONLY,
                )
            }
        }
    };

    let ndim = layout.shape.len() as i32;
    let (shape_raw, strides_raw, shape_ptr, strides_ptr) = if layout.shape.is_empty() {
        (None, None, ptr::null_mut(), ptr::null_mut())
    } else {
        let s_raw = Box::into_raw(layout.shape.clone().into_boxed_slice());
        let st_raw = Box::into_raw(layout.strides.clone().into_boxed_slice());
        let s_nn = NonNull::new(s_raw).expect("non-empty Box<[i64]> must be non-null");
        let st_nn = NonNull::new(st_raw).expect("non-empty Box<[i64]> must be non-null");
        (
            Some(s_nn),
            Some(st_nn),
            s_raw as *mut i64,
            st_raw as *mut i64,
        )
    };

    let ctx_ptr = Box::into_raw(Box::new(DlpackManagerCtx {
        _backing: active_backing,
        shape_raw,
        strides_raw,
    })) as *mut c_void;

    let dl_tensor = DLTensor {
        data: data_ptr,
        device: DLDevice {
            device_type: K_DL_CPU,
            device_id: 0,
        },
        ndim,
        dtype: layout.dtype,
        shape: shape_ptr,
        strides: strides_ptr,
        byte_offset,
    };

    if versioned {
        let managed = Box::into_raw(Box::new(DLManagedTensorVersioned {
            version: DLPackVersion {
                major: DLPACK_MAJOR_VERSION,
                minor: DLPACK_MINOR_VERSION,
            },
            manager_ctx: ctx_ptr,
            deleter: Some(dlpack_deleter_v10),
            flags,
            dl_tensor,
        }));
        Ok(ExportedDlpack::V10(managed))
    } else {
        let managed = Box::into_raw(Box::new(DLManagedTensor {
            dl_tensor,
            manager_ctx: ctx_ptr,
            deleter: Some(dlpack_deleter_v08),
        }));
        Ok(ExportedDlpack::V08(managed))
    }
}

/// GIL-free DLPack v0.8 deleter callable from any C++/Rust/consumer thread.
///
/// # Safety
///
/// `managed` must either be null or a pointer previously returned by `export_dlpack_raw`
/// (as `ExportedDlpack::V08`) that has not yet been freed. After this call returns,
/// `managed` and all pointers inside `managed.dl_tensor` are invalid.
#[cfg(any(feature = "python", test))]
#[allow(unsafe_code)]
pub unsafe extern "C" fn dlpack_deleter_v08(managed: *mut DLManagedTensor) {
    if managed.is_null() {
        return;
    }
    // SAFETY: `managed` and `manager_ctx` were created with `Box::into_raw` in `export_dlpack_raw`.
    let boxed = Box::from_raw(managed);
    if !boxed.manager_ctx.is_null() {
        drop(Box::from_raw(boxed.manager_ctx as *mut DlpackManagerCtx));
    }
    drop(boxed);
}

/// GIL-free DLPack v1.0 deleter callable from any C++/Rust/consumer thread.
///
/// # Safety
///
/// `managed` must either be null or a pointer previously returned by `export_dlpack_raw`
/// (as `ExportedDlpack::V10`) that has not yet been freed. After this call returns,
/// `managed` and all pointers inside `managed.dl_tensor` are invalid.
#[cfg(any(feature = "python", test))]
#[allow(unsafe_code)]
pub unsafe extern "C" fn dlpack_deleter_v10(managed: *mut DLManagedTensorVersioned) {
    if managed.is_null() {
        return;
    }
    // SAFETY: `managed` and `manager_ctx` were created with `Box::into_raw` in `export_dlpack_raw`.
    let boxed = Box::from_raw(managed);
    if !boxed.manager_ctx.is_null() {
        drop(Box::from_raw(boxed.manager_ctx as *mut DlpackManagerCtx));
    }
    drop(boxed);
}

// ============================================================================
// PyO3 PyCapsule & Python Binding Glue (`#[cfg(feature = "python")]`)
// ============================================================================

#[cfg(feature = "python")]
pub mod py {
    use std::ffi::{c_void, CStr};

    use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::PyTuple;

    use super::{
        dlpack_deleter_v08, dlpack_deleter_v10, export_dlpack_raw, validate_tensor_layout,
        DLManagedTensor, DLManagedTensorVersioned, DlpackError, DlpackExportOpts, DlpackSource,
        ExportedDlpack, ValidatedTensorLayout, K_DL_CPU,
    };

    const DLTENSOR_NAME: &CStr = c"dltensor";
    const DLTENSOR_VERSIONED_NAME: &CStr = c"dltensor_versioned";

    impl From<DlpackError> for PyErr {
        fn from(err: DlpackError) -> Self {
            match err {
                DlpackError::Value(m) => PyValueError::new_err(m),
                DlpackError::Buffer(m) => PyBufferError::new_err(m),
            }
        }
    }

    #[allow(unsafe_code)]
    unsafe extern "C" fn dlpack_capsule_destructor_v08(capsule: *mut pyo3::ffi::PyObject) {
        if capsule.is_null() {
            return;
        }
        // `PyCapsule_IsValid` verifies both non-null pointer and exact name `"dltensor"`
        // without setting any Python error. If the consumer renamed it to `"used_dltensor"`,
        // this returns 0 and ownership of calling `deleter` stays with the consumer.
        if pyo3::ffi::PyCapsule_IsValid(capsule, DLTENSOR_NAME.as_ptr()) == 0 {
            return;
        }
        let ptr = pyo3::ffi::PyCapsule_GetPointer(capsule, DLTENSOR_NAME.as_ptr());
        if ptr.is_null() {
            pyo3::ffi::PyErr_Clear();
            return;
        }
        let managed = ptr as *mut DLManagedTensor;
        if let Some(deleter) = (*managed).deleter {
            deleter(managed);
        }
    }

    #[allow(unsafe_code)]
    unsafe extern "C" fn dlpack_capsule_destructor_v10(capsule: *mut pyo3::ffi::PyObject) {
        if capsule.is_null() {
            return;
        }
        // Only invoke `deleter` when unconsumed (name is still `"dltensor_versioned"`).
        if pyo3::ffi::PyCapsule_IsValid(capsule, DLTENSOR_VERSIONED_NAME.as_ptr()) == 0 {
            return;
        }
        let ptr = pyo3::ffi::PyCapsule_GetPointer(capsule, DLTENSOR_VERSIONED_NAME.as_ptr());
        if ptr.is_null() {
            pyo3::ffi::PyErr_Clear();
            return;
        }
        let managed = ptr as *mut DLManagedTensorVersioned;
        if let Some(deleter) = (*managed).deleter {
            deleter(managed);
        }
    }

    /// Parse Python `__dlpack__` kwargs and build the corresponding `PyCapsule`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn export_py_capsule<'py>(
        py: Python<'py>,
        source: &DlpackSource,
        layout: &ValidatedTensorLayout,
        readonly: bool,
        stream: Option<&Bound<'py, PyAny>>,
        max_version: Option<(i64, i64)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Some(s) = stream {
            if !s.is_none() {
                return Err(PyValueError::new_err(
                    "CPU DLPack export only supports stream=None",
                ));
            }
        }
        let parsed_version = match max_version {
            Some((major, minor)) => {
                let maj = u32::try_from(major).map_err(|_| {
                    PyValueError::new_err(format!("invalid max_version major: {major}"))
                })?;
                let min = u32::try_from(minor).map_err(|_| {
                    PyValueError::new_err(format!("invalid max_version minor: {minor}"))
                })?;
                Some((maj, min))
            }
            None => None,
        };

        let exported = export_dlpack_raw(
            source,
            layout,
            readonly,
            DlpackExportOpts {
                max_version: parsed_version,
                dl_device,
                copy,
            },
        )?;

        match exported {
            ExportedDlpack::V08(managed) => {
                // SAFETY: `DLTENSOR_NAME` has `'static` lifetime as required by `PyCapsule_New`;
                // on failure we immediately invoke `dlpack_deleter_v08` so nothing leaks.
                #[allow(unsafe_code)]
                unsafe {
                    let raw = pyo3::ffi::PyCapsule_New(
                        managed as *mut c_void,
                        DLTENSOR_NAME.as_ptr(),
                        Some(dlpack_capsule_destructor_v08),
                    );
                    if raw.is_null() {
                        dlpack_deleter_v08(managed);
                        return Err(PyErr::fetch(py));
                    }
                    Ok(Bound::from_owned_ptr(py, raw))
                }
            }
            ExportedDlpack::V10(managed) => {
                // SAFETY: `DLTENSOR_VERSIONED_NAME` has `'static` lifetime as required by
                // `PyCapsule_New`; on failure we invoke `dlpack_deleter_v10` immediately.
                #[allow(unsafe_code)]
                unsafe {
                    let raw = pyo3::ffi::PyCapsule_New(
                        managed as *mut c_void,
                        DLTENSOR_VERSIONED_NAME.as_ptr(),
                        Some(dlpack_capsule_destructor_v10),
                    );
                    if raw.is_null() {
                        dlpack_deleter_v10(managed);
                        return Err(PyErr::fetch(py));
                    }
                    Ok(Bound::from_owned_ptr(py, raw))
                }
            }
        }
    }

    /// Zero-copy typed DLPack tensor view over an `Ldv2OwnedBuffer` or `Ldv2BufferSlice`.
    ///
    /// Supports native DLPack v0.8 and v1.0 export (`torch.from_dlpack`, `np.from_dlpack`,
    /// `jax.dlpack.from_dlpack`) including `bfloat16` and `float8_*` dtypes without copying
    /// bytes or importing PyTorch.
    #[pyclass(frozen, name = "Ldv2DlpackView", module = "litdata._litdata_rs")]
    pub struct PyLdv2DlpackView {
        source: DlpackSource,
        layout: ValidatedTensorLayout,
        readonly: bool,
    }

    impl PyLdv2DlpackView {
        pub(crate) fn new(
            source: DlpackSource,
            dtype_id: u16,
            shape: &[i64],
            byte_offset: usize,
            readonly: bool,
        ) -> PyResult<Self> {
            let layout = validate_tensor_layout(source.len(), dtype_id, shape, byte_offset)?;
            Ok(Self {
                readonly: readonly || source.is_inherently_readonly(),
                source,
                layout,
            })
        }
    }

    #[pymethods]
    impl PyLdv2DlpackView {
        #[getter]
        fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
            PyTuple::new(py, &self.layout.shape)
        }

        #[getter]
        fn dtype_id(&self) -> u16 {
            self.layout.dtype_id
        }

        #[getter]
        fn byte_offset(&self) -> usize {
            self.layout.byte_offset
        }

        #[getter]
        fn nbytes(&self) -> usize {
            self.layout.nbytes
        }

        #[getter]
        fn readonly(&self) -> bool {
            self.readonly
        }

        fn __len__(&self) -> PyResult<usize> {
            match self.layout.shape.first() {
                Some(&d) => Ok(d as usize),
                None => Err(PyTypeError::new_err("len() of unsized 0-d Ldv2DlpackView")),
            }
        }

        fn __dlpack_device__(&self) -> (i32, i32) {
            (K_DL_CPU, 0)
        }

        #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
        fn __dlpack__<'py>(
            &self,
            py: Python<'py>,
            stream: Option<&Bound<'py, PyAny>>,
            max_version: Option<(i64, i64)>,
            dl_device: Option<(i32, i32)>,
            copy: Option<bool>,
        ) -> PyResult<Bound<'py, PyAny>> {
            export_py_capsule(
                py,
                &self.source,
                &self.layout,
                self.readonly,
                stream,
                max_version,
                dl_device,
                copy,
            )
        }
    }
}

// ============================================================================
// Pure-Rust Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;

    #[test]
    fn test_dlpack_enum_values_and_all_ldv2_dtypes() {
        assert_eq!(K_DL_CPU, 1);
        assert_eq!(K_DL_INT, 0);
        assert_eq!(K_DL_UINT, 1);
        assert_eq!(K_DL_FLOAT, 2);
        assert_eq!(K_DL_BFLOAT, 4);
        assert_eq!(K_DL_COMPLEX, 5);
        assert_eq!(K_DL_BOOL, 6);
        assert_eq!(K_DL_FLOAT8_E4M3FN, 10);
        assert_eq!(K_DL_FLOAT8_E4M3FNUZ, 11);
        assert_eq!(K_DL_FLOAT8_E5M2, 12);
        assert_eq!(K_DL_FLOAT8_E5M2FNUZ, 13);
        assert_eq!(K_DL_FLOAT8_E8M0FNU, 14);
        assert_eq!(K_DL_FLOAT6_E2M3FN, 15);
        assert_eq!(K_DL_FLOAT6_E3M2FN, 16);
        assert_eq!(K_DL_FLOAT4_E2M1FN, 17);
        assert_eq!(DLPACK_FLAG_BITMASK_READ_ONLY, 1);
        assert_eq!(DLPACK_FLAG_BITMASK_IS_COPIED, 2);

        let expected = [
            (TYPE_BOOL, K_DL_BOOL, 8, 1),
            (TYPE_I8, K_DL_INT, 8, 1),
            (TYPE_I16, K_DL_INT, 16, 2),
            (TYPE_I32, K_DL_INT, 32, 4),
            (TYPE_I64, K_DL_INT, 64, 8),
            (TYPE_U8, K_DL_UINT, 8, 1),
            (TYPE_U16, K_DL_UINT, 16, 2),
            (TYPE_U32, K_DL_UINT, 32, 4),
            (TYPE_U64, K_DL_UINT, 64, 8),
            (TYPE_F16, K_DL_FLOAT, 16, 2),
            (TYPE_BF16, K_DL_BFLOAT, 16, 2),
            (TYPE_F32, K_DL_FLOAT, 32, 4),
            (TYPE_F64, K_DL_FLOAT, 64, 8),
            (TYPE_FP8_E4M3FN, K_DL_FLOAT8_E4M3FN, 8, 1),
            (TYPE_FP8_E5M2, K_DL_FLOAT8_E5M2, 8, 1),
            (TYPE_FP8_E4M3FNUZ, K_DL_FLOAT8_E4M3FNUZ, 8, 1),
            (TYPE_FP8_E5M2FNUZ, K_DL_FLOAT8_E5M2FNUZ, 8, 1),
            (TYPE_FP8_E8M0, K_DL_FLOAT8_E8M0FNU, 8, 1),
            (TYPE_TIMESTAMP_US, K_DL_INT, 64, 8),
            (TYPE_TIMESTAMP_NS, K_DL_INT, 64, 8),
            (TYPE_COMPLEX64, K_DL_COMPLEX, 64, 8),
            (TYPE_COMPLEX128, K_DL_COMPLEX, 128, 16),
        ];

        for (tid, code, bits, itemsize) in expected {
            let dt = ldv2_dtype_to_dlpack(tid).expect("expected supported dtype");
            assert_eq!(dt.code, code, "code mismatch for type_id {tid}");
            assert_eq!(dt.bits, bits, "bits mismatch for type_id {tid}");
            assert_eq!(dt.lanes, 1, "lanes mismatch for type_id {tid}");
            assert_eq!(ldv2_dlpack_itemsize(tid), Some(itemsize));
        }

        // Non-primitive / varlen / compound / sub-byte packed 4-bit types must be rejected.
        for unsupported in [0u16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 30, 31, 32, 999] {
            assert!(
                ldv2_dtype_to_dlpack(unsupported).is_none(),
                "type_id {unsupported} should not map to DLPack"
            );
        }
    }

    #[test]
    fn test_layout_validation_bounds_overflow_and_strides() {
        let l3d = validate_tensor_layout(96, TYPE_F32, &[2, 3, 4], 0).unwrap();
        assert_eq!(l3d.numel, 24);
        assert_eq!(l3d.nbytes, 96);
        assert_eq!(l3d.strides, vec![12, 4, 1]);

        // 0-D scalar tensor
        let scalar = validate_tensor_layout(8, TYPE_I64, &[], 0).unwrap();
        assert_eq!(scalar.numel, 1);
        assert_eq!(scalar.nbytes, 8);
        assert!(scalar.shape.is_empty());
        assert!(scalar.strides.is_empty());

        // Zero-sized tensor preserves positive PyTorch-compatible strides
        let empty = validate_tensor_layout(0, TYPE_F32, &[2, 0, 3], 0).unwrap();
        assert_eq!(empty.numel, 0);
        assert_eq!(empty.nbytes, 0);
        assert_eq!(empty.strides, vec![3, 3, 1]);

        // Valid non-zero aligned byte_offset
        let shifted = validate_tensor_layout(20, TYPE_F32, &[4], 4).unwrap();
        assert_eq!(shifted.byte_offset, 4);
        assert_eq!(shifted.nbytes, 16);

        // Unaligned byte_offset rejected
        assert!(matches!(
            validate_tensor_layout(20, TYPE_F32, &[4], 2),
            Err(DlpackError::Value(_))
        ));

        // Out-of-bounds rejected
        assert!(matches!(
            validate_tensor_layout(16, TYPE_F32, &[4], 4),
            Err(DlpackError::Value(_))
        ));

        // Negative dimension rejected
        assert!(matches!(
            validate_tensor_layout(64, TYPE_F32, &[-1, 4], 0),
            Err(DlpackError::Value(_))
        ));

        // Checked arithmetic overflow rejected (never panics)
        assert!(matches!(
            validate_tensor_layout(usize::MAX, TYPE_F64, &[i64::MAX, 2], 0),
            Err(DlpackError::Value(_))
        ));
        assert!(matches!(
            validate_tensor_layout(64, TYPE_F32, &[4], usize::MAX - 4),
            Err(DlpackError::Value(_))
        ));
    }

    #[test]
    fn test_v08_and_v10_refcount_deleter_zero_leak_and_cross_thread() {
        let raw_bytes: Vec<u8> = (0u32..8).flat_map(|x| (x as f32).to_le_bytes()).collect();
        let buf = Arc::new(AlignedBuffer::from_vec(raw_bytes));
        let base_ptr = buf.as_mut_ptr() as usize;
        assert_eq!(Arc::strong_count(&buf), 1);
        assert_eq!(buf.active_writable_exports(), 0);

        let src = DlpackSource::Owned(Arc::clone(&buf));
        let layout = validate_tensor_layout(buf.len(), TYPE_F32, &[2, 4], 0).unwrap();

        // 1. Legacy v0.8 zero-copy export
        let ExportedDlpack::V08(m08) =
            export_dlpack_raw(&src, &layout, false, DlpackExportOpts::default()).unwrap()
        else {
            panic!("expected V08 export");
        };
        assert_eq!(Arc::strong_count(&buf), 3); // buf + src + manager_ctx
        assert_eq!(buf.active_writable_exports(), 1);
        // Reader (`tobytes`) must be blocked while writable DLPack tensor is live.
        assert!(matches!(buf.acquire_reader(), Err(DlpackError::Buffer(_))));

        #[allow(unsafe_code)]
        unsafe {
            let t = &(*m08).dl_tensor;
            assert_eq!(t.data as usize, base_ptr);
            assert_eq!(t.byte_offset, 0);
            assert_eq!(t.device.device_type, K_DL_CPU);
            assert_eq!(t.device.device_id, 0);
            assert_eq!(t.ndim, 2);
            assert_eq!(t.dtype.code, K_DL_FLOAT);
            assert_eq!(t.dtype.bits, 32);
            assert_eq!(std::slice::from_raw_parts(t.shape, 2), &[2, 4]);
            assert_eq!(std::slice::from_raw_parts(t.strides, 2), &[4, 1]);
            // Invoke deleter (simulates consumer release or unconsumed capsule destructor).
            ((*m08).deleter.unwrap())(m08);
        }
        assert_eq!(buf.active_writable_exports(), 0);
        assert_eq!(Arc::strong_count(&buf), 2); // buf + src
        assert!(buf.acquire_reader().is_ok());

        // 2. Versioned v1.0 zero-copy writable export blocks concurrent copy=true (matching tobytes())
        let ExportedDlpack::V10(m10_zc) = export_dlpack_raw(
            &src,
            &layout,
            false,
            DlpackExportOpts {
                max_version: Some((1, 0)),
                dl_device: Some((K_DL_CPU, 0)),
                copy: Some(false),
            },
        )
        .unwrap() else {
            panic!("expected V10 export");
        };
        assert_eq!(buf.active_writable_exports(), 1);
        assert_eq!(Arc::strong_count(&buf), 3);

        // Concurrent copy=true MUST raise BufferError while a writable view is live.
        assert!(matches!(
            export_dlpack_raw(
                &src,
                &layout,
                false,
                DlpackExportOpts {
                    max_version: Some((1, 0)),
                    dl_device: None,
                    copy: Some(true),
                },
            ),
            Err(DlpackError::Buffer(_))
        ));

        #[allow(unsafe_code)]
        unsafe {
            assert_eq!((*m10_zc).version.major, 1);
            assert_eq!((*m10_zc).version.minor, 0);
            assert_eq!((*m10_zc).flags, 0);
            assert_eq!((*m10_zc).dl_tensor.data as usize, base_ptr);
        }

        // Release writable export, then verify copy=true succeeds after releasing writable views
        // and also succeeds concurrently with a read-only zero-copy view.
        #[allow(unsafe_code)]
        unsafe {
            ((*m10_zc).deleter.unwrap())(m10_zc);
        }
        assert_eq!(buf.active_writable_exports(), 0);
        assert_eq!(Arc::strong_count(&buf), 2);

        let ExportedDlpack::V10(m10_cp_after) = export_dlpack_raw(
            &src,
            &layout,
            false,
            DlpackExportOpts {
                max_version: Some((1, 0)),
                dl_device: None,
                copy: Some(true),
            },
        )
        .unwrap() else {
            panic!("expected V10 copied export after releasing writable view");
        };
        assert_eq!(buf.active_writable_exports(), 0);
        assert_eq!(buf.active_readers(), 0);
        assert_eq!(Arc::strong_count(&buf), 2);
        #[allow(unsafe_code)]
        unsafe {
            assert_eq!((*m10_cp_after).flags, DLPACK_FLAG_BITMASK_IS_COPIED);
            assert_ne!((*m10_cp_after).dl_tensor.data as usize, base_ptr);
            assert!(((*m10_cp_after).dl_tensor.data as usize).is_multiple_of(DLPACK_COPY_ALIGN));
            let copied_floats =
                std::slice::from_raw_parts((*m10_cp_after).dl_tensor.data as *const f32, 8);
            assert_eq!(copied_floats, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
            ((*m10_cp_after).deleter.unwrap())(m10_cp_after);
        }

        // Concurrent copy=true alongside a live read-only zero-copy view MUST succeed.
        let ExportedDlpack::V10(m10_ro) = export_dlpack_raw(
            &src,
            &layout,
            true,
            DlpackExportOpts {
                max_version: Some((1, 0)),
                dl_device: None,
                copy: Some(false),
            },
        )
        .unwrap() else {
            panic!("expected V10 readonly export");
        };
        assert_eq!(buf.active_readers(), 1);
        let ExportedDlpack::V10(m10_cp_ro) = export_dlpack_raw(
            &src,
            &layout,
            true,
            DlpackExportOpts {
                max_version: Some((1, 0)),
                dl_device: None,
                copy: Some(true),
            },
        )
        .unwrap() else {
            panic!("expected V10 copied export while readonly view is live");
        };
        assert_eq!(buf.active_readers(), 1);
        #[allow(unsafe_code)]
        unsafe {
            assert_eq!((*m10_cp_ro).flags, DLPACK_FLAG_BITMASK_IS_COPIED);
            assert_ne!((*m10_cp_ro).dl_tensor.data as usize, base_ptr);
            assert!(((*m10_cp_ro).dl_tensor.data as usize).is_multiple_of(DLPACK_COPY_ALIGN));
            let copied_floats =
                std::slice::from_raw_parts((*m10_cp_ro).dl_tensor.data as *const f32, 8);
            assert_eq!(copied_floats, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
            ((*m10_cp_ro).deleter.unwrap())(m10_cp_ro);
            ((*m10_ro).deleter.unwrap())(m10_ro);
        }
        assert_eq!(buf.active_readers(), 0);

        // Checked CAS release at zero must be a safe no-op (never underflow).
        buf.release_writable_export();
        buf.release_reader_raw();
        assert_eq!(buf.active_writable_exports(), 0);
        assert_eq!(buf.active_readers(), 0);

        // Re-export writable v1.0, drop producer handles (`src` and `buf`) while `m10_zc2` is
        // still alive, then read and invoke `deleter` from a completely different thread (GIL-free!).
        let ExportedDlpack::V10(m10_zc2) = export_dlpack_raw(
            &src,
            &layout,
            false,
            DlpackExportOpts {
                max_version: Some((1, 0)),
                dl_device: Some((K_DL_CPU, 0)),
                copy: Some(false),
            },
        )
        .unwrap() else {
            panic!("expected V10 export");
        };
        let weak = Arc::downgrade(&buf);
        drop(src);
        drop(buf);
        assert_eq!(weak.strong_count(), 1);

        let raw_addr = m10_zc2 as usize;
        std::thread::spawn(move || {
            let ptr = raw_addr as *mut DLManagedTensorVersioned;
            #[allow(unsafe_code)]
            unsafe {
                let vals = std::slice::from_raw_parts((*ptr).dl_tensor.data as *const f32, 8);
                assert_eq!(vals, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
                ((*ptr).deleter.unwrap())(ptr);
            }
        })
        .join()
        .unwrap();

        assert_eq!(weak.strong_count(), 0);
    }

    #[test]
    fn test_readonly_flags_and_unsupported_device() {
        let bytes = Bytes::from_static(&[0u8, 1, 2, 3, 4, 5, 6, 7]);
        let backing = Backing::Owned(bytes);
        let src = DlpackSource::ReadOnlySlice {
            backing,
            offset: 0,
            len: 8,
        };
        let layout = validate_tensor_layout(8, TYPE_U8, &[2, 4], 0).unwrap();

        // Unsupported CUDA device rejected with BufferError
        assert!(matches!(
            export_dlpack_raw(
                &src,
                &layout,
                true,
                DlpackExportOpts {
                    max_version: Some((1, 0)),
                    dl_device: Some((2, 0)),
                    copy: None,
                },
            ),
            Err(DlpackError::Buffer(_))
        ));

        // Read-only legacy v0.8 zero-copy rejected with BufferError
        assert!(matches!(
            export_dlpack_raw(&src, &layout, true, DlpackExportOpts::default()),
            Err(DlpackError::Buffer(_))
        ));

        // Read-only legacy v0.8 with copy=true succeeds (fresh writable copy)
        let ExportedDlpack::V08(m08_cp) = export_dlpack_raw(
            &src,
            &layout,
            true,
            DlpackExportOpts {
                max_version: None,
                dl_device: None,
                copy: Some(true),
            },
        )
        .unwrap() else {
            panic!("expected V08 export");
        };
        #[allow(unsafe_code)]
        unsafe {
            assert_eq!(
                std::slice::from_raw_parts((*m08_cp).dl_tensor.data as *const u8, 8),
                &[0, 1, 2, 3, 4, 5, 6, 7]
            );
            ((*m08_cp).deleter.unwrap())(m08_cp);
        }

        // Read-only v1.0 zero-copy sets DLPACK_FLAG_BITMASK_READ_ONLY
        let ExportedDlpack::V10(m10_ro) = export_dlpack_raw(
            &src,
            &layout,
            true,
            DlpackExportOpts {
                max_version: Some((1, 0)),
                dl_device: None,
                copy: Some(false),
            },
        )
        .unwrap() else {
            panic!("expected V10 export");
        };
        #[allow(unsafe_code)]
        unsafe {
            assert_eq!((*m10_ro).flags, DLPACK_FLAG_BITMASK_READ_ONLY);
            ((*m10_ro).deleter.unwrap())(m10_ro);
        }
    }

    #[test]
    fn test_zero_size_and_scalar_tensor_pointers() {
        let buf = Arc::new(AlignedBuffer::from_vec(vec![42u8; 8]));
        let src = DlpackSource::Owned(Arc::clone(&buf));

        // 0-size tensor MUST have NULL data pointer and byte_offset == 0 per DLPack spec.
        let empty_layout = validate_tensor_layout(8, TYPE_F32, &[0, 2], 0).unwrap();
        let ExportedDlpack::V10(m_empty) = export_dlpack_raw(
            &src,
            &empty_layout,
            false,
            DlpackExportOpts {
                max_version: Some((1, 0)),
                dl_device: None,
                copy: None,
            },
        )
        .unwrap() else {
            panic!("expected V10");
        };
        #[allow(unsafe_code)]
        unsafe {
            assert!((*m_empty).dl_tensor.data.is_null());
            assert_eq!((*m_empty).dl_tensor.byte_offset, 0);
            assert_eq!((*m_empty).dl_tensor.ndim, 2);
            assert!(!(*m_empty).dl_tensor.shape.is_null());
            assert!(!(*m_empty).dl_tensor.strides.is_null());
            ((*m_empty).deleter.unwrap())(m_empty);
        }

        // 0-D scalar tensor MUST have NULL shape & strides and non-null data.
        let scalar_layout = validate_tensor_layout(8, TYPE_I64, &[], 0).unwrap();
        let ExportedDlpack::V10(m_scalar) = export_dlpack_raw(
            &src,
            &scalar_layout,
            false,
            DlpackExportOpts {
                max_version: Some((1, 0)),
                dl_device: None,
                copy: None,
            },
        )
        .unwrap() else {
            panic!("expected V10");
        };
        #[allow(unsafe_code)]
        unsafe {
            assert!(!(*m_scalar).dl_tensor.data.is_null());
            assert_eq!((*m_scalar).dl_tensor.ndim, 0);
            assert!((*m_scalar).dl_tensor.shape.is_null());
            assert!((*m_scalar).dl_tensor.strides.is_null());
            ((*m_scalar).deleter.unwrap())(m_scalar);
        }
    }

    #[test]
    fn test_owned_readonly_view_lock_and_slice_offsets() {
        let data: Vec<u8> = (0u32..16).flat_map(|x| x.to_le_bytes()).collect();
        let buf = Arc::new(AlignedBuffer::from_vec(data.clone()));
        let src = DlpackSource::Owned(Arc::clone(&buf));
        let layout = validate_tensor_layout(buf.len(), TYPE_U32, &[4], 8).unwrap();

        // Read-only v1.0 view of an OwnedBuffer acquires a reader count.
        let ExportedDlpack::V10(ro) = export_dlpack_raw(
            &src,
            &layout,
            true,
            DlpackExportOpts {
                max_version: Some((1, 0)),
                dl_device: None,
                copy: None,
            },
        )
        .unwrap() else {
            panic!("expected V10");
        };
        assert_eq!(buf.active_readers(), 1);
        assert_eq!(buf.active_writable_exports(), 0);
        // Another reader succeeds, while a writable export is blocked.
        assert!(buf.acquire_reader().is_ok());
        assert!(matches!(
            buf.acquire_writable_export(),
            Err(DlpackError::Buffer(_))
        ));

        let base_owned_ptr = buf.as_mut_ptr() as usize;
        #[allow(unsafe_code)]
        unsafe {
            assert_eq!((*ro).flags, DLPACK_FLAG_BITMASK_READ_ONLY);
            assert_eq!((*ro).dl_tensor.byte_offset, 0);
            assert_eq!((*ro).dl_tensor.data as usize, base_owned_ptr + 8);
            let p = (*ro).dl_tensor.data as *const u32;
            assert_eq!(std::slice::from_raw_parts(p, 4), &[2, 3, 4, 5]);
            ((*ro).deleter.unwrap())(ro);
        }
        assert_eq!(buf.active_readers(), 0);
        assert!(buf.acquire_writable_export().is_ok());
        buf.release_writable_export();

        // ReadOnlySlice with non-zero slice offset AND non-zero view byte_offset.
        let backing = Backing::Owned(Bytes::from(data));
        let base_slice_ptr = backing.as_slice().as_ptr() as usize;
        let slice_src = DlpackSource::ReadOnlySlice {
            backing,
            offset: 16,
            len: 32,
        };
        let slice_layout = validate_tensor_layout(32, TYPE_U32, &[3], 4).unwrap();
        let ExportedDlpack::V10(sl) = export_dlpack_raw(
            &slice_src,
            &slice_layout,
            true,
            DlpackExportOpts {
                max_version: Some((1, 0)),
                dl_device: None,
                copy: None,
            },
        )
        .unwrap() else {
            panic!("expected V10");
        };
        #[allow(unsafe_code)]
        unsafe {
            assert_eq!((*sl).flags, DLPACK_FLAG_BITMASK_READ_ONLY);
            assert_eq!((*sl).dl_tensor.byte_offset, 0);
            assert_eq!((*sl).dl_tensor.data as usize, base_slice_ptr + 20);
            let p = (*sl).dl_tensor.data as *const u32;
            assert_eq!(std::slice::from_raw_parts(p, 3), &[5, 6, 7]);
            ((*sl).deleter.unwrap())(sl);
        }
    }
}
