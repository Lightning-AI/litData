//! Safe RAII wrappers around CPython's buffer protocol (`Py_buffer`) so Rust code
//! can read from or write directly into Python-owned contiguous buffers (NumPy arrays,
//! `bytearray`, `memoryview`, pinned PyTorch tensors via `.numpy()`) while releasing
//! the GIL (`py.detach`).
//!
//! Safety contract:
//! - Both `ReadOnlyPyBuf` and `WritablePyBuf` pin the exporter via `PyObject_GetBuffer`
//!   and release it via `PyBuffer_Release` on `Drop`.
//! - They MUST remain alive on the calling stack (with the Python thread attached before
//!   and after `py.detach`) and MUST NEVER be moved into `py.detach` (because `Drop`
//!   invokes `PyBuffer_Release`, which requires an attached Python thread state).
//! - Only the raw pointer wrappers (`SendConstSlice` / `SendMutSlice`) cross into
//!   `py.detach`, with lifetimes bounded strictly inside that closure.

#![cfg(feature = "python")]

use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use std::ffi::CStr;
use std::marker::PhantomData;
use std::pin::Pin;

/// Native-endian integer buffer element types recognized from PEP 3118 `Py_buffer.format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferIntKind {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
}

fn parse_native_int_kind(fmt: Option<&str>, itemsize: usize) -> Option<BufferIntKind> {
    let raw = fmt.unwrap_or("B");
    let (prefix, code) = match raw.as_bytes() {
        [p @ (b'@' | b'=' | b'<' | b'>' | b'!'), c] => (*p, *c),
        [c] => (b'@', *c),
        _ => return None,
    };

    let native_ok = match prefix {
        b'@' | b'=' => true,
        b'<' => cfg!(target_endian = "little"),
        b'>' | b'!' => cfg!(target_endian = "big"),
        _ => false,
    };
    if !native_ok {
        return None;
    }

    match (code, itemsize) {
        (b'b', 1) => Some(BufferIntKind::I8),
        (b'B', 1) => Some(BufferIntKind::U8),
        (b'h', 2) => Some(BufferIntKind::I16),
        (b'H', 2) => Some(BufferIntKind::U16),
        (b'i' | b'l', 4) => Some(BufferIntKind::I32),
        (b'I' | b'L', 4) => Some(BufferIntKind::U32),
        (b'l' | b'q' | b'n', 8) => Some(BufferIntKind::I64),
        (b'L' | b'Q' | b'N', 8) => Some(BufferIntKind::U64),
        _ => None,
    }
}

/// Returns `true` iff `[a_ptr, a_ptr + a_len)` and `[b_ptr, b_ptr + b_len)` overlap in memory.
#[inline]
pub fn ranges_overlap(a_ptr: *const u8, a_len: usize, b_ptr: *const u8, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_start = a_ptr as usize;
    let b_start = b_ptr as usize;
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}

/// Wraps a heap-pinned `ffi::Py_buffer` acquired with `PyBUF_C_CONTIGUOUS | PyBUF_FORMAT` (read-only).
pub struct ReadOnlyPyBuf<'py> {
    view: Pin<Box<ffi::Py_buffer>>,
    released: bool,
    _py: PhantomData<Python<'py>>,
}

impl<'py> ReadOnlyPyBuf<'py> {
    pub fn acquire(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        let mut view = Box::new(unsafe { std::mem::zeroed::<ffi::Py_buffer>() });
        let rc = unsafe {
            ffi::PyObject_GetBuffer(
                obj.as_ptr(),
                view.as_mut() as *mut ffi::Py_buffer,
                ffi::PyBUF_C_CONTIGUOUS | ffi::PyBUF_FORMAT,
            )
        };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        if view.len < 0 {
            unsafe { ffi::PyBuffer_Release(view.as_mut() as *mut ffi::Py_buffer) };
            return Err(PyBufferError::new_err("buffer returned negative length"));
        }
        if view.buf.is_null() && view.len > 0 {
            unsafe { ffi::PyBuffer_Release(view.as_mut() as *mut ffi::Py_buffer) };
            return Err(PyBufferError::new_err(
                "buffer returned null pointer for non-empty view",
            ));
        }
        Ok(Self {
            view: Pin::from(view),
            released: false,
            _py: PhantomData,
        })
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.view.len as usize
    }

    #[inline]
    pub fn itemsize(&self) -> usize {
        self.view.itemsize.max(0) as usize
    }

    #[inline]
    pub fn format_str(&self) -> Option<&str> {
        if self.view.format.is_null() {
            None
        } else {
            unsafe { CStr::from_ptr(self.view.format) }.to_str().ok()
        }
    }

    #[inline]
    pub fn int_kind(&self) -> Option<BufferIntKind> {
        parse_native_int_kind(self.format_str(), self.itemsize())
    }

    #[inline]
    pub fn is_native_i64(&self) -> bool {
        self.int_kind() == Some(BufferIntKind::I64)
    }

    #[inline]
    pub fn is_native_i64_or_u64(&self) -> bool {
        matches!(
            self.int_kind(),
            Some(BufferIntKind::I64 | BufferIntKind::U64)
        )
    }

    #[inline]
    pub fn is_native_i64_or_bytes(&self) -> bool {
        matches!(
            self.int_kind(),
            Some(BufferIntKind::I64 | BufferIntKind::U8)
        )
    }

    #[inline]
    pub fn as_send_slice(&self) -> SendConstSlice {
        SendConstSlice {
            ptr: self.view.buf as *const u8,
            len: self.len_bytes(),
        }
    }
}

impl Drop for ReadOnlyPyBuf<'_> {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            unsafe {
                ffi::PyBuffer_Release(self.view.as_mut().get_unchecked_mut() as *mut ffi::Py_buffer);
            }
        }
    }
}

/// Wraps a heap-pinned `ffi::Py_buffer` acquired with `PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT`.
pub struct WritablePyBuf<'py> {
    view: Pin<Box<ffi::Py_buffer>>,
    released: bool,
    _py: PhantomData<Python<'py>>,
}

impl<'py> WritablePyBuf<'py> {
    pub fn acquire(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        let mut view = Box::new(unsafe { std::mem::zeroed::<ffi::Py_buffer>() });
        let rc = unsafe {
            ffi::PyObject_GetBuffer(
                obj.as_ptr(),
                view.as_mut() as *mut ffi::Py_buffer,
                ffi::PyBUF_WRITABLE | ffi::PyBUF_C_CONTIGUOUS | ffi::PyBUF_FORMAT,
            )
        };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        if view.readonly != 0 {
            unsafe { ffi::PyBuffer_Release(view.as_mut() as *mut ffi::Py_buffer) };
            return Err(PyValueError::new_err("destination buffer must be writable"));
        }
        if view.len < 0 {
            unsafe { ffi::PyBuffer_Release(view.as_mut() as *mut ffi::Py_buffer) };
            return Err(PyBufferError::new_err(
                "destination buffer returned negative length",
            ));
        }
        if view.buf.is_null() && view.len > 0 {
            unsafe { ffi::PyBuffer_Release(view.as_mut() as *mut ffi::Py_buffer) };
            return Err(PyBufferError::new_err(
                "destination buffer returned null pointer",
            ));
        }
        Ok(Self {
            view: Pin::from(view),
            released: false,
            _py: PhantomData,
        })
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.view.len as usize
    }

    #[inline]
    pub fn itemsize(&self) -> usize {
        self.view.itemsize.max(0) as usize
    }

    #[inline]
    pub fn format_str(&self) -> Option<&str> {
        if self.view.format.is_null() {
            None
        } else {
            unsafe { CStr::from_ptr(self.view.format) }.to_str().ok()
        }
    }

    #[inline]
    pub fn int_kind(&self) -> Option<BufferIntKind> {
        parse_native_int_kind(self.format_str(), self.itemsize())
    }

    #[inline]
    pub fn is_native_i64_or_bytes(&self) -> bool {
        matches!(
            self.int_kind(),
            Some(BufferIntKind::I64 | BufferIntKind::U8)
        )
    }

    #[inline]
    pub fn as_send_slice(&self) -> SendMutSlice {
        SendMutSlice {
            ptr: self.view.buf as *mut u8,
            len: self.len_bytes(),
        }
    }
}

impl Drop for WritablePyBuf<'_> {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            unsafe {
                ffi::PyBuffer_Release(self.view.as_mut().get_unchecked_mut() as *mut ffi::Py_buffer);
            }
        }
    }
}

/// Send+Sync pointer wrapper for a pinned read-only Python buffer.
#[derive(Clone, Copy)]
pub struct SendConstSlice {
    pub ptr: *const u8,
    pub len: usize,
}

unsafe impl Send for SendConstSlice {}
unsafe impl Sync for SendConstSlice {}

impl SendConstSlice {
    /// # Safety
    /// Caller must ensure the originating `ReadOnlyPyBuf` outlives the returned slice
    /// and no concurrent mutable access aliases this memory.
    #[inline]
    pub unsafe fn as_bytes<'a>(&self) -> &'a [u8] {
        if self.len == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(self.ptr, self.len)
        }
    }
}

/// Send+Sync pointer wrapper for a pinned writable Python buffer.
#[derive(Clone, Copy)]
pub struct SendMutSlice {
    pub ptr: *mut u8,
    pub len: usize,
}

unsafe impl Send for SendMutSlice {}
unsafe impl Sync for SendMutSlice {}

impl SendMutSlice {
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// # Safety
    /// Caller must ensure `offset + src.len() <= self.len`, no overlapping concurrent writes
    /// to `[offset..offset+src.len()]`, `src` does not alias this buffer, and the originating
    /// `WritablePyBuf` outlives the write.
    #[inline]
    pub unsafe fn write_nonoverlapping(&self, offset: usize, src: &[u8]) {
        assert!(
            offset
                .checked_add(src.len())
                .is_some_and(|end| end <= self.len),
            "write_nonoverlapping out of bounds"
        );
        if !src.is_empty() {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(offset), src.len());
        }
    }

    /// # Safety
    /// Caller must ensure `offset < self.len`, exclusive access to `offset`, and originating
    /// `WritablePyBuf` outlives the write.
    #[inline]
    pub unsafe fn write_byte(&self, offset: usize, val: u8) {
        assert!(offset < self.len, "write_byte out of bounds");
        *self.ptr.add(offset) = val;
    }

    /// # Safety
    /// Caller must ensure exclusive access to the whole slice and originating `WritablePyBuf`
    /// outlives the returned mutable slice.
    #[inline]
    pub unsafe fn as_mut_bytes<'a>(&self) -> &'a mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(self.ptr, self.len)
        }
    }
}
