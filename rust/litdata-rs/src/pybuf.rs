//! Safe RAII wrappers around CPython's buffer protocol (`Py_buffer`) so Rust code
//! can read from or write directly into Python-owned contiguous buffers (NumPy arrays,
//! `bytearray`, `memoryview`, pinned PyTorch tensors via `.numpy()`) while releasing
//! the GIL (`py.detach`).
//!
//! Safety contract:
//! - Both `ReadOnlyPyBuf` and `WritablePyBuf` pin the exporter via `PyObject_GetBuffer`
//!   and release it via `PyBuffer_Release` on `Drop`.
//! - They MUST remain alive on the calling stack (with the GIL held before and after
//!   `py.detach`) and MUST NEVER be moved into `py.detach` (because `Drop` invokes
//!   `PyBuffer_Release`, which requires an attached Python thread state).
//! - Only the raw pointer wrappers (`SendConstSlice` / `SendMutSlice`) cross into
//!   `py.detach`, with lifetimes bounded strictly inside that closure.

#![cfg(feature = "python")]

use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use std::pin::Pin;

/// Wraps a heap-pinned `ffi::Py_buffer` acquired with `PyBUF_C_CONTIGUOUS` (read-only).
pub struct ReadOnlyPyBuf {
    view: Pin<Box<ffi::Py_buffer>>,
    released: bool,
}

impl ReadOnlyPyBuf {
    pub fn acquire(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut view = Box::new(unsafe { std::mem::zeroed::<ffi::Py_buffer>() });
        let rc = unsafe {
            ffi::PyObject_GetBuffer(
                obj.as_ptr(),
                view.as_mut() as *mut ffi::Py_buffer,
                ffi::PyBUF_C_CONTIGUOUS,
            )
        };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        if view.buf.is_null() && view.len > 0 {
            unsafe { ffi::PyBuffer_Release(view.as_mut() as *mut ffi::Py_buffer) };
            return Err(PyBufferError::new_err("buffer returned null pointer for non-empty view"));
        }
        Ok(Self {
            view: Pin::from(view),
            released: false,
        })
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.view.len.max(0) as usize
    }

    #[inline]
    pub fn itemsize(&self) -> usize {
        self.view.itemsize.max(0) as usize
    }

    #[inline]
    pub fn as_send_slice(&self) -> SendConstSlice {
        SendConstSlice {
            ptr: self.view.buf as *const u8,
            len: self.len_bytes(),
        }
    }
}

impl Drop for ReadOnlyPyBuf {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            unsafe {
                ffi::PyBuffer_Release(self.view.as_mut().get_unchecked_mut() as *mut ffi::Py_buffer);
            }
        }
    }
}

/// Wraps a heap-pinned `ffi::Py_buffer` acquired with `PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS`.
pub struct WritablePyBuf {
    view: Pin<Box<ffi::Py_buffer>>,
    released: bool,
}

impl WritablePyBuf {
    pub fn acquire(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut view = Box::new(unsafe { std::mem::zeroed::<ffi::Py_buffer>() });
        let rc = unsafe {
            ffi::PyObject_GetBuffer(
                obj.as_ptr(),
                view.as_mut() as *mut ffi::Py_buffer,
                ffi::PyBUF_WRITABLE | ffi::PyBUF_C_CONTIGUOUS,
            )
        };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        if view.readonly != 0 {
            unsafe { ffi::PyBuffer_Release(view.as_mut() as *mut ffi::Py_buffer) };
            return Err(PyValueError::new_err("destination buffer must be writable"));
        }
        if view.buf.is_null() && view.len > 0 {
            unsafe { ffi::PyBuffer_Release(view.as_mut() as *mut ffi::Py_buffer) };
            return Err(PyBufferError::new_err("destination buffer returned null pointer"));
        }
        Ok(Self {
            view: Pin::from(view),
            released: false,
        })
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.view.len.max(0) as usize
    }

    #[inline]
    pub fn as_send_slice(&self) -> SendMutSlice {
        SendMutSlice {
            ptr: self.view.buf as *mut u8,
            len: self.len_bytes(),
        }
    }
}

impl Drop for WritablePyBuf {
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
    /// Caller must ensure the originating `ReadOnlyPyBuf` outlives the returned slice.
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
    /// to `[offset..offset+src.len()]`, and the originating `WritablePyBuf` outlives the write.
    #[inline]
    pub unsafe fn write_nonoverlapping(&self, offset: usize, src: &[u8]) {
        debug_assert!(offset + src.len() <= self.len);
        if !src.is_empty() {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(offset), src.len());
        }
    }

    /// # Safety
    /// Caller must ensure `offset < self.len`, exclusive access to `offset`, and originating
    /// `WritablePyBuf` outlives the write.
    #[inline]
    pub unsafe fn write_byte(&self, offset: usize, val: u8) {
        debug_assert!(offset < self.len);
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
