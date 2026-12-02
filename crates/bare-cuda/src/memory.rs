//! Page-aligned host staging memory registered with the CUDA driver.
//!
//! On a coherent unified-memory system (GB10: CPU and GPU share LPDDR5X) the registered
//! pages are mapped into the device address space, so the host slice and the device
//! pointer alias the same physical bytes: a file read into the slice is visible to
//! device copies / kernels without any host-to-device transfer, and device copies into
//! the device pointer are visible to the host after a stream synchronize.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ffi::{c_uint, c_void};

use super::{cuMemHostGetDevicePointer_v2, cuMemHostRegister_v2, cuMemHostUnregister, CUdeviceptr};
use crate::CudaError;

/// Alignment (and length granularity) of staging buffers: one page, which also
/// satisfies O_DIRECT's buffer / length alignment on common filesystems.
pub const STAGING_ALIGN: usize = 4096;

const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 0x01;

/// An owned, page-aligned, page-granular host allocation registered with
/// `cuMemHostRegister_v2(PORTABLE | DEVICEMAP)`. `as_slice*()` and `device_ptr()` name the
/// same memory.
pub struct RegisteredStagingBuffer {
    ptr: *mut u8,
    len: usize,
    layout: Layout,
    dev: CUdeviceptr,
}

// SAFETY: the buffer uniquely owns its page-aligned heap allocation (like a `Box<[u8]>`)
// and its registration. Host access follows Rust borrows: `as_slice(&self)` reads and
// `as_mut_slice(&mut self)` writes, so shared `&RegisteredStagingBuffer` across threads
// only permits concurrent reads. Device copies through `device_ptr()` are ordered by the
// caller's stream synchronization before the host touches the bytes again. Unregister
// and deallocation happen once, in `Drop`.
unsafe impl Send for RegisteredStagingBuffer {}
unsafe impl Sync for RegisteredStagingBuffer {}

impl RegisteredStagingBuffer {
    /// Allocates at least `bytes` (rounded up to whole pages, minimum one) of zeroed,
    /// page-aligned host memory and registers it for device access. Needs a current
    /// CUDA context.
    pub fn new(bytes: usize) -> Result<Self, CudaError> {
        let len = bytes.max(1).div_ceil(STAGING_ALIGN) * STAGING_ALIGN;
        let layout = Layout::from_size_align(len, STAGING_ALIGN).map_err(|e| CudaError {
            code: -1,
            name: String::from("LAYOUT"),
            message: e.to_string(),
            op: "RegisteredStagingBuffer::new",
        })?;
        // SAFETY: layout has nonzero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(CudaError {
                code: -1,
                name: String::from("OOM"),
                message: format!("host allocation of {len} bytes failed"),
                op: "RegisteredStagingBuffer::new",
            });
        }
        let flags = CU_MEMHOSTREGISTER_PORTABLE | super::CU_MEMHOSTREGISTER_DEVICEMAP;
        let reg = crate::check(unsafe { cuMemHostRegister_v2(ptr as *mut c_void, len, flags) }, "cuMemHostRegister_v2");
        if let Err(e) = reg {
            unsafe { dealloc(ptr, layout) };
            return Err(e);
        }
        let mut dev: CUdeviceptr = 0;
        let got = crate::check(
            unsafe { cuMemHostGetDevicePointer_v2(&mut dev, ptr as *mut c_void, 0) },
            "cuMemHostGetDevicePointer_v2",
        );
        if let Err(e) = got {
            unsafe {
                let _ = cuMemHostUnregister(ptr as *mut c_void);
                dealloc(ptr, layout);
            }
            return Err(e);
        }
        Ok(Self { ptr, len, layout, dev })
    }

    /// Usable length in bytes (a multiple of `STAGING_ALIGN`).
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Device address of byte 0 (same physical memory as `as_slice()`).
    pub fn device_ptr(&self) -> CUdeviceptr {
        self.dev
    }

    /// Host view. Device writes become visible after the writing stream synchronizes.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is a live allocation of len bytes owned by self.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Mutable host view. Do not write while device work on the buffer is in flight.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, with unique access through &mut self.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for RegisteredStagingBuffer {
    fn drop(&mut self) {
        unsafe {
            let _ = cuMemHostUnregister(self.ptr as *mut c_void);
            dealloc(self.ptr, self.layout);
        }
    }
}
