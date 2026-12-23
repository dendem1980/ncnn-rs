use std::ffi::{c_char, CStr};

use ncnn_sys as sys;

use crate::error::{Error, Result};

/// Number of Vulkan devices ncnn can see (0 when built without Vulkan or
/// when no device enumerates).
pub fn gpu_count() -> i32 {
    unsafe { sys::fn_ncnn_get_gpu_count() }
}

/// ncnn's highest-scoring default device index.
pub fn default_gpu_index() -> i32 {
    unsafe { sys::fn_ncnn_get_default_gpu_index() }
}

/// Explicitly tear down the Vulkan instance. Idempotent and safe to call
/// when no GPU instance was ever created.
///
/// ncnn registers `destroy_gpu_instance` via `atexit` and a static holder
/// destructor, but on FreeBSD that late teardown jumps to a wild address and
/// the process dies with SIGSEGV at exit (the official python wheel
/// segfaults identically after any GPU use). Call this after dropping all
/// Nets/Extractors, while the process is still healthy: the atexit handler
/// and holder destructor then see `created == 0` and do nothing.
pub fn destroy_gpu_instance() {
    unsafe { sys::fn_ncnn_destroy_gpu_instance() }
}

/// Human readable device name (e.g. "AMD Radeon Vega ... (RADV ...)").
pub fn device_name(device_index: i32) -> Result<String> {
    let mut buf = [0 as c_char; 256];
    let rc = unsafe {
        sys::fn_ncnn_get_gpu_device_name(device_index, buf.as_mut_ptr(), buf.len() as i32)
    };
    if rc != 0 {
        return Err(Error::Invalid(format!(
            "fn_ncnn_get_gpu_device_name({device_index}) returned {rc}"
        )));
    }
    // The shim NUL-terminates buf (truncating when too short), so from_ptr is
    // safe here. c_char is signed on FreeBSD, hence no byte-slice conversion.
    Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned())
}