//! Safe Rust wrapper around the ncnn C API.
//!
//! Ownership rules mirror ncnn:
//! * A [`Mat`] built from an external buffer borrows that buffer; the buffer
//!   must outlive the Mat (and, per the ncnn contract, must stay referenced
//!   through `Extractor::extract`).
//! * A [`Mat`] returned by [`Extractor::extract`] is owned and freed on drop.
//! * [`Net::opt`] hands out a borrowed view of the Net's own option object;
//!   it must not outlive the Net and is never freed by this crate.

pub mod error;
pub mod extractor;
pub mod gpu;
pub mod mat;
pub mod net;
pub mod option;

pub use error::{Error, Result};
pub use extractor::Extractor;
pub use mat::{F32Layout, Mat};
pub use net::Net;
pub use option::NetOpt;

/// ncnn library version string (e.g. "20260526").
pub fn version() -> String {
    unsafe {
        let ptr = ncnn_sys::ncnn_version();
        if ptr.is_null() {
            return String::new();
        }
        std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}