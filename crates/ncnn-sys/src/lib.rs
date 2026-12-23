//! Raw FFI bindings to the ncnn C API (`src/c_api.h` of the pinned ncnn
//! release, tag 20260526) plus the small C++ shim that adds Vulkan GPU
//! enumeration, which the C API does not expose.
//!
//! Only the subset the safe `ncnn-rs` crate needs is declared here. Opaque
//! handles are `*mut c_void`; ownership rules are enforced one layer up.
#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void};

pub type ncnn_option_t = *mut c_void;
pub type ncnn_mat_t = *mut c_void;
pub type ncnn_net_t = *mut c_void;
pub type ncnn_extractor_t = *mut c_void;

extern "C" {
    pub fn ncnn_version() -> *const c_char;

    // option api. Options retrieved from a Net (ncnn_net_get_option) are
    // owned by the Net and must not be freed separately.
    pub fn ncnn_option_set_num_threads(opt: ncnn_option_t, num_threads: c_int);
    pub fn ncnn_option_get_num_threads(opt: ncnn_option_t) -> c_int;
    pub fn ncnn_option_set_use_vulkan_compute(opt: ncnn_option_t, enable: c_int);
    pub fn ncnn_option_get_use_vulkan_compute(opt: ncnn_option_t) -> c_int;
    pub fn ncnn_option_set_use_fp16_packed(opt: ncnn_option_t, enable: c_int);
    pub fn ncnn_option_get_use_fp16_packed(opt: ncnn_option_t) -> c_int;
    pub fn ncnn_option_set_use_fp16_storage(opt: ncnn_option_t, enable: c_int);
    pub fn ncnn_option_get_use_fp16_storage(opt: ncnn_option_t) -> c_int;
    pub fn ncnn_option_set_use_fp16_arithmetic(opt: ncnn_option_t, enable: c_int);
    pub fn ncnn_option_get_use_fp16_arithmetic(opt: ncnn_option_t) -> c_int;

    // mat api. External Mats borrow the caller buffer; the allocator argument
    // is NULL (default allocator) like the python bindings use.
    pub fn ncnn_mat_create_external_3d_elem(
        w: c_int,
        h: c_int,
        c: c_int,
        data: *mut c_void,
        elemsize: usize,
        elempack: c_int,
        allocator: *mut c_void,
    ) -> ncnn_mat_t;
    pub fn ncnn_mat_destroy(mat: ncnn_mat_t);
    pub fn ncnn_mat_get_dims(mat: ncnn_mat_t) -> c_int;
    pub fn ncnn_mat_get_w(mat: ncnn_mat_t) -> c_int;
    pub fn ncnn_mat_get_h(mat: ncnn_mat_t) -> c_int;
    pub fn ncnn_mat_get_c(mat: ncnn_mat_t) -> c_int;
    pub fn ncnn_mat_get_elemsize(mat: ncnn_mat_t) -> usize;
    pub fn ncnn_mat_get_elempack(mat: ncnn_mat_t) -> c_int;
    /// Channel step in elements (ncnn stores cstep as
    /// alignSize(w * h * elemsize, 16) / elemsize for 3d Mats).
    pub fn ncnn_mat_get_cstep(mat: ncnn_mat_t) -> usize;
    pub fn ncnn_mat_get_data(mat: ncnn_mat_t) -> *mut c_void;

    // net api
    pub fn ncnn_net_create() -> ncnn_net_t;
    pub fn ncnn_net_destroy(net: ncnn_net_t);
    pub fn ncnn_net_get_option(net: ncnn_net_t) -> ncnn_option_t;
    pub fn ncnn_net_set_vulkan_device(net: ncnn_net_t, device_index: c_int);
    pub fn ncnn_net_load_param(net: ncnn_net_t, path: *const c_char) -> c_int;
    pub fn ncnn_net_load_model(net: ncnn_net_t, path: *const c_char) -> c_int;
    pub fn ncnn_net_get_input_count(net: ncnn_net_t) -> c_int;
    pub fn ncnn_net_get_output_count(net: ncnn_net_t) -> c_int;
    pub fn ncnn_net_get_input_name(net: ncnn_net_t, i: c_int) -> *const c_char;
    pub fn ncnn_net_get_output_name(net: ncnn_net_t, i: c_int) -> *const c_char;

    // extractor api
    pub fn ncnn_extractor_create(net: ncnn_net_t) -> ncnn_extractor_t;
    pub fn ncnn_extractor_destroy(ex: ncnn_extractor_t);
    pub fn ncnn_extractor_input(
        ex: ncnn_extractor_t,
        name: *const c_char,
        mat: ncnn_mat_t,
    ) -> c_int;
    pub fn ncnn_extractor_extract(
        ex: ncnn_extractor_t,
        name: *const c_char,
        mat: *mut ncnn_mat_t,
    ) -> c_int;

    // GPU shim (crates/ncnn-sys/shim/ncnn_gpu_shim.cpp), not part of the
    // upstream ncnn C API.
    pub fn fn_ncnn_get_gpu_count() -> c_int;
    pub fn fn_ncnn_get_default_gpu_index() -> c_int;
    pub fn fn_ncnn_get_gpu_device_name(
        device_index: c_int,
        buf: *mut c_char,
        buf_len: c_int,
    ) -> c_int;
    /// Explicit, idempotent Vulkan teardown. Call after dropping all
    /// Nets/Extractors and before process exit: ncnn's own atexit/destructor
    /// teardown segfaults at exit on FreeBSD (the python wheel too).
    pub fn fn_ncnn_destroy_gpu_instance();
    /// Wraps a numpy-style contiguous buffer as a 3d Mat, reproducing the
    /// python bindings exactly (elempack 1, cstep = w * h elements).
    pub fn fn_ncnn_mat_wrap_numpy_3d(
        w: c_int,
        h: c_int,
        c: c_int,
        data: *mut c_void,
        elemsize: usize,
    ) -> ncnn_mat_t;
}