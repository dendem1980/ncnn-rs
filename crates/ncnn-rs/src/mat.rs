use std::ffi::c_void;

use ncnn_sys as sys;

use crate::error::{Error, Result};

/// A 3d ncnn Mat.
///
/// Two flavours, tracked by the `owned` flag:
/// * external (borrowed): wraps a caller buffer, freed implicitly on drop;
/// * owned: returned by [`crate::Extractor::extract`], destroyed on drop.
///
/// The external flavour borrows its buffer: keep the buffer alive until the
/// Mat is done being consumed by an Extractor (ncnn does not copy).
pub struct Mat {
    mat: sys::ncnn_mat_t,
    owned: bool,
}

impl Mat {
    /// Wraps a contiguous float buffer as a (w, h, c) Mat with elemsize 4,
    /// reproducing the python bindings' numpy -> Mat construction (including
    /// cstep = w * h). The buffer must contain at least `w * h * c` floats
    /// and must outlive the returned Mat.
    pub fn external_f32(w: usize, h: usize, c: usize, data: &[f32]) -> Self {
        assert!(data.len() >= w * h * c, "input buffer too small");
        Self::external(w, h, c, data.as_ptr() as *mut c_void, 4)
    }

    /// Same as [`Mat::external_f32`] for uint8 buffers (elemsize 1).
    pub fn external_u8(w: usize, h: usize, c: usize, data: &[u8]) -> Self {
        assert!(data.len() >= w * h * c, "input buffer too small");
        Self::external(w, h, c, data.as_ptr() as *mut c_void, 1)
    }

    fn external(w: usize, h: usize, c: usize, data: *mut c_void, elemsize: usize) -> Self {
        let mat = unsafe {
            sys::fn_ncnn_mat_wrap_numpy_3d(w as i32, h as i32, c as i32, data, elemsize)
        };
        assert!(!mat.is_null(), "fn_ncnn_mat_wrap_numpy_3d returned null");
        Self { mat, owned: false }
    }

    pub(crate) fn from_raw_owned(mat: sys::ncnn_mat_t) -> Self {
        Self { mat, owned: true }
    }

    pub fn as_raw(&self) -> sys::ncnn_mat_t {
        self.mat
    }

    pub fn w(&self) -> usize {
        unsafe { sys::ncnn_mat_get_w(self.mat) as usize }
    }

    pub fn h(&self) -> usize {
        unsafe { sys::ncnn_mat_get_h(self.mat) as usize }
    }

    pub fn c(&self) -> usize {
        unsafe { sys::ncnn_mat_get_c(self.mat) as usize }
    }

    pub fn dims(&self) -> usize {
        unsafe { sys::ncnn_mat_get_dims(self.mat) as usize }
    }

    pub fn elemsize(&self) -> usize {
        unsafe { sys::ncnn_mat_get_elemsize(self.mat) }
    }

    pub fn elempack(&self) -> usize {
        unsafe { sys::ncnn_mat_get_elempack(self.mat) as usize }
    }

    /// Channel step in elements.
    pub fn cstep(&self) -> usize {
        unsafe { sys::ncnn_mat_get_cstep(self.mat) }
    }

    /// Snapshot of the Mat data layout for bulk element access.
    ///
    /// The data pointer stays valid only while the Mat (and its data
    /// buffer) is alive, so the Mat must outlive the layout. Bulk readers
    /// avoid the per-call FFI overhead of [`Mat::get_f32`].
    /// Returns None for a null handle or a non-float Mat.
    pub fn f32_layout(&self) -> Option<F32Layout> {
        if self.mat.is_null() || self.elemsize() != 4 {
            return None;
        }
        Some(F32Layout {
            data: unsafe { sys::ncnn_mat_get_data(self.mat) as *const f32 },
            cstep: self.cstep(),
            w: self.w(),
            // Upper bound on the allocated element count: either all
            // channels at the (possibly padded) channel step, or the dense
            // w * h * c extent. slice_at only rejects truly out-of-range
            // reads; logical addressing never exceeds this.
            len: (self.c() * self.cstep()).max(self.w() * self.h() * self.c()),
        })
    }

    /// Element at channel `c`, row `h`, column `w` of a 2d/3d float Mat.
    ///
    /// For 2d Mats only `c == 0` is valid (the channel step is meaningless
    /// there); [`crate::Predictions::from_mat`] only ever reads c=0 for 2d.
    ///
    /// # Panics
    /// when the Mat is not 2d/3d or not float.
    pub fn get_f32(&self, c: usize, h: usize, w: usize) -> f32 {
        assert!(
            self.dims() == 2 || self.dims() == 3,
            "get_f32 requires a 2d/3d Mat"
        );
        assert_eq!(self.elemsize(), 4, "get_f32 requires elemsize 4");
        assert!(self.dims() == 3 || c == 0, "get_f32 on a 2d Mat requires c == 0");
        unsafe {
            let base = sys::ncnn_mat_get_data(self.mat) as *const f32;
            *base.add(c * self.cstep() + h * self.w() + w)
        }
    }
}

/// Element addressing for a 2d/3d float Mat, as returned by
/// [`Mat::f32_layout`]. Same layout as [`Mat::get_f32`]:
/// offset = c * cstep + h * w + w, but the pointer and strides are
/// captured once, so bulk loops skip the per-element FFI calls.
pub struct F32Layout {
    data: *const f32,
    /// Channel step in elements.
    pub cstep: usize,
    /// Mat width in elements (row stride).
    pub w: usize,
    /// Upper bound on the allocated element count
    /// (max(c * cstep, w * h * c)), for bounds checks.
    len: usize,
}

impl F32Layout {
    /// Element at channel `c`, row `h`, column `w`.
    #[inline]
    pub fn get(&self, c: usize, h: usize, w: usize) -> f32 {
        unsafe { *self.data.add(c * self.cstep + h * self.w + w) }
    }

    /// Element at a flat element offset from the data pointer.
    #[inline]
    pub fn get_at(&self, offset: usize) -> f32 {
        unsafe { *self.data.add(offset) }
    }

    /// Borrow `len` contiguous elements starting at element offset
    /// `offset`. Used by bulk scanners that keep reads cache-friendly.
    ///
    /// # Panics
    /// when `offset + len` runs past the Mat's element count.
    #[inline]
    pub fn slice_at(&self, offset: usize, len: usize) -> &[f32] {
        assert!(
            offset.saturating_add(len) <= self.len,
            "F32Layout::slice_at out of bounds: offset={offset} len={len} total={}",
            self.len
        );
        unsafe { std::slice::from_raw_parts(self.data.add(offset), len) }
    }
}

impl Drop for Mat {
    fn drop(&mut self) {
        if self.owned && !self.mat.is_null() {
            unsafe { sys::ncnn_mat_destroy(self.mat) }
        }
    }
}

/// Convenience: flatten a 3d float Mat into a Vec in (c, h, w) order, the
/// same order the python bindings expose through `np.array(mat)`.
pub fn mat_to_vec_f32_c_hw(mat: &Mat) -> Result<Vec<f32>> {
    if mat.dims() != 3 || mat.elemsize() != 4 {
        return Err(Error::Invalid(
            "mat_to_vec_f32_c_hw requires a 3d float Mat".into(),
        ));
    }
    let (w, h, c) = (mat.w(), mat.h(), mat.c());
    let mut out = Vec::with_capacity(w * h * c);
    for ci in 0..c {
        for hi in 0..h {
            for wi in 0..w {
                out.push(mat.get_f32(ci, hi, wi));
            }
        }
    }
    Ok(out)
}