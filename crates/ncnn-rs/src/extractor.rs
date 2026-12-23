use std::ffi::CString;

use ncnn_sys as sys;

use crate::{
    error::{Error, Result},
    mat::Mat,
};

pub struct Extractor {
    ex: sys::ncnn_extractor_t,
}

impl Extractor {
    pub(crate) fn from_raw(ex: sys::ncnn_extractor_t) -> Self {
        Self { ex }
    }

    /// Feeds an input blob. `mat` (and the buffer it borrows) must stay alive
    /// until [`Extractor::extract`] returns; ncnn does not copy it.
    pub fn input(&self, name: &str, mat: &Mat) -> Result<()> {
        let c_name =
            CString::new(name).map_err(|_| Error::Input(format!("blob name contains NUL: {name}")))?;
        let rc = unsafe { sys::ncnn_extractor_input(self.ex, c_name.as_ptr(), mat.as_raw()) };
        if rc != 0 {
            return Err(Error::Input(format!(
                "extractor.input('{name}') returned {rc}"
            )));
        }
        Ok(())
    }

    /// Runs inference and returns the requested output blob as an owned Mat.
    ///
    /// A nonzero return code is surfaced as [`Error::DeviceLost`]: the python
    /// plugin treats it as a lost Vulkan device and lets the process die so a
    /// fresh one can recover.
    pub fn extract(&self, name: &str) -> Result<Mat> {
        let c_name =
            CString::new(name).map_err(|_| Error::Input(format!("blob name contains NUL: {name}")))?;
        let mut out: sys::ncnn_mat_t = std::ptr::null_mut();
        let rc = unsafe { sys::ncnn_extractor_extract(self.ex, c_name.as_ptr(), &mut out) };
        if rc != 0 {
            return Err(Error::DeviceLost(rc));
        }
        if out.is_null() {
            return Err(Error::DeviceLost(rc));
        }
        Ok(Mat::from_raw_owned(out))
    }
}

impl Drop for Extractor {
    fn drop(&mut self) {
        if !self.ex.is_null() {
            unsafe { sys::ncnn_extractor_destroy(self.ex) }
        }
    }
}