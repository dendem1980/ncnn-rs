use std::{
    ffi::{CStr, CString},
    os::unix::ffi::OsStrExt,
    path::Path,
};

use ncnn_sys as sys;

use crate::{
    error::{Error, Result},
    extractor::Extractor,
    option::NetOpt,
};

pub struct Net {
    net: sys::ncnn_net_t,
}

impl Net {
    pub fn new() -> Result<Self> {
        let net = unsafe { sys::ncnn_net_create() };
        if net.is_null() {
            return Err(Error::Invalid("ncnn_net_create returned null".into()));
        }
        Ok(Self { net })
    }

    /// Borrowed view of the Net's option object. Must not outlive the Net.
    pub fn opt(&self) -> NetOpt {
        NetOpt::from_raw(unsafe { sys::ncnn_net_get_option(self.net) })
    }

    /// Selects the Vulkan device. Must be called before load_param/load_model
    /// and before any extractor is created.
    pub fn set_vulkan_device(&self, device_index: i32) {
        unsafe { sys::ncnn_net_set_vulkan_device(self.net, device_index) }
    }

    pub fn load_param(&self, path: &Path) -> Result<()> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| Error::ParamLoad(path.display().to_string()))?;
        let rc = unsafe { sys::ncnn_net_load_param(self.net, c_path.as_ptr()) };
        if rc != 0 {
            return Err(Error::ParamLoad(path.display().to_string()));
        }
        Ok(())
    }

    pub fn load_model(&self, path: &Path) -> Result<()> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| Error::ModelLoad(path.display().to_string()))?;
        let rc = unsafe { sys::ncnn_net_load_model(self.net, c_path.as_ptr()) };
        if rc != 0 {
            return Err(Error::ModelLoad(path.display().to_string()));
        }
        Ok(())
    }

    pub fn input_count(&self) -> i32 {
        unsafe { sys::ncnn_net_get_input_count(self.net) }
    }

    pub fn output_count(&self) -> i32 {
        unsafe { sys::ncnn_net_get_output_count(self.net) }
    }

    pub fn input_name(&self, i: i32) -> Result<String> {
        let ptr = unsafe { sys::ncnn_net_get_input_name(self.net, i) };
        if ptr.is_null() {
            return Err(Error::Invalid(format!(
                "ncnn_net_get_input_name({i}) returned null"
            )));
        }
        Ok(unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned())
    }

    pub fn output_name(&self, i: i32) -> Result<String> {
        let ptr = unsafe { sys::ncnn_net_get_output_name(self.net, i) };
        if ptr.is_null() {
            return Err(Error::Invalid(format!(
                "ncnn_net_get_output_name({i}) returned null"
            )));
        }
        Ok(unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned())
    }

    pub fn create_extractor(&self) -> Result<Extractor> {
        let ex = unsafe { sys::ncnn_extractor_create(self.net) };
        if ex.is_null() {
            return Err(Error::Invalid("ncnn_extractor_create returned null".into()));
        }
        Ok(Extractor::from_raw(ex))
    }
}

impl Drop for Net {
    fn drop(&mut self) {
        if !self.net.is_null() {
            unsafe { sys::ncnn_net_destroy(self.net) }
        }
    }
}