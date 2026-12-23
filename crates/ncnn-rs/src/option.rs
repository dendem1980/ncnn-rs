use ncnn_sys as sys;

/// Borrowed view of a Net's option object. Never frees the underlying
/// `ncnn_option_t`; the Net owns it.
#[derive(Clone, Copy)]
pub struct NetOpt(sys::ncnn_option_t);

impl NetOpt {
    pub(crate) fn from_raw(opt: sys::ncnn_option_t) -> Self {
        Self(opt)
    }

    pub fn set_num_threads(&self, num_threads: i32) {
        unsafe { sys::ncnn_option_set_num_threads(self.0, num_threads) }
    }

    pub fn num_threads(&self) -> i32 {
        unsafe { sys::ncnn_option_get_num_threads(self.0) }
    }

    pub fn set_use_vulkan_compute(&self, enable: bool) {
        unsafe { sys::ncnn_option_set_use_vulkan_compute(self.0, i32::from(enable)) }
    }

    pub fn use_vulkan_compute(&self) -> bool {
        unsafe { sys::ncnn_option_get_use_vulkan_compute(self.0) != 0 }
    }

    pub fn set_use_fp16_packed(&self, enable: bool) {
        unsafe { sys::ncnn_option_set_use_fp16_packed(self.0, i32::from(enable)) }
    }

    pub fn use_fp16_packed(&self) -> bool {
        unsafe { sys::ncnn_option_get_use_fp16_packed(self.0) != 0 }
    }

    pub fn set_use_fp16_storage(&self, enable: bool) {
        unsafe { sys::ncnn_option_set_use_fp16_storage(self.0, i32::from(enable)) }
    }

    pub fn use_fp16_storage(&self) -> bool {
        unsafe { sys::ncnn_option_get_use_fp16_storage(self.0) != 0 }
    }

    pub fn set_use_fp16_arithmetic(&self, enable: bool) {
        unsafe { sys::ncnn_option_set_use_fp16_arithmetic(self.0, i32::from(enable)) }
    }

    pub fn use_fp16_arithmetic(&self) -> bool {
        unsafe { sys::ncnn_option_get_use_fp16_arithmetic(self.0) != 0 }
    }
}