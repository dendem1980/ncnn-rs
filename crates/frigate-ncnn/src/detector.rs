//! Port of the frigate-vulkan `NcnnDetector` (docker/frigate/ncnn.py).
//!
//! Mirrors the python plugin's construction order exactly:
//! 1. `.param` suffix check, `.bin` sibling path
//! 2. Vulkan device enumeration + explicit device selection (with lavapipe
//!    logging), CPU fallback with a warning when no GPU is present
//! 3. explicit fp16 flags (so `use_fp16=False` is a real fp32 path)
//! 4. load_param + load_model, then blob-name parsing
//! 5. warm-up probe inference so a device already lost during weight upload
//!    fails at construction instead of serving empty detections
//!
//! Deliberate deviation from the python plugin: `num_threads` is set
//! explicitly (default 1). The current ncnn wheel segfaults under >1 OMP
//! thread (heap corruption in extract); the python plugin leaves ncnn's
//! default (all physical big cores) in place. Set `num_threads` higher once
//! the native build is proven stable under load.

use std::path::PathBuf;

use ncnn_rs::{gpu, Error, Mat, Net, Result};

use crate::{
    param::parse_blob_names,
    postprocess::{post_process_mat_yolo, Detections},
};

/// Input tensor element type, matching frigate's `InputDTypeEnum`:
/// `"int"` maps to uint8, anything else (`"float"`, `"float_denorm"`) to
/// float32, exactly like the python plugin's
/// `np.uint8 if dtype_value == "int" else np.float32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputDType {
    Uint8,
    Float32,
}

impl InputDType {
    pub fn from_config_value(value: &str) -> Self {
        if value == "int" {
            InputDType::Uint8
        } else {
            InputDType::Float32
        }
    }
}

#[derive(Debug, Clone)]
pub struct DetectorConfig {
    /// Path to the ncnn `.param` file; the `.bin` weights are the sibling
    /// file with the `.bin` extension.
    pub param_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub use_fp16: bool,
    /// Vulkan device index; `None` selects ncnn's highest-scoring GPU.
    pub device: Option<i32>,
    pub input_dtype: InputDType,
    /// OpenMP thread count. Default 1: the ncnn wheel's multi-threaded path
    /// corrupts the heap; keep 1 until the native build is proven stable.
    pub num_threads: i32,
}

impl Default for DetectorConfig {
    fn default() -> Self {
        Self {
            param_path: PathBuf::new(),
            width: 640,
            height: 640,
            use_fp16: false,
            device: None,
            input_dtype: InputDType::Uint8,
            num_threads: 1,
        }
    }
}

/// A contiguous input tensor in (c, h, w) numpy order (the shape the python
/// plugin feeds `ncnn.Mat` after `squeeze(0)`), borrowed. The buffer must
/// outlive the inference call.
pub struct InputView<'a> {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub data: InputData<'a>,
}

pub enum InputData<'a> {
    U8(&'a [u8]),
    F32(&'a [f32]),
}

pub struct Detector {
    net: Net,
    input_name: String,
    output_name: String,
    width: u32,
    height: u32,
}

impl Detector {
    pub fn new(config: &DetectorConfig) -> Result<Self> {
        let param_path = &config.param_path;
        if param_path.extension().and_then(|e| e.to_str()) != Some("param") {
            return Err(Error::Invalid(
                "ncnn: model.path must name an ncnn .param file".into(),
            ));
        }
        let bin_path = param_path.with_extension("bin");

        let net = Net::new()?;
        net.opt().set_num_threads(config.num_threads);

        // Force CPU path when NCNN_FORCE_CPU=1 (e.g. no real GPU, only llvmpipe),
        // matching the review copy of the python plugin.
        let force_cpu = std::env::var("NCNN_FORCE_CPU")
            .map(|v| matches!(v.as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        let gpu_count = if force_cpu { 0 } else { gpu::gpu_count() };
        let use_vulkan = gpu_count > 0;
        net.opt().set_use_vulkan_compute(use_vulkan);
        if !use_vulkan {
            log::warn!("ncnn: no Vulkan GPU found, falling back to CPU");
        } else {
            // mesa-vulkan-drivers installs lavapipe alongside RADV, so a
            // software rasterizer always enumerates next to the real GPU.
            // Logging every device (like the python plugin) keeps a silent
            // fall back onto it visible. Must precede load_param/load_model.
            for index in 0..gpu_count {
                let name = gpu::device_name(index).unwrap_or_default();
                log::info!("ncnn: vulkan device {index}: {name}");
            }
            let device = config.device.unwrap_or_else(gpu::default_gpu_index);
            if device < 0 || device >= gpu_count {
                return Err(Error::Invalid(format!(
                    "ncnn: device {device} out of range, {gpu_count} Vulkan device(s) present"
                )));
            }
            net.set_vulkan_device(device);
            let name = gpu::device_name(device).unwrap_or_default();
            log::info!("ncnn: using vulkan device {device} ({name})");
        }

        // ncnn may select fp16-capable paths by default on a Vulkan device.
        // Set every flag explicitly so use_fp16=False is a real fp32 path,
        // matching the validated CPU/GPU parity configuration on Polaris.
        net.opt().set_use_fp16_packed(config.use_fp16);
        net.opt().set_use_fp16_storage(config.use_fp16);
        net.opt().set_use_fp16_arithmetic(config.use_fp16);

        net.load_param(param_path)?;
        net.load_model(&bin_path)?;
        let (input_name, output_name) = parse_blob_names(param_path)?;
        log::info!(
            "ncnn: loaded {} (vulkan={use_vulkan})",
            param_path.display()
        );

        let detector = Self {
            net,
            input_name,
            output_name,
            width: config.width,
            height: config.height,
        };
        detector.verify_device(config.input_dtype)?;
        Ok(detector)
    }

    /// Warm-up inference: load_model() reports success even when its weight
    /// upload just faulted the GPU, so this is the first point the lost
    /// device is visible.
    fn verify_device(&self, dtype: InputDType) -> Result<()> {
        let elems = 3 * self.height as usize * self.width as usize;
        let result = match dtype {
            InputDType::Uint8 => {
                let probe = vec![0u8; elems];
                self.extract(&InputView {
                    w: self.width as usize,
                    h: self.height as usize,
                    c: 3,
                    data: InputData::U8(&probe),
                })
            }
            InputDType::Float32 => {
                let probe = vec![0f32; elems];
                self.extract(&InputView {
                    w: self.width as usize,
                    h: self.height as usize,
                    c: 3,
                    data: InputData::F32(&probe),
                })
            }
        };
        match result {
            Ok(_) => {
                log::info!("ncnn: device verified with a warm-up inference");
                Ok(())
            }
            Err(err) => {
                log::error!(
                    "ncnn: device already lost at startup, likely a GPU reset during \
                     the weight upload. Check dmesg for 'ring gfx timeout'. ({err})"
                );
                Err(err)
            }
        }
    }

    fn extract(&self, input: &InputView<'_>) -> Result<Mat> {
        // A fresh extractor per frame, matching the python plugin and the
        // ncnn wheel. ncnn's Extractor caches its output blob and only runs
        // the forward pass when that blob is empty (net.cpp: Extractor::
        // extract checks blob_mats[output].dims == 0), so a reused extractor
        // would return a stale output for every frame after the first; the
        // C API exposes no way to clear it (Extractor::clear is C++ only).
        let extractor = self.net.create_extractor()?;
        // ncnn.Mat borrows the caller buffer, so the Mat (and the buffer it
        // borrows) must stay referenced through extract(); both are alive
        // here until the function returns.
        match &input.data {
            InputData::U8(data) => {
                let mat = Mat::external_u8(input.w, input.h, input.c, data);
                extractor.input(&self.input_name, &mat)?;
            }
            InputData::F32(data) => {
                let mat = Mat::external_f32(input.w, input.h, input.c, data);
                extractor.input(&self.input_name, &mat)?;
            }
        }
        // A nonzero extract code is surfaced as Error::DeviceLost: the python
        // plugin treats it as a lost Vulkan device and lets the process die
        // so a fresh one can recover. Never paper over it with empty results.
        extractor.extract(&self.output_name)
    }

    /// Raw inference plus `post_process_yolo` (yolo-generic, single output),
    /// the python plugin's `detect_raw`. The fused Mat scan skips the
    /// intermediate predictions matrix; results are bit-identical to the
    /// matrix path. Returns the (20, 6) float32 detections array.
    pub fn detect_raw(&self, input: &InputView<'_>) -> Result<Detections> {
        let output = self.extract(input)?;
        post_process_mat_yolo(&output, self.width, self.height)
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn input_name(&self) -> &str {
        &self.input_name
    }

    pub fn output_name(&self) -> &str {
        &self.output_name
    }
}