//! Frigate detector backend on ncnn (CPU/Vulkan), ported 1:1 from the
//! frigate-vulkan `docker/frigate/ncnn.py` plugin contract:
//!
//! * device selection and fp16 flags exactly like `NcnnDetector.__init__`
//! * warm-up probe on construction so a lost device fails fast
//! * `detect_raw` = raw inference + `post_process_yolo` (yolo-generic)
//! * a nonzero extract code is fatal ([`ncnn_rs::Error::DeviceLost`]), never
//!   an empty result
#![deny(unsafe_code)]

pub mod detector;
pub mod param;
pub mod postprocess;

pub use detector::{Detector, DetectorConfig, InputDType, InputData, InputView};
pub use ncnn_rs::gpu;
pub use ncnn_rs::{Error, Result};
pub use postprocess::Detections;