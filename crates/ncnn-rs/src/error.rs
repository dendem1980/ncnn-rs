use std::fmt;

#[derive(Debug)]
pub enum Error {
    /// `ncnn_net_load_param` failed.
    ParamLoad(String),
    /// `ncnn_net_load_model` failed.
    ModelLoad(String),
    /// `ncnn_extractor_input` failed (unknown blob name, shape mismatch...).
    Input(String),
    /// `ncnn_extractor_extract` returned nonzero. The python plugin treats
    /// this as a lost Vulkan device: the device is a process-wide singleton
    /// and only a fresh process can recover, so callers must not paper over
    /// this with empty results.
    DeviceLost(i32),
    /// Anything else (null handle, bad shape, bad argument...).
    Invalid(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::ParamLoad(path) => write!(f, "ncnn: failed to load param {path}"),
            Error::ModelLoad(path) => write!(f, "ncnn: failed to load model {path}"),
            Error::Input(msg) => write!(f, "ncnn: {msg}"),
            Error::DeviceLost(code) => {
                write!(f, "ncnn: extract returned {code} (device lost?)")
            }
            Error::Invalid(msg) => write!(f, "ncnn: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;