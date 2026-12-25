//! Python bridge (PyO3) for the frigate-ncnn Rust detector.
//!
//! Exposes a `Detector` class whose `detect_raw` mirrors the frigate-vulkan
//! python plugin's contract: it takes a contiguous (c, h, w) uint8 or
//! float32 array (the batch dim already squeezed by the python side) and
//! returns the (20, 6) float32 detections array.

use std::path::PathBuf;

use frigate_ncnn::postprocess::{DETECTION_WIDTH, MAX_DETECTIONS};
use frigate_ncnn::{Detector, DetectorConfig, InputDType, InputData, InputView};
use numpy::{
    dtype, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray3,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::{
    create_exception,
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
};

create_exception!(
    frigate_ncnn_py,
    NcnnDeviceLost,
    pyo3::exceptions::PyRuntimeError
);

const INPUT_TYPE_ERR: &str = "ncnn: input must be a 3d uint8 or float32 numpy array";

/// Maps a Rust detector error onto the python exception surface: a lost
/// device must kill the process (frigate restarts it with a fresh device),
/// everything else is a configuration/load error.
fn to_pyerr(err: frigate_ncnn::Error) -> PyErr {
    match err {
        frigate_ncnn::Error::DeviceLost(_) => NcnnDeviceLost::new_err(err.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

// unsendable: ncnn handles are process-bound raw pointers; the detector must
// stay on the thread that created it (frigate runs detection single-threaded).
#[pyclass(module = "frigate_ncnn_py", unsendable, name = "Detector")]
struct PyDetector {
    inner: Detector,
}

#[pymethods]
impl PyDetector {
    /// `param_path`: ncnn `.param` file (the `.bin` weights are its sibling).
    /// `input_dtype`: frigate's InputDTypeEnum value ("int" -> uint8,
    /// "float"/"float_denorm" -> float32). `num_threads` defaults to 1: the
    /// ncnn wheel's multi-threaded path corrupts the heap; raise it only once
    /// the native build is proven stable under load.
    #[new]
    #[pyo3(signature = (param_path, width, height, use_fp16 = false, device = None, input_dtype = "int", num_threads = 1))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        param_path: &str,
        width: u32,
        height: u32,
        use_fp16: bool,
        device: Option<i32>,
        input_dtype: &str,
        num_threads: i32,
    ) -> PyResult<Self> {
        let config = DetectorConfig {
            param_path: PathBuf::from(param_path),
            width,
            height,
            use_fp16,
            device,
            input_dtype: InputDType::from_config_value(input_dtype),
            num_threads,
        };
        let inner = Detector::new(&config).map_err(to_pyerr)?;
        Ok(Self { inner })
    }

    /// Raw inference + yolo-generic post-processing. `tensor_input` must be
    /// a contiguous 3d (c, h, w) uint8 or float32 array; the python plugin
    /// squeezes the batch dim and calls `np.ascontiguousarray` beforehand.
    fn detect_raw<'py>(
        &self,
        py: Python<'py>,
        tensor_input: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        // Dtype dispatch through the array's dtype object: probing with a
        // typed extract would build and discard a PyErr on every call for
        // the non-matching dtype (frigate always feeds float32 here). The
        // typed extracts below still enforce 3d + C-contiguity.
        let untyped = tensor_input
            .cast::<PyUntypedArray>()
            .map_err(|_| PyTypeError::new_err(INPUT_TYPE_ERR))?;
        let arr_dtype = untyped.dtype();
        // Each branch keeps the borrowed array alive until detect returns,
        // like ncnn.Mat borrowing numpy storage through extract().
        if arr_dtype.is_equiv_to(&dtype::<u8>(py)) {
            let arr = tensor_input
                .extract::<PyReadonlyArray3<u8>>()
                .map_err(|_| PyValueError::new_err("ncnn: input array must be a 3d uint8 array"))?;
            let shape = arr.shape();
            let data = arr
                .as_slice()
                .map_err(|_| PyValueError::new_err("ncnn: input array must be C-contiguous"))?;
            let input = InputView {
                w: shape[2],
                h: shape[1],
                c: shape[0],
                data: InputData::U8(data),
            };
            return self.finish_detect(py, &input);
        }
        if arr_dtype.is_equiv_to(&dtype::<f32>(py)) {
            let arr = tensor_input
                .extract::<PyReadonlyArray3<f32>>()
                .map_err(|_| PyValueError::new_err("ncnn: input array must be a 3d float32 array"))?;
            let shape = arr.shape();
            let data = arr
                .as_slice()
                .map_err(|_| PyValueError::new_err("ncnn: input array must be C-contiguous"))?;
            let input = InputView {
                w: shape[2],
                h: shape[1],
                c: shape[0],
                data: InputData::F32(data),
            };
            return self.finish_detect(py, &input);
        }
        Err(PyTypeError::new_err(INPUT_TYPE_ERR))
    }

    #[getter]
    fn width(&self) -> u32 {
        self.inner.width()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height()
    }

    #[getter]
    fn input_name(&self) -> &str {
        self.inner.input_name()
    }

    #[getter]
    fn output_name(&self) -> &str {
        self.inner.output_name()
    }
}

impl PyDetector {
    /// Shared tail of the dtype dispatch: run inference and build the
    /// (20, 6) float32 output array. Not exposed to python (takes a Rust
    /// only argument).
    fn finish_detect<'py>(
        &self,
        py: Python<'py>,
        input: &InputView<'_>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let detections = self.inner.detect_raw(input).map_err(to_pyerr)?;
        // One flat allocation reshaped to (20, 6), instead of 20 per-row
        // Vecs copied into the numpy buffer.
        let flat: Vec<f32> = detections.iter().flatten().copied().collect();
        let arr = PyArray1::from_vec(py, flat);
        arr.reshape((MAX_DETECTIONS, DETECTION_WIDTH))
            .map_err(|e| PyValueError::new_err(format!("ncnn: cannot build output array: {e}")))
    }
}

/// ncnn library version string (e.g. "20260526").
#[pyfunction]
fn version() -> String {
    ncnn_rs::version()
}

/// Number of Vulkan devices ncnn can see (0 on a CPU-only build).
#[pyfunction]
fn gpu_count() -> i32 {
    ncnn_rs::gpu::gpu_count()
}

/// Name of Vulkan device `index` (empty string when unavailable).
#[pyfunction]
fn gpu_device_name(index: i32) -> String {
    ncnn_rs::gpu::device_name(index).unwrap_or_default()
}

#[pymodule]
fn frigate_ncnn_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDetector>()?;
    m.add("NcnnDeviceLost", m.py().get_type::<NcnnDeviceLost>())?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_count, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_device_name, m)?)?;
    // Forward Rust log records (device selection, warm-up) to python logging.
    // init() panics if a logger is already installed; skip in that case.
    let _ = pyo3_log::try_init();
    Ok(())
}