//! Hardware integration tests against the real yolov9t model.
//!
//! Skipped automatically when the model files are absent. Set
//! `NCNN_MODEL_PARAM` to point at a different `.param` file.
//!
//! What this covers (all in ONE test function on purpose, because the CPU
//! sections toggle the process-global NCNN_FORCE_CPU env var):
//!
//! * CPU vs Vulkan parity with fp32 in/out (max abs diff < 1e-2)
//! * the (20, 6) detection contract on the default device (Vulkan in
//!   production)
//! * MT stability, 200 bit-identical iterations, on BOTH paths with
//!   num_threads=4. The ncnn python wheel segfaults (heap corruption in
//!   extract) on the CPU path with >1 OMP thread; the native build must not.
//!
//! Input is float32 in [0, 1): that is what the python plugin feeds float
//! models. Feeding uint8 (elemsize 1) into a float model is invalid usage and
//! corrupts the pool allocator (SIGBUS in the conv kernels) on every build,
//! wheel included - it is NOT a CPU-path bug.
//!
//! TEARDOWN: ncnn's own atexit/static-destructor Vulkan teardown jumps to a
//! wild address and SIGSEGVs the process at exit on FreeBSD (the official
//! python wheel does exactly the same after any GPU use). The test therefore
//! drops every detector and calls [`frigate_ncnn::gpu::destroy_gpu_instance`]
//! explicitly while the process is healthy, which makes ncnn's late teardown
//! a no-op and lets cargo test exit 0.

use std::path::{Path, PathBuf};

use frigate_ncnn::{
    gpu,
    postprocess::{MAX_DETECTIONS, SCORE_THRESHOLD},
    Detector, DetectorConfig, InputDType, InputData, InputView,
};

const WIDTH: usize = 640;
const HEIGHT: usize = 640;
const CHANNELS: usize = 3;
/// yolov9t-640 is the COCO export: 4 box columns + 80 class columns.
const NUM_CLASSES: usize = 80;
/// Iterations for the bit-identical MT stability check.
const MT_ITERATIONS: usize = 200;

fn model_param() -> Option<PathBuf> {
    let path = PathBuf::from(
        std::env::var("NCNN_MODEL_PARAM").unwrap_or_else(|_| {
            "/usr/local/share/frigate/models/yolov9t-640.ncnn.param".to_string()
        }),
    );
    if path.is_file() && path.with_extension("bin").is_file() {
        Some(path)
    } else {
        None
    }
}

fn config(param: &Path, num_threads: i32) -> DetectorConfig {
    DetectorConfig {
        param_path: param.to_path_buf(),
        width: WIDTH as u32,
        height: HEIGHT as u32,
        use_fp16: false,
        device: None,
        input_dtype: InputDType::Float32,
        num_threads,
    }
}

/// Deterministic pseudo-random 640x640x3 float32 frame in [0, 1), the kind
/// of normalized tensor the python plugin feeds the native path (LCG, no deps).
fn test_frame() -> Vec<f32> {
    let mut state = 0x12345678u32;
    (0..CHANNELS * HEIGHT * WIDTH)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32) / 16777216.0
        })
        .collect()
}

fn input_view(frame: &[f32]) -> InputView<'_> {
    InputView {
        w: WIDTH,
        h: HEIGHT,
        c: CHANNELS,
        data: InputData::F32(frame),
    }
}

/// Asserts the (20, 6) contract: zero padded, kept rows carry a class index
/// and a score above the 0.4 filter, boxes ordered. Coordinates are NOT
/// clamped to [0, 1]: like the python path, the model may emit boxes partly
/// outside the frame.
fn check_shape(detections: &[[f32; 6]; 20], num_classes: usize) -> usize {
    assert_eq!(detections.len(), MAX_DETECTIONS);
    let mut kept = 0;
    for row in detections {
        if row[1] > 0.0 {
            kept += 1;
            assert!(row[1] > SCORE_THRESHOLD, "kept score below threshold: {row:?}");
            assert!(
                (row[0] as usize) < num_classes,
                "class id out of range: {row:?}"
            );
            assert!(row[4] >= row[2] && row[5] >= row[3], "box inverted: {row:?}");
        } else {
            assert_eq!(row, &[0.0; 6], "padding rows must be zero: {row:?}");
        }
    }
    kept
}

/// Runs `iters` inferences on the same detector/input and requires every
/// result to be bit-identical to the first one.
fn mt_stability(
    det: &Detector,
    frame: &[f32],
    iters: usize,
    path: &str,
) {
    let first = det.detect_raw(&input_view(frame)).expect("inference failed");
    for i in 1..iters {
        let next = det
            .detect_raw(&input_view(frame))
            .unwrap_or_else(|e| panic!("{path} iteration {i} failed: {e}"));
        assert_eq!(
            next, first,
            "{path} iteration {i} diverged from iteration 0 (heap corruption?)"
        );
    }
    eprintln!("MT stability ({path}): {iters}/{iters} iterations identical");
}

#[test]
fn model_integration() {
    let Some(param) = model_param() else {
        eprintln!("skipping: yolov9t model not found (set NCNN_MODEL_PARAM)");
        return;
    };
    let frame = test_frame();

    // --- CPU reference run (NCNN_FORCE_CPU is what the python plugin
    // honours too; it must be set while the detector is constructed). ---
    std::env::set_var("NCNN_FORCE_CPU", "1");
    let cpu = Detector::new(&config(&param, 1)).expect("CPU detector failed to construct");
    std::env::remove_var("NCNN_FORCE_CPU");
    let cpu_out = cpu.detect_raw(&input_view(&frame)).expect("CPU inference failed");
    let cpu_kept = check_shape(&cpu_out, NUM_CLASSES);
    eprintln!("CPU path: kept={cpu_kept}");

    // --- Vulkan run on the default device, fp32 (use_fp16=false). ---
    let gpu_det = Detector::new(&config(&param, 1)).expect("detector failed to construct");
    let gpu_out = gpu_det.detect_raw(&input_view(&frame)).expect("inference failed");
    let gpu_kept = check_shape(&gpu_out, NUM_CLASSES);
    eprintln!("GPU path: kept={gpu_kept}");

    // --- CPU vs Vulkan parity: fp32 everywhere, max abs diff < 1e-2. ---
    let mut max_diff = 0.0f32;
    for (c, g) in cpu_out.iter().zip(gpu_out.iter()) {
        for (cv, gv) in c.iter().zip(g.iter()) {
            max_diff = max_diff.max((cv - gv).abs());
        }
    }
    eprintln!("CPU vs GPU max abs diff: {max_diff}");
    assert!(
        max_diff < 1e-2,
        "CPU/GPU parity broken, max abs diff {max_diff}"
    );

    // --- MT stability with num_threads=4 on both paths. The wheel dies on
    // the CPU path here (heap corruption in extract); the native build must
    // be stable, and the Vulkan path was already proven stable. ---
    std::env::set_var("NCNN_FORCE_CPU", "1");
    let cpu_mt = Detector::new(&config(&param, 4)).expect("CPU MT detector failed");
    std::env::remove_var("NCNN_FORCE_CPU");
    mt_stability(&cpu_mt, &frame, MT_ITERATIONS, "CPU num_threads=4");

    let gpu_mt = Detector::new(&config(&param, 4)).expect("GPU MT detector failed");
    mt_stability(&gpu_mt, &frame, MT_ITERATIONS, "Vulkan num_threads=4");

    // --- Explicit teardown while the process is healthy (see module docs):
    // drop every detector first, then destroy the Vulkan instance so ncnn's
    // atexit/destructor teardown becomes a no-op. ---
    drop((cpu, gpu_det, cpu_mt, gpu_mt));
    gpu::destroy_gpu_instance();
}