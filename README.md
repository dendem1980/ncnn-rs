# ncnn-rust

Native Rust bindings for [ncnn](https://github.com/Tencent/ncnn) with a
Frigate YOLO detector and a PyO3 python bridge, built to replace the ncnn
python wheel on FreeBSD (Vulkan/RADV) with a natively compiled backend.

The detector mirrors the frigate-vulkan `docker/frigate/ncnn.py` plugin
contract 1:1 (device selection, explicit fp16 flags, blob-name parsing,
warm-up probe, fatal `NcnnDeviceLost` on extract failure) and is validated
against it: CPU-vs-Vulkan parity, the (20, 6) detection contract and
multi-thread stability all pass on the real yolov9t-640 model.

## Layout

| crate | what it is |
| --- | --- |
| `crates/ncnn-sys` | raw FFI to the ncnn C API plus a small C++ shim for the GPU enumeration the C API lacks |
| `crates/ncnn-rs` | safe Rust wrapper (Mat/Net/Extractor/GPU, typed errors) |
| `crates/frigate-ncnn` | the detector: config, param parser, yolo-generic post-processing, `detect_raw` |
| `py/frigate-ncnn-py` | PyO3 bridge exposing `frigate_ncnn_py.Detector` to python |

ncnn itself is pinned at tag `20260526` (commit e54f7b1) at `/src/ncnn` and
built natively by `scripts/build_ncnn.sh` into `build/prefix` (flags mirror
the upstream wheel script plus `-DNCNN_C_API=ON`).

## Build and test

```sh
# one-time: build + install ncnn (needs cmake, clang, vulkan-loader)
scripts/build_ncnn.sh

# unit tests (no hardware needed)
cargo test

# hardware integration test (yolov9t-640; skipped when the model is absent)
cargo test -p frigate-ncnn --test integration

# python bridge: release build + install into the frigate venv
scripts/install_so.sh /usr/local/frigate-venv
```

`NCNN_ROOT` points the bindings at an existing ncnn install; without it
`crates/ncnn-sys/build.rs` builds ncnn from `NCNN_SRC` (default `/src/ncnn`)
into its own OUT_DIR.

## Frigate integration

The plugin lives in the frigate tree as
`frigate/detectors/plugins/ncnn_rs.py` (type key `ncnn-rs`), next to the
existing `ncnn` plugin (type key `ncnn`), which is left untouched. Switch a
deployment over by changing the detector type in `config.yml`:

```yaml
detectors:
  ncnn:
    type: ncnn-rs
```

`scripts/install_so.sh` copies the bridge into the venv site-packages as
`frigate_ncnn_py.abi3.so` (abi3-py312: one binary for python >= 3.12).

## Verified on the reference host

Xeon E5-2680 v4 (Broadwell), FreeBSD, RADV VEGA20 + llvmpipe, model
yolov9t-640 (float32 in/out, fp16 off):

* CPU vs Vulkan parity: max abs diff < 1e-2 on the (20, 6) output.
* MT stability: 200/200 bit-identical iterations on BOTH paths with
  `num_threads=4`. The ncnn wheel segfaults (heap corruption in extract) on
  the CPU path with more than one OMP thread; the native build does not.
  The default `num_threads=1` keeps production behavior identical to the
  wheel either way.
* `detect_raw` returns the (20, 6) float32 array frigate expects, with the
  same zero padding, score filter and NMS semantics as `post_process_yolo`.

## Known ncnn bugs on FreeBSD (both affect the official wheel too)

* **Exit teardown segfault.** After any Vulkan use, the process dies with
  SIGSEGV during exit: ncnn tears the instance down from an `atexit` handler
  / static destructor, and the late teardown jumps to a wild address. The
  python wheel reproduces it identically (verified with ncnn 1.0.20261129),
  so production frigate has always crashed at shutdown without anyone
  noticing. Calling `ncnn_rs::gpu::destroy_gpu_instance()` (exposed to the
  shim as `fn_ncnn_destroy_gpu_instance`) while the process is healthy makes
  the late teardown a no-op; the integration test does exactly that. A
  daemon that never calls it still exits the same way the wheel does.
* **CPU multi-thread heap corruption in the wheel.** `num_threads > 1` on
  the CPU path segfaults the wheel even with float32 input; the native build
  is stable (200/200 iterations).
* **Extractor output caching blocks reuse.** `Extractor::extract` runs the
  forward pass only when the requested output blob is empty
  (`blob_mats[output].dims == 0`, net.cpp); otherwise it returns the stored
  blob. A reused extractor therefore returns a stale output for every frame
  after the first (verified: frozen checksum, zero detections on real
  frames). The C API exposes no reset (`Extractor::clear` is C++ only), so
  the detector creates a fresh extractor per frame, matching the python
  plugin and the wheel. This is ncnn's intended single-shot contract, not a
  FreeBSD bug.

Feeding uint8 (elemsize 1) input into a float model corrupts the pool
allocator (SIGBUS in the conv kernels) on every build, wheel included. That
is invalid usage, not a CPU-path bug: frigate always sends float32 for float
models (`input_dtype: float`), and `InputDType::Uint8` is only for
int-quantized models.