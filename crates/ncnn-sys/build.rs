use std::{env, path::{Path, PathBuf}, process::Command};

fn main() {
    println!("cargo:rerun-if-env-changed=NCNN_ROOT");
    println!("cargo:rerun-if-env-changed=NCNN_SRC");
    // Without these, the presence of any rerun-if-* directive would stop
    // cargo from re-running the script on shim edits.
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=shim/ncnn_gpu_shim.cpp");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let prefix = match env::var("NCNN_ROOT").ok().filter(|s| !s.trim().is_empty()) {
        Some(root) => PathBuf::from(root),
        None => build_from_source(&out_dir),
    };

    let lib_dir = prefix.join("lib");
    let has_static = lib_dir.join("libncnn.a").exists();
    let has_shared = lib_dir.join("libncnn.so").exists();
    if !has_static && !has_shared {
        panic!(
            "NCNN_ROOT={} has no libncnn; run scripts/build_ncnn.sh or set NCNN_SRC",
            prefix.display()
        );
    }
    let include_dir = prefix.join("include");

    // The ncnn C API lacks Vulkan device enumeration (get_gpu_count,
    // get_default_gpu_index, get_gpu_info), so compile a small C++ shim
    // against the ncnn C++ headers and archive it as a static lib.
    let shim_obj = out_dir.join("ncnn_gpu_shim.o");
    let shim_lib = out_dir.join("libncnn_gpu_shim.a");
    let status = Command::new("clang++")
        .args([
            "-O2",
            "-std=c++17",
            "-I",
            include_dir.to_str().unwrap(),
            "-c",
            manifest_dir
                .join("shim")
                .join("ncnn_gpu_shim.cpp")
                .to_str()
                .unwrap(),
            "-o",
            shim_obj.to_str().unwrap(),
        ])
        .status()
        .expect("failed to run clang++ for the ncnn GPU shim");
    assert!(status.success(), "clang++ failed building the ncnn GPU shim");
    let status = Command::new("ar")
        .args(["rcs", shim_lib.to_str().unwrap(), shim_obj.to_str().unwrap()])
        .status()
        .expect("failed to run ar for the ncnn GPU shim");
    assert!(status.success(), "ar failed archiving the ncnn GPU shim");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=ncnn_gpu_shim");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    // The Vulkan loader (libvulkan.so) lives in /usr/local/lib on FreeBSD,
    // which is not in the default linker search path. pyo3-build-config adds
    // it for the python library, but non-python targets (tests, bins) linking
    // ncnn-sys need it explicitly or `-lvulkan` fails to resolve.
    println!("cargo:rustc-link-search=native=/usr/local/lib");
    if has_static {
        // Static link order matters: libncnn.a first, then the glslang stack
        // it pulls in for runtime SPIR-V compilation of the Vulkan shaders.
        for lib in [
            "ncnn",
            "glslang-default-resource-limits",
            "glslang",
            "SPIRV",
            "MachineIndependent",
            "GenericCodeGen",
            "OSDependent",
        ] {
            println!("cargo:rustc-link-lib=static={lib}");
        }
    } else {
        // System shared ncnn (e.g. FreeBSD's misc/ncnn at /usr/local): the
        // glslang/SPIRV stack and the Vulkan loader are libncnn.so's own
        // dependencies, so link it dynamically instead of the static stack.
        println!("cargo:rustc-link-lib=dylib=ncnn");
    }
    println!("cargo:rustc-link-lib=vulkan");
    // ncnn is built with OpenMP (NCNN_OPENMP=ON); the static archive
    // references omp_* and kmp_* symbols provided by LLVM's libomp, which
    // must follow it so the linker can resolve them. The shared library
    // carries the same dependency itself; listing it here too is harmless.
    println!("cargo:rustc-link-lib=dylib=omp");
    println!("cargo:rustc-link-lib=c++");
    println!("cargo:rustc-link-lib=m");
}

/// Builds ncnn from source with the same flags as
/// frigate-vulkan/docker/scripts/build_ncnn_wheel.sh (plus the C API), into
/// OUT_DIR. Used when NCNN_ROOT is not set.
fn build_from_source(out_dir: &Path) -> PathBuf {
    let src = PathBuf::from(env::var("NCNN_SRC").unwrap_or_else(|_| "/src/ncnn".to_string()));
    if !src.join("CMakeLists.txt").exists() {
        panic!(
            "ncnn source not found at {}; set NCNN_SRC or NCNN_ROOT",
            src.display()
        );
    }
    let build_dir = out_dir.join("ncnn-build");
    let prefix = out_dir.join("ncnn-prefix");
    let jobs = std::process::Command::new("sysctl")
        .args(["-n", "hw.ncpu"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "4".to_string());

    let status = Command::new("cmake")
        .args([
            "-S",
            src.to_str().unwrap(),
            "-B",
            build_dir.to_str().unwrap(),
            &format!("-DCMAKE_INSTALL_PREFIX={}", prefix.display()),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DNCNN_VULKAN=ON",
            "-DNCNN_BUILD_EXAMPLES=OFF",
            "-DNCNN_BUILD_TOOLS=OFF",
            "-DNCNN_C_API=ON",
        ])
        .status();
    assert!(
        status.map(|s| s.success()).unwrap_or(false),
        "cmake configure of ncnn failed"
    );
    let status = Command::new("cmake")
        .args([
            "--build",
            build_dir.to_str().unwrap(),
            "-j",
            &jobs,
        ])
        .status();
    assert!(
        status.map(|s| s.success()).unwrap_or(false),
        "cmake build of ncnn failed"
    );
    let status = Command::new("cmake")
        .args(["--install", build_dir.to_str().unwrap()])
        .status();
    assert!(
        status.map(|s| s.success()).unwrap_or(false),
        "cmake install of ncnn failed"
    );
    prefix
}