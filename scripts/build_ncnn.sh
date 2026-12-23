#!/bin/sh
# Build ncnn natively on FreeBSD with Vulkan support.
# Flags mirror frigate-vulkan/docker/scripts/build_ncnn_wheel.sh plus the
# C API needed by the Rust bindings. Pinned source: ncnn tag 20260526
# (commit e54f7b1) at /src/ncnn.
set -eu

NCNN_SRC="${NCNN_SRC:-/src/ncnn}"
BUILD_DIR="${BUILD_DIR:-/root/ncnn-rust/build/ncnn}"
PREFIX="${PREFIX:-/root/ncnn-rust/build/prefix}"

cmake -S "$NCNN_SRC" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DNCNN_VULKAN=ON \
    -DNCNN_BUILD_EXAMPLES=OFF \
    -DNCNN_BUILD_TOOLS=OFF \
    -DNCNN_C_API=ON \
    -DCMAKE_INSTALL_PREFIX="$PREFIX"

cmake --build "$BUILD_DIR" -j "$(sysctl -n hw.ncpu)"
cmake --install "$BUILD_DIR"
echo "ncnn installed to $PREFIX"