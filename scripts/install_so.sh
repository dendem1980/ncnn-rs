#!/bin/sh
# Install the frigate_ncnn_py bridge into a frigate venv's site-packages.
#
# Usage: scripts/install_so.sh [VENV_DIR]
# Default VENV_DIR: /usr/local/frigate-venv (production).
#
# Builds the release cdylib if needed and copies it as
# frigate_ncnn_py.abi3.so (abi3-py312: one binary for python >= 3.12).
set -eu

REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
VENV_DIR=${1:-/usr/local/frigate-venv}

cd "$REPO_DIR"
cargo build --release -p frigate-ncnn-py

SO=target/release/libfrigate_ncnn_py.so
if [ ! -f "$SO" ]; then
    echo "build failed: $SO not found" >&2
    exit 1
fi

SITE_PACKAGES=$("$VENV_DIR/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
install -m 0755 "$SO" "$SITE_PACKAGES/frigate_ncnn_py.abi3.so"
echo "installed $SITE_PACKAGES/frigate_ncnn_py.abi3.so"

# version() never touches Vulkan, so it exits cleanly. gpu_count() does, and
# ncnn's Vulkan teardown SIGSEGVs the process at exit on FreeBSD (the official
# wheel does the same); a 139 from the second check is expected, not a failure.
"$VENV_DIR/bin/python" -c 'import frigate_ncnn_py; print("ncnn", frigate_ncnn_py.version())'
gpu_rc=0
"$VENV_DIR/bin/python" -c 'import frigate_ncnn_py; print("gpus", frigate_ncnn_py.gpu_count())' || gpu_rc=$?
if [ "$gpu_rc" -eq 139 ]; then
    echo "note: gpu enumeration hit the known ncnn exit teardown segfault (139); install is fine"
elif [ "$gpu_rc" -ne 0 ]; then
    echo "gpu check failed with rc $gpu_rc" >&2
    exit "$gpu_rc"
fi