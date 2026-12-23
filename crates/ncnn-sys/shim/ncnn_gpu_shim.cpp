// Bridge to ncnn C++ APIs that the ncnn C API (src/c_api.h) does not expose:
// Vulkan GPU enumeration and the exact Mat construction the python bindings
// use. Kept deliberately tiny: only what the Frigate ncnn detector needs to
// mirror the python plugin.
#include <ncnn/platform.h>
#include <ncnn/gpu.h>
#include <ncnn/mat.h>
#include <ncnn/c_api.h>

#include <cstring>

extern "C" {

// Reproduces the python bindings' numpy -> Mat construction (see
// python/src/main.cpp): a 3d Mat borrowing `data`, with cstep set to the
// numpy channel step (w * h elements) instead of ncnn's internal
// alignSize(w * h * elemsize, 16) / elemsize, because the numpy buffer is
// not padded. elempack is 1 like the python path.
ncnn_mat_t fn_ncnn_mat_wrap_numpy_3d(
    int w,
    int h,
    int c,
    void* data,
    size_t elemsize
)
{
    ncnn::Mat* m = new ncnn::Mat(w, h, c, data, elemsize, (ncnn::Allocator*)nullptr);
    m->cstep = (size_t)w * (size_t)h;
    return (ncnn_mat_t)m;
}

int fn_ncnn_get_gpu_count(void)
{
#if defined(NCNN_VULKAN) && NCNN_VULKAN
    return ncnn::get_gpu_count();
#else
    return 0;
#endif
}

int fn_ncnn_get_default_gpu_index(void)
{
#if defined(NCNN_VULKAN) && NCNN_VULKAN
    return ncnn::get_default_gpu_index();
#else
    return -1;
#endif
}

// Tears the Vulkan instance down while the process is still healthy. ncnn
// normally does this from an atexit handler / static destructor, but on
// FreeBSD that late teardown jumps to a wild address (SIGSEGV at exit; the
// official python wheel segfaults the same way). Calling this explicitly
// after dropping all Nets/Extractors makes the atexit handler and the
// instance holder destructor no-ops (created == 0). Idempotent.
void fn_ncnn_destroy_gpu_instance(void)
{
#if defined(NCNN_VULKAN) && NCNN_VULKAN
    ncnn::destroy_gpu_instance();
#endif
}

// Copies the device name into buf, NUL terminated (truncated when too short).
// Returns 0 on success, -1 on error.
int fn_ncnn_get_gpu_device_name(int device_index, char* buf, int buf_len)
{
#if defined(NCNN_VULKAN) && NCNN_VULKAN
    if (buf == nullptr || buf_len <= 0)
        return -1;
    const char* name = ncnn::get_gpu_info(device_index).device_name();
    if (name == nullptr)
        return -1;
    std::strncpy(buf, name, (size_t)buf_len - 1);
    buf[buf_len - 1] = '\0';
    return 0;
#else
    (void)device_index;
    (void)buf;
    (void)buf_len;
    return -1;
#endif
}

} /* extern "C" */