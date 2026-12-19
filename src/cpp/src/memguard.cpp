/**
 * memguard.cpp — Memory info query implementation
 */

#include "memguard.h"

#include <cstdlib>
#include <cstring>
#include <algorithm> // MỚI: hard budget is authoritative.
#include <limits>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#include <sys/resource.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/resource.h>
#endif

// NVML header (optional)
#ifdef __linux__
#include <dlfcn.h>
#endif

namespace pipeline {

struct NVMLFunctions {
    bool available = false;
    void* handle = nullptr;
    // Function pointers (loaded dynamically)
    int (*nvmlInit)(void*) = nullptr;
    int (*nvmlShutdown)(void*) = nullptr;
    int (*nvmlDeviceGetCount)(int*) = nullptr;
    int (*nvmlDeviceGetMemoryInfo)(void*, unsigned long long*, unsigned long long*, unsigned long long*) = nullptr;
};

// Lazy-load NVML
static NVMLFunctions& get_nvml() {
    static NVMLFunctions nvml;
    static bool initialized = false;
    if (initialized) return nvml;
    initialized = true;

#ifdef _WIN32
    nvml.handle = LoadLibraryA("nvml.dll");
#elif defined(__linux__)
    nvml.handle = dlopen("libnvidia-ml.so", RTLD_NOW);
#endif

    if (nvml.handle) {
        nvml.available = true;
        // Functions would be loaded here if needed
    }
    return nvml;
}

MemoryInfo get_memory_info() {
    MemoryInfo info = {-1, -1, -1, -1, -1, -1, 0};

#if defined(_WIN32)
    MEMORYSTATUSEX mem;
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        info.ram_total_mb = static_cast<int64_t>(mem.ullTotalPhys / (1024 * 1024));
        info.ram_available_mb = static_cast<int64_t>(mem.ullAvailPhys / (1024 * 1024));
        info.ram_used_mb = static_cast<int64_t>((mem.ullTotalPhys - mem.ullAvailPhys) / (1024 * 1024));
    }
#elif defined(__linux__)
    struct sysinfo si;
    if (sysinfo(&si) == 0) {
        // SỬA: sysinfo fields are in mem_unit units, not kilobytes.
        info.ram_total_mb = static_cast<int64_t>(si.totalram * si.mem_unit / (1024 * 1024));
        info.ram_available_mb = static_cast<int64_t>(si.freeram * si.mem_unit / (1024 * 1024));
        info.ram_used_mb = info.ram_total_mb - info.ram_available_mb;
    }
#elif defined(__APPLE__)
    // Use sysctl for macOS
    int64_t ram_size = 0;
    size_t len = sizeof(ram_size);
    if (sysctlbyname("hw.memsize", &ram_size, &len, nullptr, 0) == 0) {
        info.ram_total_mb = ram_size / (1024 * 1024);
    }
    // SỬA: process peak RSS is not system availability. Unknown stays -1.
#endif

    // GPU info via NVML (simplified - always -1 if unavailable)
    // Full NVML integration would require dynamic loading
    info.vram_total_mb = -1;
    info.vram_available_mb = -1;
    info.vram_used_mb = -1;
    info.gpu_count = 0;

    return info;
}

int64_t get_available_ram_mb() {
    MemoryInfo info = get_memory_info();
    return info.ram_available_mb;
}

int64_t get_available_vram_mb() {
    // Would query CUDA/NVML here
    return -1;
}

int64_t suggest_chunk_rows(int64_t row_bytes, int64_t target_mb,
                          int64_t min_chunk, int64_t max_chunk) {
    // SỬA: Validate in the core too; callers must not depend on the binding.
    if (row_bytes <= 0 || target_mb <= 0 || min_chunk <= 0 || max_chunk < min_chunk)
        throw std::invalid_argument("positive row/budget and ordered chunk bounds required");
    if (target_mb > std::numeric_limits<int64_t>::max() / (1024 * 1024))
        throw std::overflow_error("target_mb overflows int64 bytes");
    const auto rows = (target_mb * 1024 * 1024) / row_bytes;
    if (rows == 0) throw std::length_error("TaskTooLarge: one row exceeds hard budget");
    return std::min(rows, max_chunk);
}

}  // namespace pipeline
