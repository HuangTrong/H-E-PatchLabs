#pragma once

/**
 * memguard.h — Memory info query for RAM/VRAM monitoring
 *
 * ARCHITECTURE: Core layer (no pybind11).
 *
 * PLATFORM SUPPORT:
 *   • Linux: sysinfo() system call.
 *   • Windows: GlobalMemoryStatusEx API.
 *   • macOS: sysctlbyname.
 *
 * GPU SUPPORT:
 *   • NVML (nvidia-ml-py3) for CUDA GPUs.
 *   • If no GPU: vram_* fields = -1, gpu_count = 0.
 *
 * OUTPUT:
 *   Returns MemoryInfo struct with RAM and VRAM stats.
 *   Shim wraps this in a Python dict.
 */

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace pipeline {

struct MemoryInfo {
    int64_t ram_total_mb;
    int64_t ram_available_mb;
    int64_t ram_used_mb;
    int64_t vram_total_mb;
    int64_t vram_available_mb;
    int64_t vram_used_mb;
    int32_t gpu_count;
};

/**
 * Get comprehensive memory information.
 *
 * @return MemoryInfo with RAM and VRAM statistics.
 *         vram_* = -1 and gpu_count = 0 if no GPU available.
 */
MemoryInfo get_memory_info();

/**
 * Get available RAM in MB.
 * Convenience wrapper.
 */
int64_t get_available_ram_mb();

/**
 * Get available VRAM in MiB (-1 if unmeasured; never an admission budget).
 */
int64_t get_available_vram_mb();

/**
 * Suggest optimal chunk size based on available memory.
 *
 * @param row_bytes  Bytes per row (e.g., dim * sizeof(float)).
 * @param target_mb  Target memory budget in MB.
 * @param min_chunk  Preferred minimum rows; hard budget takes precedence.
 * @param max_chunk  Maximum chunk rows.
 * @return Positive rows <= max_chunk fitting the hard budget; throws if none fit.
 */
int64_t suggest_chunk_rows(int64_t row_bytes, int64_t target_mb,
                          int64_t min_chunk = 1024, int64_t max_chunk = 1024 * 1024);

}  // namespace pipeline
