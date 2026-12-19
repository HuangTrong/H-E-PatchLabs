/**
 * memguard_bind.cpp — pybind11 Shim for memory info
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "memguard.h"
#include "binding_contract.h" // MỚI

namespace py = pybind11;

namespace {

constexpr int CPP_API_VERSION = 1;
const char* BUILD_INFO = "pipeline_memguard v1.0";

}  // namespace

py::dict get_memory_info() {
    pipeline::MemoryInfo info;
    { // SỬA: Python dict creation must hold the GIL.
        py::gil_scoped_release release;
        info = pipeline::get_memory_info();
    }

    py::dict result;
    result["ram_total_mb"] = info.ram_total_mb;
    result["ram_available_mb"] = info.ram_available_mb;
    result["ram_used_mb"] = info.ram_used_mb;
    result["vram_total_mb"] = info.vram_total_mb;
    result["vram_available_mb"] = info.vram_available_mb;
    result["vram_used_mb"] = info.vram_used_mb;
    result["gpu_count"] = info.gpu_count;
    // MỚI: Additive status; legacy numeric unknown sentinel remains compatible.
    result["ram_status"] = info.ram_available_mb >= 0 ? "known" : "unknown";
    result["vram_status"] = "unknown";
    return result;
}

int64_t get_available_ram_mb() {
    py::gil_scoped_release release;
    return pipeline::get_available_ram_mb();
}

int64_t get_available_vram_mb() {
    py::gil_scoped_release release;
    return pipeline::get_available_vram_mb();
}

int64_t suggest_chunk_rows(int64_t row_bytes, int64_t target_mb,
                           int64_t min_chunk, int64_t max_chunk) {
    // MỚI: Reject invalid/overflowing budgets before entering the legacy core.
    if (row_bytes <= 0 || target_mb <= 0 || min_chunk <= 0 || max_chunk < min_chunk)
        throw py::value_error("positive row/budget and ordered chunk bounds required");
    if (target_mb > std::numeric_limits<int64_t>::max() / (1024 * 1024))
        throw std::overflow_error("target_mb overflows int64 bytes");
    py::gil_scoped_release release;
    return pipeline::suggest_chunk_rows(row_bytes, target_mb, min_chunk, max_chunk);
}

PYBIND11_MODULE(pipeline_memguard, m) {
    // SỬA (P17/P18/P19 review F1): module-local translator. register_exception installed a
    // GLOBAL std::length_error translator, so wsi_tile errors became TaskTooLarge whenever
    // this module was imported first. Only functions of this module raise TaskTooLarge.
    py::register_local_exception<std::length_error>(m, "TaskTooLarge", PyExc_MemoryError);
    contract::metadata(m); // MỚI
    m.doc() = "Memory info query for RAM/VRAM monitoring (Core/Shim arch)";

    m.attr("cpp_api_version") = CPP_API_VERSION;
    m.attr("build_info") = BUILD_INFO;

    m.def("get_memory_info", &get_memory_info,
          "Get comprehensive memory information.\n\n"
          "Returns:\n"
          "  dict with ram_total_mb, ram_available_mb, ram_used_mb,\n"
          "       vram_total_mb, vram_available_mb, vram_used_mb, gpu_count\n\n"
          "  vram_* = -1 if no GPU available");

    m.def("get_available_ram_mb", &get_available_ram_mb,
          "Get available RAM in MB");

    m.def("get_available_vram_mb", &get_available_vram_mb,
          "Get available VRAM in MiB (-1 when unmeasured)");

    m.def("suggest_chunk_rows", &suggest_chunk_rows,
          "Suggest optimal chunk size based on available memory.\n\n"
          "Args:\n"
          "  row_bytes: bytes per row\n"
          "  target_mb: target memory budget in MB\n"
          "  min_chunk, max_chunk: bounds for result",
          py::arg("row_bytes"), py::arg("target_mb"),
          py::arg("min_chunk") = 1024, py::arg("max_chunk") = 1048576);
}
