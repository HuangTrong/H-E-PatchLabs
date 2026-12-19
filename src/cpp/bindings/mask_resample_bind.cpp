/**
 * mask_resample_bind.cpp — pybind11 Shim for the 03b tissue-mask BICUBIC passes (MỚI, P09 F-09)
 *
 * ARCHITECTURE: Shim layer (pybind11 only).  Every argument is validated while holding the
 * GIL (exact dtype, rank, shape, tap ranges, writable C-contiguous output); the integer math
 * of the core then runs with the GIL released.  Port of src/utils/grid_tissue_mask.py
 * (block engine); byte parity with it is a test contract, not an assumption.
 */

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <string>

#include "binding_contract.h"
#include "mask_resample.h"

namespace py = pybind11;

namespace {

constexpr int CPP_API_VERSION = 1;
const char* BUILD_INFO = "pipeline_mask_resample v1.0 (P09 F-09)";

py::array_t<uint8_t, py::array::c_style> writable_out(py::handle out, std::initializer_list<int64_t> shape,
                                                      const char* name) {
    if (!py::isinstance<py::array>(out)) throw py::type_error(std::string(name) + " must be a numpy array");
    auto array = py::reinterpret_borrow<py::array>(out);
    if (!array.dtype().is(py::dtype::of<uint8_t>())) throw py::type_error(std::string(name) + " has wrong dtype");
    // The output is written in place: a converted/contiguous copy would silently drop the result.
    if (!(array.flags() & py::array::c_style)) throw py::value_error(std::string(name) + " must be C-contiguous");
    if (!array.writeable()) throw py::value_error(std::string(name) + " must be writeable");
    if (array.ndim() != static_cast<py::ssize_t>(shape.size()))
        throw py::value_error(std::string(name) + " has wrong rank");
    py::ssize_t axis = 0;
    for (auto dimension : shape) {
        if (array.shape(axis++) != dimension) throw py::value_error(std::string(name) + " has wrong shape");
    }
    return py::reinterpret_borrow<py::array_t<uint8_t, py::array::c_style>>(array);
}

int checked_threads(int threads) {
    if (threads < 1 || threads > 64) throw py::value_error("threads must be in [1, 64]");
    return threads;
}

}  // namespace

void hresample_u8(py::handle src_input, py::handle bounds_input, py::handle coeffs_input,
                  py::handle out_input, int threads) {
    auto src = contract::checked_array<uint8_t>(src_input, 3, "src");
    auto bounds = contract::checked_array<int64_t>(bounds_input, 2, "bounds");
    auto coeffs = contract::checked_array<int32_t>(coeffs_input, 2, "coeffs");
    const int64_t n = src.shape(0);
    const int64_t width = src.shape(1);
    if (src.shape(2) != 3) throw py::value_error("src must be shaped (n, width, 3)");
    const int64_t out_width = bounds.shape(0);
    if (bounds.shape(1) != 2 || coeffs.shape(0) != out_width)
        throw py::value_error("bounds must be (out_width, 2) and coeffs (out_width, ksize)");
    const int64_t ksize = coeffs.shape(1);
    contract::checked_size({n, out_width, 3}, sizeof(uint8_t));
    auto out = writable_out(out_input, {n, out_width, 3}, "out");
    const int64_t* b = bounds.data();
    for (int64_t j = 0; j < out_width; ++j) {
        const int64_t first = b[2 * j];
        const int64_t taps = b[2 * j + 1];
        if (first < 0 || taps < 0 || taps > ksize || first > width - taps)
            throw py::value_error("bounds select taps outside the source row");
    }
    checked_threads(threads);
    const uint8_t* s = src.data();
    const int32_t* k = coeffs.data();
    uint8_t* o = out.mutable_data();
    {
        py::gil_scoped_release release;
        pipeline::mask::hresample_u8(s, n, width, width * 3, b, k, out_width, ksize, o, threads);
    }
}

void vresample_u8(py::handle live_input, py::handle ymin_input, py::handle counts_input,
                  py::handle coeffs_input, int64_t lo, py::handle out_input, int threads) {
    auto live = contract::checked_array<uint8_t>(live_input, 2, "live");
    auto ymin = contract::checked_array<int64_t>(ymin_input, 1, "ymin");
    auto counts = contract::checked_array<int64_t>(counts_input, 1, "counts");
    auto coeffs = contract::checked_array<int32_t>(coeffs_input, 2, "coeffs");
    const int64_t live_rows = live.shape(0);
    const int64_t row_len = live.shape(1);
    const int64_t m = ymin.shape(0);
    if (counts.shape(0) != m || coeffs.shape(0) != m)
        throw py::value_error("ymin, counts and coeffs must describe the same output rows");
    const int64_t ksize = coeffs.shape(1);
    auto out = writable_out(out_input, {m, row_len}, "out");
    const int64_t* y = ymin.data();
    const int64_t* c = counts.data();
    for (int64_t i = 0; i < m; ++i) {
        const int64_t first = y[i] - lo;
        if (c[i] < 0 || c[i] > ksize || first < 0 || first > live_rows - c[i])
            throw py::value_error("taps select rows outside the live ring");
    }
    checked_threads(threads);
    const uint8_t* l = live.data();
    const int32_t* k = coeffs.data();
    uint8_t* o = out.mutable_data();
    {
        py::gil_scoped_release release;
        pipeline::mask::vresample_u8(l, live_rows, row_len, y, c, k, ksize, m, lo, o, threads);
    }
}

int accumulator_bits(py::handle coeffs_input, py::handle counts_input) {
    auto coeffs = contract::checked_array<int32_t>(coeffs_input, 2, "coeffs");
    auto counts = contract::checked_array<int64_t>(counts_input, 1, "counts");
    if (counts.shape(0) != coeffs.shape(0)) throw py::value_error("one tap count per coefficient row");
    const int64_t ksize = coeffs.shape(1);
    const int64_t* c = counts.data();
    for (int64_t i = 0; i < counts.shape(0); ++i) {
        if (c[i] < 0 || c[i] > ksize) throw py::value_error("tap count outside the coefficient row");
    }
    return pipeline::mask::accumulator_bits(coeffs.data(), c, 1, coeffs.shape(0), ksize);
}

PYBIND11_MODULE(pipeline_mask_resample, m) {
    contract::metadata(m);
    m.doc() = "Exact fixed-point BICUBIC passes of the 03b tissue-mask engine (Core/Shim arch)";

    m.attr("cpp_api_version") = CPP_API_VERSION;
    m.attr("build_info") = BUILD_INFO;

    m.def("hresample_u8", &hresample_u8,
          "Horizontal pass: out[r, j, c] = clip8((2^21 + sum_q coeffs[j, q] * src[r, bounds[j, 0] + q, c]) >> 22).\n"
          "src (n, width, 3) uint8; bounds (out_width, 2) int64; coeffs (out_width, ksize) int32;\n"
          "out (n, out_width, 3) uint8 C-contiguous, written in place.",
          py::arg("src"), py::arg("bounds"), py::arg("coeffs"), py::arg("out"), py::arg("threads") = 1);
    m.def("vresample_u8", &vresample_u8,
          "Vertical pass: out[i, e] = clip8((2^21 + sum_q coeffs[i, q] * live[ymin[i] - lo + q, e]) >> 22).\n"
          "live (rows, row_len) uint8; ymin, counts (m,) int64; coeffs (m, ksize) int32;\n"
          "out (m, row_len) uint8 C-contiguous, written in place.",
          py::arg("live"), py::arg("ymin"), py::arg("counts"), py::arg("coeffs"), py::arg("lo"),
          py::arg("out"), py::arg("threads") = 1);
    m.def("accumulator_bits", &accumulator_bits,
          "32 when every partial sum of the given coefficient rows provably fits int32, else 64.",
          py::arg("coeffs"), py::arg("counts"));
}
