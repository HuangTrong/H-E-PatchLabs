/**
 * heatmap_bind.cpp — pybind11 Shim for Heatmap rasterization
 *
 * ARCHITECTURE: Shim layer (pybind11 only).
 *
 * IMPORTANT: This is a PORT from Python (src/utils/heatmap.py).
 * The formula θ̂_c = (n_c · m_c + κ · μ) / (n_c + κ) must remain
 * consistent with the Python oracle; floating-point parity is measured.
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "heatmap.h"
#include "binding_contract.h" // MỚI
#include "kernel_budget.h" // MỚI

namespace py = pybind11;

namespace {

constexpr int CPP_API_VERSION = 1;
const char* BUILD_INFO = "pipeline_heatmap v1.0";

}  // namespace

/**
 * Create numpy array from vector<float> with ownership transfer.
 */
// SỬA: Ownership is acquired before any Python object is constructed.
static py::array_t<float> make_array_from_vector(std::unique_ptr<std::vector<float>> vec,
                                                int64_t rows, int64_t cols) {
    return contract::owned_array(std::move(vec), {rows, cols});
}

py::array_t<float> rasterize_mean_sparse(
    py::array rows_input,
    py::array cols_input,
    py::array scores_input,
    int64_t n_rows_grid,
    int64_t n_cols_grid,
    int64_t budget_bytes
) {
    kernel_budget::Budget budget(budget_bytes);
    budget.input<int64_t>(rows_input, 1, "rows");
    budget.input<int64_t>(cols_input, 1, "cols");
    budget.input<float>(scores_input, 1, "scores");
    budget.charge(contract::checked_size({n_rows_grid, n_cols_grid}, 20), 20);
    auto rows = contract::checked_array<int64_t>(rows_input, 1, "rows");
    auto cols = contract::checked_array<int64_t>(cols_input, 1, "cols");
    auto scores = contract::checked_array<float>(scores_input, 1, "scores");
    contract::checked_size({n_rows_grid, n_cols_grid}, sizeof(double));
    // SHIM: Validate in GIL
    auto r_buf = rows.request();
    auto c_buf = cols.request();
    auto s_buf = scores.request();

    if (r_buf.shape != c_buf.shape || r_buf.shape != s_buf.shape) {
        throw py::value_error("rows, cols, scores must have the same shape");
    }
    if (r_buf.ndim != 1) {
        throw py::value_error("rows must be 1D");
    }

    int64_t n = r_buf.shape[0];

    // Release GIL
    std::unique_ptr<std::vector<float>> result;
    {
    py::gil_scoped_release release;

    result.reset(pipeline::rasterize_mean_sparse(
        static_cast<const int64_t*>(r_buf.ptr),
        static_cast<const int64_t*>(c_buf.ptr),
        static_cast<const float*>(s_buf.ptr),
        n,
        n_rows_grid,
        n_cols_grid
    ));
    }

    return make_array_from_vector(std::move(result), n_rows_grid, n_cols_grid);
}

py::array_t<float> rasterize_max_sparse(
    py::array rows_input,
    py::array cols_input,
    py::array scores_input,
    int64_t n_rows_grid,
    int64_t n_cols_grid,
    int64_t budget_bytes
) {
    kernel_budget::Budget budget(budget_bytes);
    budget.input<int64_t>(rows_input, 1, "rows");
    budget.input<int64_t>(cols_input, 1, "cols");
    budget.input<float>(scores_input, 1, "scores");
    budget.charge(contract::checked_size({n_rows_grid, n_cols_grid}, sizeof(float)), sizeof(float));
    auto rows = contract::checked_array<int64_t>(rows_input, 1, "rows");
    auto cols = contract::checked_array<int64_t>(cols_input, 1, "cols");
    auto scores = contract::checked_array<float>(scores_input, 1, "scores");
    contract::checked_size({n_rows_grid, n_cols_grid}, sizeof(double));
    // SHIM: Validate in GIL
    auto r_buf = rows.request();
    auto c_buf = cols.request();
    auto s_buf = scores.request();

    if (r_buf.shape != c_buf.shape || r_buf.shape != s_buf.shape) {
        throw py::value_error("rows, cols, scores must have the same shape");
    }

    int64_t n = r_buf.shape[0];

    std::unique_ptr<std::vector<float>> result;
    {
    py::gil_scoped_release release;

    result.reset(pipeline::rasterize_max_sparse(
        static_cast<const int64_t*>(r_buf.ptr),
        static_cast<const int64_t*>(c_buf.ptr),
        static_cast<const float*>(s_buf.ptr),
        n,
        n_rows_grid,
        n_cols_grid
    ));
    }

    return make_array_from_vector(std::move(result), n_rows_grid, n_cols_grid);
}

py::array_t<float> apply_eb_shrinkage(
    py::array values_input,
    py::array counts_input,
    double kappa,
    py::object prior_mean_obj,
    int64_t budget_bytes
) {
    kernel_budget::Budget budget(budget_bytes);
    budget.input<float>(values_input, 2, "values");
    budget.input<int32_t>(counts_input, 2, "counts");
    budget.charge(values_input.size(), sizeof(float));
    auto values = contract::checked_array<float>(values_input, 2, "values");
    auto counts = contract::checked_array<int32_t>(counts_input, 2, "counts");
    // SHIM: Validate in GIL
    auto v_buf = values.request();
    auto c_buf = counts.request();

    if (v_buf.ndim != 2 || c_buf.ndim != 2) {
        throw py::value_error("values and counts must be 2D");
    }
    if (v_buf.shape != c_buf.shape) {
        throw py::value_error("values and counts must have the same shape");
    }

    int64_t n_rows = v_buf.shape[0];
    int64_t n_cols = v_buf.shape[1];

    contract::checked_size({n_rows, n_cols}, sizeof(float));

    // Parse prior_mean
    double prior_mean = 0.0;  // SỬA: None is separate from valid negative priors.
    if (!prior_mean_obj.is_none()) {
        prior_mean = py::float_(prior_mean_obj);
    }

    if (kappa < 0) {
        throw py::value_error("kappa must be >= 0");
    }
    const bool auto_prior = prior_mean_obj.is_none(); // MỚI: inspect Python only in GIL.

    std::unique_ptr<std::vector<float>> result;
    {
    py::gil_scoped_release release;

    result.reset(pipeline::apply_eb_shrinkage(
        static_cast<const float*>(v_buf.ptr),
        static_cast<const int32_t*>(c_buf.ptr),
        n_rows,
        n_cols,
        kappa,
        prior_mean,
        auto_prior
    ));
    }

    return make_array_from_vector(std::move(result), n_rows, n_cols);
}

PYBIND11_MODULE(pipeline_heatmap, m) {
    contract::metadata(m); // MỚI
    m.doc() = "Patch grid rasterization and EB shrinkage (Core/Shim arch)";

    m.attr("cpp_api_version") = CPP_API_VERSION;
    m.attr("build_info") = BUILD_INFO;

    m.def("rasterize_mean_sparse", &rasterize_mean_sparse,
          "Rasterize sparse scores using mean aggregation.\n\n"
          "Args:\n"
          "  rows, cols: 1D indices into grid\n"
          "  scores: patch scores\n"
          "  n_rows_grid, n_cols_grid: grid dimensions\n\n"
          "Returns:\n"
          "  [n_rows_grid, n_cols_grid] float32, NaN for empty cells",
          py::arg("rows"), py::arg("cols"), py::arg("scores"),
          py::arg("n_rows_grid"), py::arg("n_cols_grid"),
          py::arg("budget_bytes") = kernel_budget::default_bytes);

    m.def("rasterize_max_sparse", &rasterize_max_sparse,
          "Rasterize sparse scores using max aggregation",
          py::arg("rows"), py::arg("cols"), py::arg("scores"),
          py::arg("n_rows_grid"), py::arg("n_cols_grid"),
          py::arg("budget_bytes") = kernel_budget::default_bytes);

    m.def("apply_eb_shrinkage", &apply_eb_shrinkage,
          "Apply Empirical-Bayes shrinkage to per-cell means.\n\n"
          "Formula: θ̂_c = (n_c · m_c + κ · μ) / (n_c + κ)\n\n"
          "Args:\n"
          "  values: cell means [n_rows, n_cols]\n"
          "  counts: patch count per cell\n"
          "  kappa: shrinkage strength (default 5.0)\n"
          "  prior_mean: explicit prior (or None for auto)",
          py::arg("values"), py::arg("counts"),
          py::arg("kappa") = 5.0f,
          py::arg("prior_mean") = py::none(), py::arg("budget_bytes") = kernel_budget::default_bytes);
}
