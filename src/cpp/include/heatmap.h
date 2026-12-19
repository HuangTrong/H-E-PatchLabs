#pragma once

/**
 * heatmap.h — Patch grid rasterization and EB shrinkage
 *
 * ARCHITECTURE: Core layer (no pybind11).
 *
 * IMPORTANT: This is a PORT from Python (src/utils/heatmap.py), NOT new logic.
 * The formula θ̂_c = (n_c · m_c + κ · μ) / (n_c + κ) must remain
 * consistent with the Python oracle; floating-point parity is measured.
 *
 * INVARIANTS:
 *   • Empty cells → quiet NaN (std::nan("")).
 *   • Cells with count == 0 remain NaN after shrinkage.
 *   • auto_prior → unweighted finite-cell mean; explicit negative priors are valid.
 */

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace pipeline {

/**
 * Rasterize sparse patch scores using mean aggregation.
 *
 * Accumulate float64 totals in original row order and divide by count.
 * Empty cells → quiet NaN; negative indices wrap as in NumPy indexing.
 *
 * @param rows    Row indices [n].
 * @param cols    Col indices [n].
 * @param scores  Patch scores [n].
 * @param n       Number of patches.
 * @param n_rows_grid  Number of grid rows.
 * @param n_cols_grid  Number of grid cols.
 * @return Heap-allocated grid [n_rows_grid, n_cols_grid], row-major.
 *         Caller takes ownership.
 */
std::vector<float>* rasterize_mean_sparse(
    const int64_t* rows,
    const int64_t* cols,
    const float* scores,
    int64_t n,
    int64_t n_rows_grid,
    int64_t n_cols_grid
);

/**
 * Rasterize sparse patch scores using max aggregation.
 * Same shape as rasterize_mean_sparse; NumPy maximum.at NaN propagation.
 * Nonfinite final cells become NaN, matching the adapter reference.
 *
 * @return Heap-allocated grid [n_rows_grid, n_cols_grid].
 */
std::vector<float>* rasterize_max_sparse(
    const int64_t* rows,
    const int64_t* cols,
    const float* scores,
    int64_t n,
    int64_t n_rows_grid,
    int64_t n_cols_grid
);

/**
 * Apply Empirical-Bayes (James-Stein-style) shrinkage to per-cell means.
 *
 * PORTED FROM Python (src/utils/heatmap.py::apply_eb_shrinkage).
 * Formula: θ̂_c = (n_c · m_c + κ · μ) / (n_c + κ)
 *
 * Where:
 *   • m_c = values[c]  (cell mean)
 *   • n_c = counts[c]  (patch count in cell)
 *   • μ   = explicit prior_mean or unweighted finite-cell mean when auto_prior.
 *   • κ   = shrinkage strength (default 5.0)
 *
 * @param values    Cell means [n_rows, n_cols], with NaN where count == 0.
 * @param counts    Patch count per cell [n_rows, n_cols].
 * @param n_rows    Number of grid rows.
 * @param n_cols    Number of grid cols.
 * @param kappa     Shrinkage strength (default 5.0).
 * @param prior_mean Explicit prior; negative is valid, never a sentinel.
 * @param auto_prior True only when the Python caller supplied None.
 * @return Heap-allocated shrunk grid [n_rows, n_cols].
 *         Cells with count == 0 remain NaN.
 */
std::vector<float>* apply_eb_shrinkage(
    const float* values,
    const int32_t* counts,
    int64_t n_rows,
    int64_t n_cols,
    double kappa,
    double prior_mean,
    bool auto_prior = false
);

}  // namespace pipeline
