/**
 * heatmap.cpp — Patch grid rasterization and EB shrinkage implementation
 *
 * IMPORTANT: This is a PORT from Python (src/utils/heatmap.py).
 * The formula θ̂_c = (n_c · m_c + κ · μ) / (n_c + κ) must remain
 * consistent with the Python oracle; floating reduction parity is measured.
 */

#include "heatmap.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <limits>
#include <memory>

namespace pipeline {

// MỚI: core remains safe when called without pybind validation.
static int64_t grid_size(int64_t rows, int64_t cols) {
    if (rows < 0 || cols < 0) throw std::invalid_argument("negative grid dimensions");
    const auto limit = std::numeric_limits<int64_t>::max() / (sizeof(float) + sizeof(double) + sizeof(int64_t));
    if (rows > limit || cols > limit || (cols && rows > limit / cols))
        throw std::overflow_error("grid allocation overflow");
    return rows * cols;
}

static int64_t cell_index(int64_t row, int64_t col, int64_t nr, int64_t nc) {
    // NumPy advanced indexing wraps negative indices once; never silently drops.
    if (row < -nr || row >= nr || col < -nc || col >= nc)
        throw std::out_of_range("grid index out of bounds");
    if (row < 0) row += nr;
    if (col < 0) col += nc;
    return row * nc + col;
}

static float quiet_nan() {
    // quiet_NaN = NaN with sign bit clear (most significant bit = 0)
    // This is the standard IEEE 754 representation
    uint32_t bits = 0x7FC00000;
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static bool is_nan(float f) {
    // IEEE 754: NaN is signaled when exponent bits are all 1 and fraction is non-zero
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(float));
    return ((bits & 0x7F800000) == 0x7F800000) && ((bits & 0x007FFFFF) != 0);
}

std::vector<float>* rasterize_mean_sparse(
    const int64_t* rows,
    const int64_t* cols,
    const float* scores,
    int64_t n,
    int64_t n_rows_grid,
    int64_t n_cols_grid
) {
    if (n > 0 && (!rows || !cols || !scores)) {
        throw std::invalid_argument("Null pointer in rasterize_mean_sparse");
    }
    if (n < 0) {
        throw std::invalid_argument("Invalid dimensions");
    }

    const auto cells = grid_size(n_rows_grid, n_cols_grid);
    // SỬA: RAII owns output while later allocations or index checks can throw.
    auto result = std::make_unique<std::vector<float>>(cells, quiet_nan());
    std::vector<int64_t> counts(cells, 0);
    std::vector<double> totals(cells, 0.0);

    // Aggregate using simple loop
    for (int64_t i = 0; i < n; ++i) {
        const auto idx = cell_index(rows[i], cols[i], n_rows_grid, n_cols_grid);
        totals[idx] += scores[i];
        counts[idx]++;
    }

    // Compute mean, leave empty cells as NaN
    for (int64_t i = 0; i < n_rows_grid * n_cols_grid; ++i) {
        if (counts[i] > 0) {
            (*result)[i] = static_cast<float>(totals[i] / counts[i]);
        } else {
            (*result)[i] = quiet_nan();
        }
    }

    return result.release();
}

std::vector<float>* rasterize_max_sparse(
    const int64_t* rows,
    const int64_t* cols,
    const float* scores,
    int64_t n,
    int64_t n_rows_grid,
    int64_t n_cols_grid
) {
    if (n > 0 && (!rows || !cols || !scores)) {
        throw std::invalid_argument("Null pointer in rasterize_max_sparse");
    }
    if (n < 0) {
        throw std::invalid_argument("Invalid dimensions");
    }

    const auto cells = grid_size(n_rows_grid, n_cols_grid);
    auto result = std::make_unique<std::vector<float>>(cells, -std::numeric_limits<float>::infinity());

    for (int64_t i = 0; i < n; ++i) {
        const auto idx = cell_index(rows[i], cols[i], n_rows_grid, n_cols_grid);
        const float val = scores[i];
        // SỬA: np.maximum.at propagates NaN independent of duplicate order.
        if (is_nan(val) || val >= (*result)[idx]) (*result)[idx] = val;
    }

    // Adapter oracle maps ALL nonfinite max cells to NaN (high-level rasterizer differs).
    for (auto& value : *result) if (!std::isfinite(value)) value = quiet_nan();
    return result.release();
}

std::vector<float>* apply_eb_shrinkage(
    const float* values,
    const int32_t* counts,
    int64_t n_rows,
    int64_t n_cols,
    double kappa,
    double prior_mean,
    bool auto_prior
) {
    const auto cells = grid_size(n_rows, n_cols);
    if (cells > 0 && (!values || !counts)) {
        throw std::invalid_argument("Null pointer in apply_eb_shrinkage");
    }
    if (kappa < 0) {
        throw std::invalid_argument("kappa must be >= 0");
    }

    auto result = std::make_unique<std::vector<float>>(cells, quiet_nan());

    // SỬA: Python uses every finite cell once, even a finite count-zero cell.
    double mu = prior_mean;
    if (auto_prior) {
        double sum = 0.0;
        int64_t count = 0;
        for (int64_t i = 0; i < cells; ++i) {
            if (std::isfinite(values[i])) { sum += static_cast<double>(values[i]); ++count; }
        }
        mu = count ? sum / static_cast<double>(count) : 0.0;
    }

    // Apply shrinkage: θ̂_c = (n_c * m_c + κ * μ) / (n_c + κ)
    for (int64_t i = 0; i < n_rows * n_cols; ++i) {
        if (counts[i] > 0) {
            double n_c = static_cast<double>(counts[i]);
            double m_c = static_cast<double>(values[i]);
            // np.nan_to_num acts on float64 values before the numerator.
            if (std::isnan(m_c)) m_c = 0.0;
            else if (std::isinf(m_c)) m_c = std::copysign(std::numeric_limits<double>::max(), m_c);
            double numerator = n_c * m_c + kappa * mu;
            double denominator = n_c + kappa;
            if (denominator > 0) (*result)[i] = static_cast<float>(numerator / denominator);
        } else {
            // Empty cells remain NaN (no data to shrink)
            (*result)[i] = quiet_nan();
        }
    }

    return result.release();
}

}  // namespace pipeline
