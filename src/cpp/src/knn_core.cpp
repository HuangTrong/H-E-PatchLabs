/**
 * knn_core.cpp — Cosine top-k similarity core implementation
 */

#include "knn_core.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <functional>
#include <limits>

// SỬA: no implicit BLAS branch; CMake keeps unverified BLAS activation closed.

namespace pipeline {

void cosine_topk_core(
    const float* queries,
    int64_t n_q,
    const float* bank,
    int64_t n_b,
    int64_t dim,
    int64_t k,
    const uint8_t* mask,
    float neg_inf,
    float* out,
    int n_threads,
    int64_t query_chunk,
    int64_t bank_chunk
) {
    // Cheap internal preconditions (§1.11)
    if (!queries) throw std::invalid_argument("queries is null");
    if (!bank) throw std::invalid_argument("bank is null");
    if (!out) throw std::invalid_argument("out is null");
    if (n_q < 0) throw std::invalid_argument("n_q < 0");
    if (n_b < 0) throw std::invalid_argument("n_b < 0");
    if (dim <= 0) throw std::invalid_argument("dim <= 0");
    if (k < 0) throw std::invalid_argument("k < 0");
    if (query_chunk <= 0 || bank_chunk <= 0 || n_threads <= 0)
        throw std::invalid_argument("chunk sizes and thread count must be positive");
    const auto limit = std::numeric_limits<int64_t>::max() / sizeof(float);
    if (n_q > limit / dim || n_b > limit / dim || (k && n_q > limit / k))
        throw std::overflow_error("knn buffer size overflow");

    // Edge cases
    if (n_q == 0 || n_b == 0 || k == 0) {
        std::memset(out, 0, n_q * k * sizeof(float));
        return;
    }

    // Clamp k to usable bank size
    int64_t usable = mask ? 0 : n_b;
    if (mask) {
        for (int64_t i = 0; i < n_b; ++i) {
            if (!mask[i]) ++usable;
        }
    }
    if (k > usable) throw std::invalid_argument("k exceeds usable bank; clamp in shim");

    // SỬA: exact scan with a min-heap in the final output row. No pairwise
    // scratch or index. Dot-product order remains ascending feature dimension.
    for (int64_t qs = 0; qs < n_q;) {
        const auto qe = qs + std::min(query_chunk, n_q - qs);
        // Serial reference kernel; n_threads is a compatibility hint, no worker pool.
        for (int64_t i = qs; i < qe; ++i) {
            float* best = out + i * k;
            int64_t count = 0;
            for (int64_t bs = 0; bs < n_b;) {
                const auto be = bs + std::min(bank_chunk, n_b - bs);
                for (int64_t j = bs; j < be; ++j) {
                    float sim = neg_inf;
                    if (!mask || !mask[j]) {
                        sim = 0.0f;
                        for (int64_t d = 0; d < dim; ++d)
                            sim += queries[i * dim + d] * bank[j * dim + d];
                        if (!std::isfinite(sim))
                            throw std::overflow_error("nonfinite dot product from finite inputs");
                    }
                    if (count < k) {
                        best[count++] = sim;
                        std::push_heap(best, best + count, std::greater<float>());
                    } else if (sim > best[0]) {
                        std::pop_heap(best, best + k, std::greater<float>());
                        best[k - 1] = sim;
                        std::push_heap(best, best + k, std::greater<float>());
                    }
                }
                bs = be;
            }
            std::sort_heap(best, best + k, std::greater<float>());
        }
        qs = qe;
    }
}

void cosine_all_core(
    const float* query,
    const float* bank,
    int64_t n_b,
    int64_t dim,
    const uint8_t* mask,
    float neg_inf,
    float* out
) {
    if (!query) throw std::invalid_argument("query is null");
    if (!bank) throw std::invalid_argument("bank is null");
    if (!out) throw std::invalid_argument("out is null");
    if (n_b < 0 || dim <= 0) throw std::invalid_argument("invalid bank dimensions");
    if (n_b > std::numeric_limits<int64_t>::max() / sizeof(float) / dim)
        throw std::overflow_error("bank size overflow");

    for (int64_t j = 0; j < n_b; ++j) {
        const float* bank_vec = bank + j * dim;
        float sim = 0.0f;
        for (int64_t d = 0; d < dim; ++d) {
            sim += query[d] * bank_vec[d];
        }
        out[j] = sim;
    }

    if (mask) {
        for (int64_t j = 0; j < n_b; ++j) {
            if (mask[j]) {
                out[j] = neg_inf;
            }
        }
    }
}

}  // namespace pipeline
