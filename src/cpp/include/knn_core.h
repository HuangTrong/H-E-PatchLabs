#pragma once

/**
 * knn_core.h — Cosine top-k similarity core
 *
 * ARCHITECTURE: Core layer (no pybind11).
 *
 * SEMANTICS:
 *   • Computes cosine similarity between L2-normalized query and bank matrices.
 *   • Applies exclude_mask: masked rows get neg_inf (passed as parameter, NOT hardcoded).
 *   • Exact scan with a bounded min-heap in each output row (no pairwise matrix).
 *   • Output is always fp32.
 *
 * CHEAP INTERNAL PRECONDITIONS (§1.11):
 *   • Null pointer checks (queries, bank, out, mask).
 *   • Size validation (n_q >= 0, n_b >= 0, dim > 0, k >= 0).
 *   • These prevent UB but DO NOT replace user-facing validation in Shim.
 *
 * IMPORTANT: neg_inf is passed as a PARAMETER, not hardcoded.
 *   • use_half = true  → -65504.0f (largest finite binary16 magnitude)
 *   • use_half = false → -std::numeric_limits<float>::infinity()
 *   Shim computes this value and passes it in.
 */

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace pipeline {

/**
 * Compute cosine top-k similarity.
 *
 * @param queries   Query matrix [n_q, dim], L2-normalized.
 * @param n_q       Number of queries.
 * @param bank      Bank matrix [n_b, dim], L2-normalized.
 * @param n_b       Number of bank vectors.
 * @param dim       Feature dimension.
 * @param k         Number of top results per query.
 * @param mask      Optional exclude mask [n_b]; masked rows get neg_inf.
 * @param neg_inf   Sentinel value for masked rows (§1.7).
 *                  Passed as parameter, NOT hardcoded.
 * @param out       Output buffer [n_q, k], must be pre-allocated.
 * @param n_threads Positive compatibility hint; current reference core is serial.
 * @param query_chunk Positive query traversal block size.
 * @param bank_chunk Positive bank traversal block size.
 *
 * @throws std::invalid_argument  Null pointer or invalid size.
 */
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
    int n_threads = 1,
    int64_t query_chunk = 4096,
    int64_t bank_chunk = 262144
);

/**
 * Compute cosine similarity between one query vector and all bank vectors.
 * Helper function for testing.
 *
 * @param query     Single query [dim].
 * @param bank      Bank matrix [n_b, dim].
 * @param n_b       Number of bank vectors.
 * @param dim       Feature dimension.
 * @param mask      Optional exclude mask [n_b].
 * @param neg_inf   Sentinel value.
 * @param out       Output [n_b].
 */
void cosine_all_core(
    const float* query,
    const float* bank,
    int64_t n_b,
    int64_t dim,
    const uint8_t* mask,
    float neg_inf,
    float* out
);

}  // namespace pipeline
