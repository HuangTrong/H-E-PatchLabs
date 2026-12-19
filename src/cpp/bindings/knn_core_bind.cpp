/**
 * knn_core_bind.cpp — pybind11 Shim for KNN core
 *
 * ARCHITECTURE: Shim layer (pybind11 only).
 *
 * RESPONSIBILITIES:
 *   • Validate user-facing inputs IN GIL (shape, dtype, empty arrays, etc.)
 *   • Compute neg_inf based on use_half flag
 *   • Release GIL before calling Core
 *   • Create capsule for ownership transfer (§5)
 *   • Translate C++ exceptions → Python exceptions
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <limits>

#include "knn_core.h"
#include "binding_contract.h" // MỚI
#include "kernel_budget.h" // MỚI
#include <cmath>

namespace py = pybind11;

namespace {

// API version exposed by this module
constexpr int CPP_API_VERSION = 1;
const char* BUILD_INFO = "pipeline_knn v1.0";

}  // namespace

/**
 * Compute sentinel value for masked rows.
 * §1.7: use_half → -65504.0f (largest finite binary16)
 *        use_half=false → -infinity
 */
static float compute_neg_inf(bool use_half) {
    if (use_half) {
        // Largest finite magnitude of binary16 (IEEE 754)
        return -65504.0f;
    } else {
        return -std::numeric_limits<float>::infinity();
    }
}

/**
 * Cosine top-k similarity.
 *
 * @param queries    [n_q, dim] float32, L2-normalized.
 * @param bank       [n_b, dim] float32, L2-normalized.
 * @param topk       Number of top results per query.
 * @param exclude_mask  Optional [n_b] uint8 mask.
 * @param use_half   Must be false; FP16 parity is not certified.
 * @param query_chunk Query traversal block size.
 * @param bank_chunk Bank traversal block size, with no pairwise scratch.
 * @param n_threads  Positive compatibility hint; current core is serial.
 */
// SỬA: Own contiguous inputs under the GIL; compute writes into an owning array.
struct KNNInputs {
    py::array_t<float, py::array::c_style> queries, bank;
    py::array_t<uint8_t, py::array::c_style> mask;
    const uint8_t* mask_ptr = nullptr;
    int64_t n_q, n_b, dim, usable;
    KNNInputs(py::handle q, py::handle b, py::handle m)
        : queries(contract::checked_array<float>(q, 2, "queries")),
          bank(contract::checked_array<float>(b, 2, "bank")) {
        n_q = queries.shape(0); n_b = bank.shape(0); dim = queries.shape(1);
        if (dim != bank.shape(1)) throw py::value_error("dimension mismatch");
        if (n_b == 0) throw py::value_error("bank is empty");
        if (dim == 0) throw py::value_error("feature dimension is zero");
        usable = n_b;
        if (!m.is_none()) {
            mask = contract::checked_array<uint8_t>(m, 1, "exclude_mask");
            if (mask.shape(0) != n_b) throw py::value_error("exclude_mask length mismatch");
            mask_ptr = mask.data();
            usable = 0;
            for (int64_t i = 0; i < n_b; ++i) if (!mask_ptr[i]) ++usable;
            if (usable == 0) throw py::value_error("Every bank vector was excluded");
        }
        for (py::ssize_t i = 0; i < queries.size(); ++i)
            if (!std::isfinite(queries.data()[i])) throw py::value_error("queries must be finite");
        for (py::ssize_t i = 0; i < bank.size(); ++i)
            if (!std::isfinite(bank.data()[i])) throw py::value_error("bank must be finite");
    }
};

// MỚI: count live input and conversion buffers before checked_array can copy.
static void admit_inputs(kernel_budget::Budget& budget, py::array queries,
                         py::array bank, py::object mask) {
    budget.input<float>(queries, 2, "queries");
    budget.input<float>(bank, 2, "bank");
    if (!mask.is_none()) {
        if (!py::isinstance<py::array>(mask)) throw py::type_error("mask must be a numpy array");
        budget.input<uint8_t>(py::cast<py::array>(mask), 1, "exclude_mask");
    }
}

py::array_t<float> cosine_topk(py::array queries, py::array bank, int64_t topk,
                             py::object exclude_mask, bool use_half,
                             int query_chunk, int bank_chunk, int n_threads,
                             int64_t budget_bytes) {
    // SỬA: this CPU kernel has no FP16 oracle; never silently pretend half math.
    if (use_half) throw py::value_error("FP16 route is not verified; use_half must be false");
    kernel_budget::Budget budget(budget_bytes);
    admit_inputs(budget, queries, bank, exclude_mask);
    KNNInputs input(queries, bank, exclude_mask);
    if (query_chunk <= 0 || bank_chunk <= 0 || n_threads <= 0)
        throw py::value_error("chunk sizes and thread count must be positive");
    topk = std::max<int64_t>(1, std::min(topk, input.usable));
    contract::checked_size({input.n_q, topk}, sizeof(float));
    budget.charge(input.n_q, static_cast<uint64_t>(topk) * sizeof(float));
    py::array_t<float> result(std::vector<py::ssize_t>{input.n_q, topk});
    auto* output = result.mutable_data();
    const auto* q = input.queries.data();
    const auto* b = input.bank.data();
    if (input.n_q != 0) {
        py::gil_scoped_release release;
        pipeline::cosine_topk_core(q, input.n_q, b, input.n_b, input.dim, topk,
                                  input.mask_ptr, compute_neg_inf(use_half), output, n_threads,
                                  query_chunk, bank_chunk);
    }
    return result;
}

py::array_t<float> compute_distances(py::array queries, py::array bank, int64_t k,
                                   py::object exclude_mask, bool use_half, int64_t budget_bytes) {
    if (use_half) throw py::value_error("FP16 route is not verified; use_half must be false");
    kernel_budget::Budget budget(budget_bytes);
    admit_inputs(budget, queries, bank, exclude_mask);
    KNNInputs input(queries, bank, exclude_mask);
    contract::checked_size({input.n_q, input.n_b}, sizeof(float));
    budget.charge(input.n_q, static_cast<uint64_t>(input.n_b) * sizeof(float));
    py::array_t<float> result(std::vector<py::ssize_t>{input.n_q, input.n_b});
    auto* output = result.mutable_data();
    const auto* q = input.queries.data();
    const auto* b = input.bank.data();
    {
        py::gil_scoped_release release;
        for (int64_t i = 0; i < input.n_q; ++i) {
            pipeline::cosine_all_core(q + i * input.dim, b, input.n_b, input.dim,
                                     input.mask_ptr, compute_neg_inf(use_half), output + i * input.n_b);
        }
    }
    // Historical helper returns similarities, despite its name; P21 owns semantics.
    return result;
}

PYBIND11_MODULE(pipeline_knn, m) {
    contract::metadata(m); // MỚI
    m.doc() = "Cosine top-k similarity core (Core/Shim architecture)";

    m.attr("cpp_api_version") = CPP_API_VERSION;
    m.attr("build_info") = BUILD_INFO;

    m.def("cosine_topk", &cosine_topk,
          "Compute cosine top-k similarity between queries and bank.\n\n"
          "Args:\n"
          "  queries: [n_q, dim] float32 L2-normalized\n"
          "  bank: [n_b, dim] float32 L2-normalized\n"
          "  topk: Number of top results\n"
          "  exclude_mask: Optional [n_b] mask\n"
          "  use_half: Must be false; FP16 route quarantined\n"
          "  query_chunk: Query traversal block size\n"
          "  bank_chunk: Bank traversal block size; no full similarity buffer\n"
          "  n_threads: Positive compatibility hint; current core is serial\n"
          "  budget_bytes: Logical input/copy/output payload cap (not process RSS)\n\n"
          "Returns:\n"
          "  [n_q, topk] float32, sorted descending",
          py::arg("queries"), py::arg("bank"), py::arg("topk"),
          py::arg("exclude_mask") = py::none(), py::arg("use_half") = false,
          py::arg("query_chunk") = 4096, py::arg("bank_chunk") = 262144,
          py::arg("n_threads") = 1, py::arg("budget_bytes") = kernel_budget::default_bytes);

    m.def("compute_distances", &compute_distances,
          "Legacy helper: all pairwise SIMILARITIES, not distances; k unused. No production caller. Output budget enforced.",
          py::arg("queries"), py::arg("bank"), py::arg("k"),
          py::arg("exclude_mask") = py::none(), py::arg("use_half") = false,
          py::arg("budget_bytes") = kernel_budget::default_bytes);
}
