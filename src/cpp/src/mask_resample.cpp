// MỚI (P09 F-09): exact fixed-point BICUBIC passes of the 03b tissue-mask engine.
// Core only: no Python, no GIL, no allocation beyond per-thread scratch.  See mask_resample.h.
#include "mask_resample.h"

#include <algorithm>
#include <exception>
#include <limits>
#include <thread>
#include <vector>

namespace pipeline {
namespace mask {
namespace {

constexpr int kPrecisionBits = 22;                                  // Pillow Resample.c
constexpr int64_t kRound = int64_t(1) << (kPrecisionBits - 1);      // 2^21
constexpr int64_t kRowsPerBlock = 16;  // horizontal pass: rows transposed together (SIMD lanes)

// clip8(acc) = min(max(floor(acc / 2^22), 0), 255).  A negative acc always clamps to 0 (handled
// before any shift: right-shifting a negative value is implementation-defined in C++17); for
// acc >= 0 the shift IS the floor.  Exact for every acc.
template <typename Acc>
inline uint8_t clip8(Acc v) {
    if (v < 0) return 0;
    const Acc s = v >> kPrecisionBits;
    return s > 255 ? static_cast<uint8_t>(255) : static_cast<uint8_t>(s);
}

template <typename Acc>
void hresample_range(const uint8_t* src, int64_t r_begin, int64_t r_end, int64_t width,
                     int64_t src_stride, const int64_t* bounds, const int32_t* coeffs,
                     int64_t out_width, int64_t ksize, uint8_t* out) {
    // Rows of one block are transposed so that, for a source column x, the samples of all
    // rows/channels are contiguous: t[(x * nr + r) * 3 + c].  Each tap then is one
    // multiply-add over `lanes` contiguous integers (auto-vectorized), exactly the
    // per-row sum of _horizontal_row.
    std::vector<uint8_t> t(static_cast<size_t>(width * kRowsPerBlock * 3));
    std::vector<Acc> acc(static_cast<size_t>(kRowsPerBlock * 3));
    for (int64_t r0 = r_begin; r0 < r_end; r0 += kRowsPerBlock) {
        const int64_t nr = std::min(kRowsPerBlock, r_end - r0);
        const int64_t lanes = nr * 3;
        for (int64_t r = 0; r < nr; ++r) {
            const uint8_t* s = src + (r0 + r) * src_stride;
            uint8_t* d = t.data() + r * 3;
            for (int64_t x = 0; x < width; ++x) {
                d[x * lanes + 0] = s[3 * x + 0];
                d[x * lanes + 1] = s[3 * x + 1];
                d[x * lanes + 2] = s[3 * x + 2];
            }
        }
        for (int64_t j = 0; j < out_width; ++j) {
            const int64_t first = bounds[2 * j];
            const int64_t taps = bounds[2 * j + 1];
            const int32_t* k = coeffs + j * ksize;
            Acc* a = acc.data();
            for (int64_t e = 0; e < lanes; ++e) a[e] = Acc(kRound);
            for (int64_t q = 0; q < taps; ++q) {
                const Acc w = static_cast<Acc>(k[q]);
                const uint8_t* col = t.data() + (first + q) * lanes;
                for (int64_t e = 0; e < lanes; ++e) a[e] += w * static_cast<Acc>(col[e]);
            }
            for (int64_t r = 0; r < nr; ++r) {
                uint8_t* o = out + ((r0 + r) * out_width + j) * 3;
                o[0] = clip8(a[3 * r + 0]);
                o[1] = clip8(a[3 * r + 1]);
                o[2] = clip8(a[3 * r + 2]);
            }
        }
    }
}

template <typename Acc>
void vresample_range(const uint8_t* live, int64_t row_len, const int64_t* ymin,
                     const int64_t* counts, const int32_t* coeffs, int64_t ksize, int64_t lo,
                     uint8_t* out, int64_t i_begin, int64_t i_end) {
    std::vector<Acc> acc(static_cast<size_t>(row_len));
    for (int64_t i = i_begin; i < i_end; ++i) {
        Acc* a = acc.data();
        for (int64_t e = 0; e < row_len; ++e) a[e] = Acc(kRound);
        const int64_t first = ymin[i] - lo;
        const int32_t* k = coeffs + i * ksize;
        for (int64_t q = 0; q < counts[i]; ++q) {
            const Acc w = static_cast<Acc>(k[q]);
            const uint8_t* row = live + (first + q) * row_len;
            for (int64_t e = 0; e < row_len; ++e) a[e] += w * static_cast<Acc>(row[e]);
        }
        uint8_t* o = out + i * row_len;
        for (int64_t e = 0; e < row_len; ++e) o[e] = clip8(a[e]);
    }
}

// Run body(begin, end) over [0, n) split into `threads` contiguous ranges.  Ranges are
// disjoint and every output element is written by exactly one range: results do not
// depend on the thread count.  Exceptions are re-thrown after every thread has joined.
template <typename Body>
void parallel_ranges(int64_t n, int threads, const Body& body) {
    const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(threads, n));
    if (workers <= 1) {
        body(0, n);
        return;
    }
    const int64_t chunk = (n + workers - 1) / workers;
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors(static_cast<size_t>(workers));
    for (int64_t w = 0; w < workers; ++w) {
        const int64_t begin = w * chunk;
        const int64_t end = std::min(n, begin + chunk);
        if (begin >= end) break;
        pool.emplace_back([&body, &errors, w, begin, end]() {
            try {
                body(begin, end);
            } catch (...) {
                errors[static_cast<size_t>(w)] = std::current_exception();
            }
        });
    }
    for (auto& thread : pool) thread.join();
    for (auto& error : errors) {
        if (error) std::rethrow_exception(error);
    }
}

}  // namespace

int accumulator_bits(const int32_t* coeffs, const int64_t* counts, int64_t counts_stride,
                     int64_t rows, int64_t ksize) {
    constexpr int64_t i32_max = std::numeric_limits<int32_t>::max();
    constexpr int64_t i32_min = std::numeric_limits<int32_t>::min();
    for (int64_t i = 0; i < rows; ++i) {
        int64_t pos = 0;
        int64_t neg = 0;
        const int64_t taps = counts[i * counts_stride];
        for (int64_t q = 0; q < taps; ++q) {
            const int64_t w = coeffs[i * ksize + q];
            if (w > 0) {
                pos += w;
            } else {
                neg += w;
            }
        }
        // every partial sum lies in [255 * neg + 2^21, 255 * pos + 2^21]
        if (255 * pos + kRound > i32_max || 255 * neg + kRound < i32_min) return 64;
    }
    return 32;
}

void hresample_u8(const uint8_t* src, int64_t n, int64_t width, int64_t src_stride,
                  const int64_t* bounds, const int32_t* coeffs, int64_t out_width, int64_t ksize,
                  uint8_t* out, int threads) {
    const bool narrow = accumulator_bits(coeffs, bounds + 1, 2, out_width, ksize) == 32;
    parallel_ranges(n, threads, [&](int64_t begin, int64_t end) {
        if (narrow) {
            hresample_range<int32_t>(src, begin, end, width, src_stride, bounds, coeffs, out_width, ksize, out);
        } else {
            hresample_range<int64_t>(src, begin, end, width, src_stride, bounds, coeffs, out_width, ksize, out);
        }
    });
}

void vresample_u8(const uint8_t* live, int64_t live_rows, int64_t row_len,
                  const int64_t* ymin, const int64_t* counts, const int32_t* coeffs, int64_t ksize,
                  int64_t m, int64_t lo, uint8_t* out, int threads) {
    (void)live_rows;  // ranges are validated by the binding before the GIL is released
    const bool narrow = accumulator_bits(coeffs, counts, 1, m, ksize) == 32;
    parallel_ranges(m, threads, [&](int64_t begin, int64_t end) {
        if (narrow) {
            vresample_range<int32_t>(live, row_len, ymin, counts, coeffs, ksize, lo, out, begin, end);
        } else {
            vresample_range<int64_t>(live, row_len, ymin, counts, coeffs, ksize, lo, out, begin, end);
        }
    });
}

}  // namespace mask
}  // namespace pipeline
