// MỚI (P09 F-09): exact fixed-point BICUBIC passes of the 03b tissue-mask engine.
//
// Port of the numpy block engine (src/utils/grid_tissue_mask.py), itself a replica of
// Pillow Resample.c (ImagingResampleHorizontal_8bpc / ImagingResampleVertical_8bpc):
//
//     acc = 2^21 + sum_k coef[k] * px[k]          (integer, PRECISION_BITS = 22)
//     out = clip8(acc >> 22) = min(max(floor(acc / 2^22), 0), 255)
//
// Only integers are involved, so summation order is irrelevant.  The accumulator width is
// chosen per call from the worst-case partial-sum range of the GIVEN coefficients
// (255 * sum(max(coef, 0)) + 2^21 .. 255 * sum(min(coef, 0)) + 2^21): int32 when that range
// fits, int64 otherwise -- no partial sum can overflow either way.
#pragma once

#include <cstdint>

namespace pipeline {
namespace mask {

// Horizontal pass.  src: n rows of `width` RGB pixels (3 bytes each, contiguous), consecutive
// rows `src_stride` bytes apart.  bounds: out_width x 2 int64 (first source column, tap count);
// coeffs: out_width x ksize int32 (fixed point).  out: n x out_width x 3, contiguous.
// Rows are independent; `threads` (>= 1) splits them into contiguous ranges.
void hresample_u8(const uint8_t* src, int64_t n, int64_t width, int64_t src_stride,
                  const int64_t* bounds, const int32_t* coeffs, int64_t out_width, int64_t ksize,
                  uint8_t* out, int threads);

// Vertical pass for m output rows.  live: live_rows x row_len (contiguous); output row i reads
// counts[i] consecutive live rows starting at ymin[i] - lo with coeffs[i, :counts[i]].
// out: m x row_len, contiguous.
void vresample_u8(const uint8_t* live, int64_t live_rows, int64_t row_len,
                  const int64_t* ymin, const int64_t* counts, const int32_t* coeffs, int64_t ksize,
                  int64_t m, int64_t lo, uint8_t* out, int threads);

// 32 when every partial sum of `rows` coefficient rows provably fits int32, else 64.
// counts[i] taps of row i (coeffs row stride = ksize) are considered.
int accumulator_bits(const int32_t* coeffs, const int64_t* counts, int64_t counts_stride,
                     int64_t rows, int64_t ksize);

}  // namespace mask
}  // namespace pipeline
