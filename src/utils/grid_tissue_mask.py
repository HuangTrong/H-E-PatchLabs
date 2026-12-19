"""# MỚI (P09): streaming, bounded-memory tissue-mask engine for 03b grid mode.

Byte-level replication of the legacy in-memory mask pipeline of
``scripts/03b_ingest_prepped_patches.py::_build_tissue_mask``:

    resize(scale=0.25)            -> PIL BICUBIC fixed-point resampling
                                     (Resample.c: precompute_coeffs,
                                     normalize_coeffs_8bpc, horizontal pass,
                                     8-bit clamp per pixel, then vertical pass
                                     with another 8-bit clamp)
    convert("L")                  -> (19595R + 38470G + 7471B + 0x8000) >> 16
    GaussianBlur(radius=1)        -> 3 passes of the fractional 3-tap box blur
                                     (BoxBlur.c: float32-derived ww/fw, SAVE
                                     (bulk + 2^23) >> 24 per pass), each axis
                                     edge-clamped, uint8 after every pass
    global Otsu over the blurred plane (verbatim loop over the 256-bin
    histogram; the histogram is identical to one computed over the materialized
    blurred image because histograms are order-independent integers)
    binary = blur <= threshold (values 0 / 255)
    MinFilter(3) / MaxFilter(3)   -> 3x3-clamped min then max (PIL RankFilter
                                     over image.expand(1, 1) edge replication)
    resize((W, H), NEAREST)       -> ImagingScaleAffine incremental float64
                                     accumulation + COORD truncation per axis

Nothing is held at full resolution: the source is fed in row bands; the engine
keeps a small ring of horizontally resized rows (~2*ceil(2/scale)+1) plus a few
rows per filter stage; the blurred 0.25-scale plane is staged to a
delete-on-close temp file; a second streaming pass applies threshold + Min/Max
filters and accumulates tissue pixel counts directly per grid cell via the
NEAREST index maps.  ``tissue_ratio = count / (size * size)`` equals the legacy
``float(patch_mask.mean())`` bit-for-bit (integer counts / power-agnostic
float64 division).

Math bất biến (nhóm A): every operation reproduces the legacy PIL call
byte-identically (tests/test_03b_grid_bounded.py vs PIL 12.2.0 on odd/even,
non-square and seam-adjacent dimensions).  Only the *execution strategy* moves
to rings + on-disk staging.  No output schema/pixel changes (no B, no C).

SỬA (P09 F-09, performance only): the default engine is now block-vectorized
(many rows per numpy call; header "block-vectorized engine" near the end of this
module).  The row-by-row engine below is kept verbatim as
``_RowGridTissueMaskStream`` and stays reachable as
``GridTissueMaskStream(..., engine="reference")``: it is the byte-parity oracle
(tests/test_03b_grid_mask_block_engine.py).  An opt-in C++ module
(``mask_resample``, src/cpp; GIL released) runs the two BICUBIC passes with the
same integer formula when a reviewed capability is supplied (P17 router); ``auto``
falls back to numpy otherwise (tests/test_03b_grid_mask_native.py).  Every engine
is class A (byte-identical).

MỚI (P09 F-09b, performance only): ``GridTissueMaskStream.feed_band_columns`` accepts a row band as
consecutive COLUMN pieces (the tiles of one tile row, left to right) instead of one full-width array.
The horizontal BICUBIC pass of output column j reads only the source columns [xmin_j, xmin_j + n_j)
(``_resample_coeffs`` bounds, ~17 px), so a column is computed as soon as the pieces received so far cover its taps and
only the few raw columns the next uncomputed column still needs are carried to the next piece.  The
horizontally resized rows (1/4 of the raw width) land in the same ring the vertical pass already reads,
so every later stage (vertical resample, gray, blur, Otsu histogram, pass 2) receives identical bytes.
This lets 03b decode each tile of a source wider than one band holds exactly once (class A).
"""

from __future__ import annotations

import math
import tempfile
import threading  # MỚI (P09 F-09): guards the coefficient cache
from collections import deque
from typing import IO, Any, Callable, Iterable  # SỬA (P09 F-09b): Iterable

import numpy as np

# Pillow Resample.c: PRECISION_BITS = 32 - 8 - 2 = 22
_PRECISION_BITS = 22
_SCALE = 0.25  # legacy 03b mask scale; a constant, not a knob


# ---------------------------------------------------------------------------
# BICUBIC resample coefficients (exact replica of PIL precompute_coeffs +
# normalize_coeffs_8bpc for the full-image box in0=0, in1=in_size).
# ---------------------------------------------------------------------------

def _bicubic_filter(x: float) -> float:
    """PIL Resample.c bicubic_filter (a = -0.5), same op order in float64."""
    a = -0.5
    if x < 0.0:
        x = -x
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    if x < 2.0:
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a
    return 0.0


def _resample_coeffs(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (bounds, coeffs) exactly as PIL for a full-image resize.

    bounds: int64 (out_size, 2) -> (xmin, count); coeffs: int64 fixed point
    (out_size, ksize) after normalize_coeffs_8bpc (C int truncation).
    """
    scale = float(in_size) / float(out_size)  # (in1 - in0) / outSize, in0 == 0
    filterscale = scale
    if filterscale < 1.0:
        filterscale = 1.0
    support = 2.0 * filterscale  # BICUBIC support = 2.0
    ksize = int(math.ceil(support)) * 2 + 1
    ss = 1.0 / filterscale
    bounds = np.zeros((out_size, 2), np.int64)
    kk = np.zeros((out_size, ksize), np.int64)
    for xx in range(out_size):
        center = (xx + 0.5) * scale  # in0 == 0
        xmin = int(center - support + 0.5)  # C (int) trunc toward zero
        if xmin < 0:
            xmin = 0
        xmax = int(center + support + 0.5)
        if xmax > in_size:
            xmax = in_size
        xmax -= xmin
        row = np.zeros(ksize, np.float64)
        ww = 0.0
        for x in range(xmax):
            w = _bicubic_filter((x + xmin - center + 0.5) * ss)
            row[x] = w
            ww += w
        if ww != 0.0:
            row[:xmax] /= ww
        for x in range(xmax):  # normalize_coeffs_8bpc: (int)(v*2^22 +/- 0.5)
            v = row[x]
            kk[xx, x] = (
                int(v * (1 << _PRECISION_BITS) + 0.5)
                if v >= 0
                else int(v * (1 << _PRECISION_BITS) - 0.5)
            )
        bounds[xx] = (xmin, xmax)
    return bounds, kk


def _clip8(ss: np.ndarray) -> np.ndarray:
    """PIL clip8 lookup equivalent: arithmetic >> PRECISION_BITS, clamp 0..255."""
    out = ss >> _PRECISION_BITS
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)


def _rgb_to_l(rgb: np.ndarray) -> np.ndarray:
    """PIL convert("L") on RGB uint8: (19595R + 38470G + 7471B + 0x8000) >> 16."""
    acc = (
        rgb[..., 0].astype(np.uint64) * np.uint64(19595)
        + rgb[..., 1].astype(np.uint64) * np.uint64(38470)
        + rgb[..., 2].astype(np.uint64) * np.uint64(7471)
        + np.uint64(0x8000)
    )
    return (acc >> np.uint64(16)).astype(np.uint8)


# ---------------------------------------------------------------------------
# GaussianBlur(radius=1) == 3 passes of the fractional 3-tap box kernel
# (BoxBlur.c + _gaussian_blur_radius with float32 semantics).
# ---------------------------------------------------------------------------

def _gaussian_radius(radius: float, passes: int) -> float:
    """BoxBlur radius of ImagingGaussianBlur(radius, radius, passes); float32."""
    f32 = np.float32
    sigma2 = f32(f32(radius) * f32(radius))
    sigma2 = f32(sigma2 / f32(passes))
    L = f32(math.sqrt(12.0 * float(sigma2) + 1.0))
    l = f32(math.floor((float(L) - 1.0) / 2.0))
    a = (2.0 * float(l) + 1.0) * (float(l) * (float(l) + 1.0) - 3.0 * float(sigma2))
    a = a / (6.0 * (float(sigma2) - (float(l) + 1.0) * (float(l) + 1.0)))
    return float(f32(float(l) + f32(a)))


def _box_params(float_radius: float) -> tuple[int, int, int]:
    """(radius_int, ww, fw) exactly as ImagingHorizontalBoxBlur computes."""
    radius = int(float_radius)
    rf = np.float32(float_radius)
    denom = np.float32(rf * np.float32(2) + np.float32(1))
    # C: UINT32 ww = (UINT32)(1 << 24) / (floatRadius * 2 + 1) in float32 math
    ww = int(np.float32(1 << 24) / denom)
    fw = ((1 << 24) - (radius * 2 + 1) * ww) // 2
    return radius, ww, fw


_GB_RADIUS = _gaussian_radius(1.0, 3)
_GB_INT_RADIUS, _GB_WW, _GB_FW = _box_params(_GB_RADIUS)


def _box_pass_1d(line: np.ndarray) -> np.ndarray:
    """One ImagingLineBoxBlur8 pass with integer radius 0: exact.

    out[x] = (in[x]*ww + (in[clamp(x-1)] + in[clamp(x+1)])*fw + 2^23) >> 24
    Derived from ImagingLineBoxBlur8 for radius == 0 with edge clamping;
    verified byte-exact per pass against PIL GaussianBlur(1) in tests.
    """
    a = line.astype(np.uint64)
    left = np.concatenate([a[:1], a[:-1]])
    right = np.concatenate([a[1:], a[-1:]])
    bulk = a * np.uint64(_GB_WW) + (left + right) * np.uint64(_GB_FW) + np.uint64(1 << 23)
    return (bulk >> np.uint64(24)).astype(np.uint8)


def _hblur3_row(line: np.ndarray) -> np.ndarray:
    """Three horizontal box passes on one uint8 row (uint8 round per pass)."""
    for _ in range(3):
        line = _box_pass_1d(line)
    return line


def _vblur3_rows(lo: np.ndarray, mid: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """One vertical box pass row with the same 3-tap kernel (columns)."""
    bulk = (
        mid.astype(np.uint64) * np.uint64(_GB_WW)
        + (lo.astype(np.uint64) + hi.astype(np.uint64)) * np.uint64(_GB_FW)
        + np.uint64(1 << 23)
    )
    return (bulk >> np.uint64(24)).astype(np.uint8)


# ---------------------------------------------------------------------------
# Clamped 3-wide boolean-window operators over uint8 rows with values 0/255.
# For values in {0, 255}: min == bitwise AND, max == bitwise OR.
# ---------------------------------------------------------------------------

def _clamped3(row: np.ndarray, op: str) -> np.ndarray:
    """Horizontal clamped 3-pixel AND/OR over one uint8 0/255 row."""
    left = np.concatenate([row[:1], row[:-1]])
    right = np.concatenate([row[1:], row[-1:]])
    if op == "and":
        return left & row & right
    return left | row | right


def _and_rows(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return a & b & c


def _or_rows(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return a | b | c


# ---------------------------------------------------------------------------
# NEAREST upsample index maps (ImagingScaleAffine: incremental float64
# accumulation, COORD = C truncation for non-negative values).
# ---------------------------------------------------------------------------

def nearest_axis_map(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """(index_map, valid): output j reads input index_map[j]; invalid -> 0."""
    scale = float(in_size) / float(out_size)
    tab = np.zeros(out_size, np.int64)
    valid = np.zeros(out_size, bool)
    xo = 0.5 * scale
    for x in range(out_size):
        xi = -1 if xo < 0.0 else int(xo)
        if 0 <= xi < in_size:
            tab[x] = xi
            valid[x] = True
        xo += scale
    return tab, valid


def _map_spans(index_map: np.ndarray, valid: np.ndarray, in_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Per input index: the [start, end) span of output indices mapping to it
    (empty span when the source index is never sampled by the upsample)."""
    starts = np.zeros(in_size, np.int64)
    ends = np.zeros(in_size, np.int64)
    flat = index_map[valid]
    if flat.size == 0:
        return starts, ends
    brk = np.flatnonzero(np.diff(flat)) + 1
    seg_start = np.concatenate([np.zeros(1, np.int64), brk])
    seg_end = np.concatenate([brk, np.array([flat.shape[0]], np.int64)])
    seg_val = flat[seg_start]
    starts[seg_val] = seg_start
    ends[seg_val] = seg_end
    return starts, ends


# ---------------------------------------------------------------------------
# Generic clamped 3-row vertical window pipeline stage.
# ---------------------------------------------------------------------------

class _RowWindowStage:
    """Push rows in increasing index; emits on_emit(i, collapse(in[clamp(i-1)],
    in[i], in[clamp(i+1)])) as soon as the inputs allow; flush() for the tail."""

    def __init__(
        self,
        total: int,
        collapse: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        on_emit: Callable[[int, np.ndarray], None],
    ) -> None:
        self._total = total
        self._collapse = collapse
        self._on_emit = on_emit
        self._rows: dict[int, np.ndarray] = {}
        self._next_input = 0
        self._next_emit = 0

    def push(self, row: np.ndarray) -> None:
        k = self._next_input
        self._rows[k] = row
        self._next_input += 1
        while self._next_emit < self._total and (self._next_emit + 1) <= k:
            self._emit(self._next_emit)
        self._trim()

    def flush(self) -> None:
        while self._next_emit < self._total:
            self._emit(self._next_emit)
        self._rows.clear()

    def _emit(self, i: int) -> None:
        lo = max(0, i - 1)
        hi = min(self._total - 1, i + 1)
        self._on_emit(i, self._collapse(self._rows[lo], self._rows[i], self._rows[hi]))
        self._next_emit = i + 1

    def _trim(self) -> None:
        keep_from = self._next_emit - 1
        for key in list(self._rows.keys()):
            if key < keep_from:
                del self._rows[key]


# ---------------------------------------------------------------------------
# Otsu over the 256-bin histogram (verbatim loop structure of 03b/02).
# ---------------------------------------------------------------------------

def _otsu_from_hist(hist: np.ndarray, total: int, sum_total: int) -> int:
    sum_foreground = 0.0
    weight_background = 0.0
    max_variance = 0.0
    threshold = 0
    for t in range(256):
        weight_background += hist[t]
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break
        sum_foreground += t * hist[t]
        mean_background = sum_foreground / weight_background
        mean_foreground = (float(sum_total) - sum_foreground) / weight_foreground
        variance = (
            weight_background * weight_foreground * (mean_background - mean_foreground) ** 2
        )
        if variance > max_variance:
            max_variance = variance
            threshold = t
    return threshold


# ---------------------------------------------------------------------------
# Streaming engine.
# ---------------------------------------------------------------------------

class _RowGridTissueMaskStream:
    """Row-by-row engine (P09), frozen verbatim: the byte-parity oracle of the
    block engine ``GridTissueMaskStream`` below (engine="reference").

    Feed uint8 RGB rows of the (W, H) source; obtain per-cell tissue counts.

    Bounded: peak live memory is a few decode/resample rings + O(wn) buffers +
    an (nyc x nxc) int64 counts plane.  The 0.25-scale blurred plane is staged
    to a delete-on-close temp file (``height/4 * width/4`` bytes at most).

    Usage::

        with GridTissueMaskStream(W, H) as eng:
            for band in row_bands:       # (n, W, 3) uint8, ascending rows
                eng.feed_rows(band)
            threshold = eng.finish()     # globally-exact Otsu
            counts = eng.cell_counts(256)  # (nyc, nxc) int64
    """

    def __init__(self, width: int, height: int, *, staging: IO[bytes] | None = None) -> None:
        self.width = int(width)
        self.height = int(height)
        self.wn = max(1, int(self.width * _SCALE))
        self.hn = max(1, int(self.height * _SCALE))
        self._bh, self._kh = _resample_coeffs(self.width, self.wn)
        self._bv, self._kv = _resample_coeffs(self.height, self.hn)
        kk_h = self._kh.shape[1]
        # Gather matrix for the horizontal pass: (wn, k) source column indices.
        # Coefficients beyond the per-row tap count are zero, so clamping the
        # index is safe and keeps the gather in bounds.
        self._h_idx = np.minimum(
            self._bh[:, 0:1] + np.arange(kk_h, dtype=np.int64)[None, :],
            self.width - 1,
        )
        self._ring: deque[tuple[int, np.ndarray]] = deque()  # (src row, (wn,3) uint8)
        self._next_out_row = 0
        self._next_in_row = 0
        self._hist = np.zeros(256, np.int64)
        self._sum_total = 0
        self._staging: IO[bytes] = staging if staging is not None else tempfile.TemporaryFile()
        self._own_staging = staging is None
        self._blur_stage0 = _RowWindowStage(self.hn, _vblur3_rows, self._on_blur_stage0)
        self._blur_stage1 = _RowWindowStage(self.hn, _vblur3_rows, self._on_blur_stage1)
        self._blur_stage2 = _RowWindowStage(self.hn, _vblur3_rows, self._on_blur_final)
        self._rows_out = 0
        self._threshold: int | None = None
        self._closed = False

    # -- pass 1: resize -> gray -> blur -> hist + staging ----------------- #

    def feed_rows(self, rows: np.ndarray) -> None:
        """Consume consecutive source rows shaped (n, W, 3) uint8, y-ascending."""
        if rows.ndim != 3 or rows.shape[1] != self.width or rows.shape[2] != 3:
            raise ValueError(f"feed_rows expects (n, {self.width}, 3), got {rows.shape}")
        if rows.dtype != np.uint8:
            rows = rows.astype(np.uint8)
        rows = np.ascontiguousarray(rows)
        for k in range(rows.shape[0]):
            self._feed_one(rows[k])

    def _feed_one(self, row: np.ndarray) -> None:
        self._ring.append((self._next_in_row, self._horizontal_row(row)))
        self._next_in_row += 1
        self._drain_vertical()

    def _horizontal_row(self, row: np.ndarray) -> np.ndarray:
        gathered = row[self._h_idx].astype(np.int64)  # (wn, k, 3)
        acc = (gathered * self._kh[:, :, None]).sum(axis=1)
        acc += 1 << (_PRECISION_BITS - 1)
        return _clip8(acc)

    def _drain_vertical(self) -> None:
        while self._next_out_row < self.hn:
            ymin = int(self._bv[self._next_out_row, 0])
            n = int(self._bv[self._next_out_row, 1])
            last_needed = ymin + n - 1
            if self._next_in_row - 1 < last_needed:
                return
            base = self._ring[0][0]
            acc = np.zeros((self.wn, 3), np.int64)
            kcoefs = self._kv[self._next_out_row, :n]
            for k in range(n):
                acc += self._ring[ymin + k - base][1].astype(np.int64) * int(kcoefs[k])
            acc += 1 << (_PRECISION_BITS - 1)
            small_rgb = _clip8(acc)
            gray = _rgb_to_l(small_rgb)
            # trim: rows strictly below the next output row's ymin are dead
            if self._next_out_row + 1 < self.hn:
                next_from = int(self._bv[self._next_out_row + 1, 0])
            else:
                next_from = ymin
            while self._ring and self._ring[0][0] < next_from:
                self._ring.popleft()
            self._next_out_row += 1
            self._blur_stage0.push(_hblur3_row(gray))

    def _on_blur_stage0(self, index: int, row: np.ndarray) -> None:
        self._blur_stage1.push(row)

    def _on_blur_stage1(self, index: int, row: np.ndarray) -> None:
        self._blur_stage2.push(row)

    def _on_blur_final(self, index: int, row: np.ndarray) -> None:
        self._staging.write(row.tobytes())
        self._hist += np.bincount(row, minlength=256)
        self._sum_total += int(row.sum(dtype=np.uint64))
        self._rows_out += 1

    # -- finish: global Otsu ----------------------------------------------- #

    def finish(self) -> int:
        """Flush all stages; return the global Otsu threshold of the blurred
        plane (identical to the legacy loop over np.histogram of the full
        materialized blurred image)."""
        if self._next_out_row < self.hn:
            raise RuntimeError(
                f"feed incomplete: {self._next_out_row}/{self.hn} resized rows emitted"
            )
        self._blur_stage0.flush()
        self._blur_stage1.flush()
        self._blur_stage2.flush()
        if hasattr(self._staging, "flush"):
            self._staging.flush()
        self._threshold = _otsu_from_hist(self._hist, self.hn * self.wn, self._sum_total)
        return self._threshold

    @property
    def threshold(self) -> int:
        if self._threshold is None:
            raise RuntimeError("call finish() first")
        return self._threshold

    # -- pass 2: threshold + Min/Max + NEAREST cell counting --------------- #

    def cell_counts(self, patch_size: int) -> np.ndarray:
        """Second pass over the staged blurred plane; return per-cell counts.

        counts[iy, ix] == int(patch_mask.sum()) of the legacy full-res mask
        for cell = rows [iy*size, iy*size+size) x cols [ix*size, ix*size+size).
        """
        if self._threshold is None:
            raise RuntimeError("call finish() before cell_counts")
        threshold = self._threshold
        size = int(patch_size)
        nyc = (self.height - size) // size + 1 if self.height >= size else 0
        nxc = (self.width - size) // size + 1 if self.width >= size else 0
        counts = np.zeros((nyc, nxc), np.int64)
        if nyc == 0 or nxc == 0:
            return counts

        row_map, row_ok = nearest_axis_map(self.hn, self.height)
        col_map, col_ok = nearest_axis_map(self.wn, self.width)
        rs, re_ = _map_spans(row_map, row_ok, self.hn)
        cs, ce = _map_spans(col_map, col_ok, self.wn)
        run_len_col = (ce - cs).astype(np.int64)
        starts = np.arange(nxc, dtype=np.int64) * size
        end_last = starts + size - 1  # window [a, a+size)
        c0 = col_map[starts]
        c1 = col_map[end_last]

        wn, hn = self.wn, self.hn
        staging = self._staging

        def read_blur_row(i: int) -> np.ndarray:
            staging.seek(i * wn)
            return np.frombuffer(staging.read(wn), dtype=np.uint8).copy()

        def on_cleaned(r: int, row_u8: np.ndarray) -> None:
            self._accumulate_row(
                counts, r, row_u8, rs, re_, cs, ce, run_len_col, starts, c0, c1, size, nyc
            )

        max_stage = _RowWindowStage(hn, _or_rows, lambda i, row: on_cleaned(i, row))
        min_stage = _RowWindowStage(
            hn, _and_rows, lambda i, row: max_stage.push(_clamped3(row, "or"))
        )

        for i in range(hn):
            binary = np.where(read_blur_row(i) > threshold, np.uint8(0), np.uint8(255))
            # note: legacy binary = (blur <= threshold) * 255
            min_stage.push(_clamped3(binary, "and"))
        min_stage.flush()
        max_stage.flush()
        return counts

    def _accumulate_row(
        self,
        counts: np.ndarray,
        r: int,
        bits_u8: np.ndarray,
        rs: np.ndarray,
        re_: np.ndarray,
        cs: np.ndarray,
        ce: np.ndarray,
        run_len_col: np.ndarray,
        starts: np.ndarray,
        c0: np.ndarray,
        c1: np.ndarray,
        size: int,
        nyc: int,
    ) -> None:
        """Fold one cleaned small row into the per-cell counts (NEAREST)."""
        rs_r = int(rs[r])
        re_r = int(re_[r])
        if re_r <= rs_r:
            return
        bits64 = (bits_u8 > 0).astype(np.int64)
        pref = np.concatenate([np.zeros(1, np.int64), np.cumsum(bits64 * run_len_col)])
        ov_left = ce[c0] - starts            # overlap of span c0 with window
        ov_right = starts + size - cs[c1]    # overlap of span c1 with window
        middle = pref[c1] - pref[c0 + 1]
        s_same = bits64[c0] * size
        s_diff = bits64[c0] * ov_left + middle + bits64[c1] * ov_right
        s_row = np.where(c0 == c1, s_same, s_diff)
        # distribute over overlapped cell rows iy (both are contiguous runs)
        cell_lo0 = rs_r // size
        cell_lo1 = (re_r - 1) // size
        for iy in range(cell_lo0, cell_lo1 + 1):
            if iy >= nyc:
                break
            cell_lo = iy * size
            mult = min(re_r, cell_lo + size) - max(rs_r, cell_lo)
            if mult > 0:
                counts[iy] += mult * s_row

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._own_staging:
                self._staging.close()
        except Exception:
            pass
        self._closed = True

    def __enter__(self) -> "GridTissueMaskStream":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ===========================================================================
# MỚI (P09 F-09): block-vectorized engine.
#
# Same integer arithmetic and SAME operation order as the row engine above
# (``_RowGridTissueMaskStream``, kept verbatim as the parity oracle); only the
# execution strategy changes: many rows per numpy call instead of one Python
# iteration per source row.  No formula, rounding step, clamp or Otsu loop is
# altered; every output is byte-identical (class A).  There is NO tolerance:
#
#   * horizontal BICUBIC pass: float64 GEMM over integer-valued doubles.  Each
#     product is <= 255 * |coef| (< 2**31) and every partial sum is an integer
#     far below 2**53, so IEEE-754 float64 + and * are exact and the result does
#     not depend on the BLAS summation order or FMA use.  ``+ 2**21``, scaling
#     by 2**-22 (a power of two), ``floor`` and ``clip`` then reproduce
#     ``(acc + 2**21) >> 22`` clamped to [0, 255] exactly (floor == arithmetic
#     shift for negative values).  ``_HorizontalPlan`` verifies the < 2**53 bound.
#   * vertical BICUBIC pass: int32 accumulators only when the worst-case row sum
#     255 * sum|coef| + 2**21 is PROVEN inside the int32 range for this geometry
#     (``_int_acc_dtype``), otherwise int64 (the row engine's dtype).
#   * gray / box blur: uint32 only when the worst-case numerator is proven below
#     2**32 (``_BOX_DTYPE`` / gray bound), otherwise uint64 (the row engine's dtype).
#   * histogram / sums / counts: integer sums, order-independent.
# ===========================================================================

_ENGINES = ("auto", "python", "cpp")
# "reference" = the frozen row-by-row engine, test oracle only (not a CLI choice).
_ENGINE_CHOICES = _ENGINES + ("reference",)

_H_BLOCK_MAX_ROWS = 64          # source rows resampled per horizontal block
_H_BLOCK_OUT_BYTES = 1 << 20    # cap of one (rows, wn, 3) uint8 block
_H_CHUNK_COLS = 16              # output columns per dense banded GEMM chunk
_V_BATCH_MAX_ROWS = 32          # output rows resampled per vertical batch
_V_BATCH_BYTES = 512 << 10      # cap of one vertical batch accumulator (two exist: acc + product)
_P2_BLOCK_MAX_ROWS = 64         # small rows per pass-2 block
_P2_BLOCK_BYTES = 256 << 10     # cap of one pass-2 int64 temporary (rows x wn x 8)

_F64_EXACT_LIMIT = float(2 ** 53)
_ROUND_F64 = float(1 << (_PRECISION_BITS - 1))
_INV_SCALE_F64 = 1.0 / float(1 << _PRECISION_BITS)  # power of two: the product is exact

# Native kernels (opt-in, P17 router): module + the functions a reviewed capability must list.
_NATIVE_MODULE = "mask_resample"
_NATIVE_FUNCTIONS = frozenset({"hresample_u8", "vresample_u8"})


def _as_int32(coeffs: np.ndarray) -> np.ndarray:
    """Exact int32 copy of fixed-point coefficients (refuses anything that would wrap)."""
    info = np.iinfo(np.int32)
    if coeffs.size and (int(coeffs.min()) < info.min or int(coeffs.max()) > info.max):
        raise ValueError("resample coefficients do not fit int32")
    return np.ascontiguousarray(coeffs, dtype=np.int32)


def mask_backend_from_config(path: Any) -> Any:
    """MỚI (P09 F-09): explicit, reviewed native capability for the mask passes.

    Same contract as ``spatial_pruning.backend_from_config`` (P20): ``None`` keeps the
    gate closed (returns None = the default capability-free router: ``auto`` -> numpy,
    ``cpp`` -> BackendUnavailable); otherwise the YAML must hold
    ``mask_resample: {native: {lib_dir, sha256, evidence}}`` and the binary is loaded
    only if its SHA-256 equals the reviewed digest.
    """
    if path is None:
        return None
    from src.utils.config import load_config
    from src.utils.cpp_backend import BackendRouter, Capability, NativeFileLoader

    entry = load_config(path)[_NATIVE_MODULE]["native"]
    digest, evidence = entry["sha256"], entry["evidence"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("mask_resample native sha256 must be 64 lowercase hexadecimal characters")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("mask_resample native evidence is required")
    return BackendRouter(loader=NativeFileLoader(entry["lib_dir"]), capabilities={
        _NATIVE_MODULE: Capability(_NATIVE_FUNCTIONS, digest, evidence)})


# Worst-case numerator of one box-blur pass: 255 * (ww + 2 * fw) + 2**23.
_BOX_MAX = 255 * _GB_WW + 2 * 255 * _GB_FW + (1 << 23)
_BOX_DTYPE: Any = np.uint32 if _BOX_MAX < (1 << 32) else np.uint64
# Worst-case numerator of convert("L"): 255 * (19595 + 38470 + 7471) + 0x8000.
_GRAY_DTYPE: Any = np.uint32 if 255 * 65536 + 0x8000 < (1 << 32) else np.uint64


class _CoeffCache:
    """Tiny bounded cache of ``_resample_coeffs`` (a pure function of two ints).

    The Python coefficient loops cost milliseconds per image; folders of many
    equally sized images (e.g. thousands of 224x224 PNGs) recompute identical
    coefficients for every file.  Returned arrays are read-only.  What stays cached
    after the engines are gone is bounded by ``_MAX_BYTES`` IN TOTAL (oldest entries
    are evicted first; an entry larger than the budget is never retained).
    """

    _MAX_ENTRIES = 16
    _MAX_BYTES = 2 << 20

    def __init__(self) -> None:
        self._items: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
        key = (int(in_size), int(out_size))
        with self._lock:
            hit = self._items.get(key)
        if hit is not None:
            return hit
        bounds, coeffs = _resample_coeffs(*key)
        bounds.setflags(write=False)
        coeffs.setflags(write=False)
        size = bounds.nbytes + coeffs.nbytes
        if size <= self._MAX_BYTES:
            with self._lock:
                if key not in self._items:
                    while self._items and (self._bytes + size > self._MAX_BYTES or len(self._items) >= self._MAX_ENTRIES):
                        old_b, old_k = self._items.pop(next(iter(self._items)))
                        self._bytes -= old_b.nbytes + old_k.nbytes
                    self._items[key] = (bounds, coeffs)
                    self._bytes += size
        return bounds, coeffs

    def nbytes(self) -> int:
        with self._lock:
            return self._bytes


_COEFF_CACHE = _CoeffCache()


def _int_acc_dtype(coeffs: np.ndarray) -> Any:
    """int32 when ``255 * sum(coef) + 2**21`` provably stays inside int32, else int64."""
    pos = np.where(coeffs > 0, coeffs, 0).sum(axis=1)
    neg = np.where(coeffs < 0, coeffs, 0).sum(axis=1)
    hi = 255 * int(pos.max()) + (1 << (_PRECISION_BITS - 1))
    lo = 255 * int(neg.min()) + (1 << (_PRECISION_BITS - 1))
    if hi <= np.iinfo(np.int32).max and lo >= np.iinfo(np.int32).min:
        return np.int32
    return np.int64


def _rgb_to_l_block(rgb: np.ndarray) -> np.ndarray:
    """``_rgb_to_l`` for (m, wn, 3) in the narrowest dtype proven overflow-free."""
    acc = rgb[..., 0].astype(_GRAY_DTYPE) * _GRAY_DTYPE(19595)
    acc += rgb[..., 1].astype(_GRAY_DTYPE) * _GRAY_DTYPE(38470)
    acc += rgb[..., 2].astype(_GRAY_DTYPE) * _GRAY_DTYPE(7471)
    acc += _GRAY_DTYPE(0x8000)
    acc >>= _GRAY_DTYPE(16)
    return acc.astype(np.uint8)


def _hblur3_block(gray: np.ndarray) -> np.ndarray:
    """Three horizontal box passes (``_hblur3_row``) over an (m, wn) uint8 block."""
    ww, fw, rnd = _BOX_DTYPE(_GB_WW), _BOX_DTYPE(_GB_FW), _BOX_DTYPE(1 << 23)
    shift = _BOX_DTYPE(24)
    cur = gray
    for _ in range(3):
        a = cur.astype(_BOX_DTYPE)
        side = np.empty_like(a)
        side[:, 1:] = a[:, :-1]          # left neighbour, edge-clamped
        side[:, :1] = a[:, :1]
        right = np.empty_like(a)
        right[:, :-1] = a[:, 1:]         # right neighbour, edge-clamped
        right[:, -1:] = a[:, -1:]
        side += right
        side *= fw
        a *= ww
        a += side
        a += rnd
        a >>= shift
        cur = a.astype(np.uint8)
    return cur


def _vblur3_block(lo: np.ndarray, mid: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """``_vblur3_rows`` over blocks (elementwise; any shape)."""
    ww, fw, rnd = _BOX_DTYPE(_GB_WW), _BOX_DTYPE(_GB_FW), _BOX_DTYPE(1 << 23)
    side = lo.astype(_BOX_DTYPE)
    side += hi.astype(_BOX_DTYPE)
    side *= fw
    a = mid.astype(_BOX_DTYPE)
    a *= ww
    a += side
    a += rnd
    a >>= _BOX_DTYPE(24)
    return a.astype(np.uint8)


def _clamped3_block(block: np.ndarray, op: str) -> np.ndarray:
    """``_clamped3`` along axis 1 of a (m, wn) uint8 0/255 block (edge-clamped)."""
    left = np.empty_like(block)
    left[:, 1:] = block[:, :-1]
    left[:, :1] = block[:, :1]
    right = np.empty_like(block)
    right[:, :-1] = block[:, 1:]
    right[:, -1:] = block[:, -1:]
    if op == "and":
        np.bitwise_and(left, block, out=left)
        np.bitwise_and(left, right, out=left)
    else:
        np.bitwise_or(left, block, out=left)
        np.bitwise_or(left, right, out=left)
    return left


class _HorizontalPlan:
    """Dense banded float64 coefficient chunks of the horizontal BICUBIC pass.

    Output column ``j`` reads ``bounds[j, 1]`` source columns starting at
    ``bounds[j, 0]`` with the fixed-point ``coeffs[j]`` (``_resample_coeffs``).  A
    chunk of ``chunk_cols`` consecutive outputs is a small dense (nj x span) matrix
    (zeros outside each row's own taps); applying it is a GEMM whose exactness is
    argued in the block-engine header.
    """

    def __init__(self, bounds: np.ndarray, coeffs: np.ndarray, chunk_cols: int = _H_CHUNK_COLS) -> None:
        wn, ksize = coeffs.shape
        worst = 255.0 * float(np.abs(coeffs).sum(axis=1).max()) + _ROUND_F64
        if not worst < _F64_EXACT_LIMIT:  # unreachable for BICUBIC; documents the proof
            raise ValueError("horizontal coefficients too large for exact float64 accumulation")
        taps = np.arange(ksize, dtype=np.int64)
        chunks: list[tuple[int, int, int, int, np.ndarray]] = []
        # Identical chunk matrices (every interior chunk when the width is a multiple of 4)
        # share ONE read-only array: the plan then costs a few KiB instead of wn * span * 8 B.
        shared: dict[tuple[tuple[int, ...], bytes], np.ndarray] = {}
        max_span = 1
        for j0 in range(0, wn, chunk_cols):
            j1 = min(wn, j0 + chunk_cols)
            xs = bounds[j0:j1, 0]
            ns = bounds[j0:j1, 1]
            xlo = int(xs.min())
            xhi = int((xs + ns).max())
            span = xhi - xlo
            dense = np.zeros((j1 - j0, span), np.float64)
            live = taps[None, :] < ns[:, None]
            rows = np.broadcast_to(np.arange(j1 - j0, dtype=np.int64)[:, None], live.shape)[live]
            cols = ((xs - xlo)[:, None] + taps[None, :])[live]
            dense[rows, cols] = coeffs[j0:j1][live]
            dense = shared.setdefault((dense.shape, dense.tobytes()), dense)
            dense.setflags(write=False)
            chunks.append((j0, j1, xlo, xhi, dense))
            max_span = max(max_span, span)
        self.chunks = chunks
        self.max_span = max_span
        self.chunk_cols = chunk_cols
        self.nbytes = sum(a.nbytes for a in shared.values())


def _gemm_chunks(views: Iterable[tuple[Any, ...]], rows_t: np.ndarray, x_off: int, out_t: np.ndarray) -> None:
    """MỚI (P09 F-09b): the exact float64 GEMM kernel of the horizontal pass for the plan chunks ``views``.

    ``rows_t`` is the (W', n, 3) column-major view of the source columns [x_off, x_off + W') and ``out_t`` the
    (wn, n, 3) view of the output rows; chunk (xlo, xhi) reads ``rows_t[xlo - x_off:xhi - x_off]``.  Extracted
    verbatim from ``_hresample_block`` (``x_off == 0`` there) so full-width and column-piece feeding run the
    SAME arithmetic: every product / partial sum is an integer < 2**53, hence exact in any order.
    """
    copyto, dot, floor = np.copyto, np.dot, np.floor
    minimum, maximum = np.minimum, np.maximum
    for xlo, xhi, j0, j1, dense, src3, src2, acc2, acc3 in views:
        copyto(src3, rows_t[xlo - x_off:xhi - x_off])   # uint8 -> float64 (exact)
        dot(dense, src2, out=acc2)                      # exact integer sums (see block-engine header)
        acc2 += _ROUND_F64                              # + 2**21
        acc2 *= _INV_SCALE_F64                          # * 2**-22: exact (power of two)
        floor(acc2, out=acc2)                           # == arithmetic >> 22
        minimum(acc2, 255.0, out=acc2)                  # clip8
        maximum(acc2, 0.0, out=acc2)
        copyto(out_t[j0:j1], acc3, casting="unsafe")    # integers in [0, 255] -> uint8


class _BlockWindowStage:
    """Block form of ``_RowWindowStage`` (identical emission semantics).

    Output row ``i`` = collapse(in[clamp(i-1)], in[i], in[clamp(i+1)]) with the
    row index clamped to [0, total-1].  ``push`` takes consecutive input rows
    shaped (m, ...) and hands every newly final run of output rows to
    ``on_emit(first_index, block)``; ``flush`` emits the tail after the last input.
    """

    def __init__(
        self,
        total: int,
        collapse: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        on_emit: Callable[[int, np.ndarray], None],
    ) -> None:
        self._total = total
        self._collapse = collapse
        self._on_emit = on_emit
        self._tail: np.ndarray | None = None  # inputs [_tail_lo, _n_in)
        self._tail_lo = 0
        self._n_in = 0
        self._next_emit = 0

    def push(self, rows: np.ndarray) -> None:
        if rows.shape[0] == 0:
            return
        if self._tail is None:
            cat, base = rows, self._n_in
        else:
            cat, base = np.concatenate((self._tail, rows)), self._tail_lo
        self._n_in += rows.shape[0]
        e0 = self._next_emit
        e1 = min(self._n_in - 1, self._total)  # output i needs input i + 1
        if e1 > e0:
            self._emit(cat, base, e0, e1, tail_clamped=False)
        keep_from = max(self._next_emit - 1, 0)
        self._tail = cat[keep_from - base:]
        self._tail_lo = keep_from

    def flush(self) -> None:
        e0 = self._next_emit
        if e0 < self._total and self._tail is not None:
            self._emit(self._tail, self._tail_lo, e0, self._total, tail_clamped=True)
        self._tail = None

    def _emit(self, cat: np.ndarray, base: int, e0: int, e1: int, *, tail_clamped: bool) -> None:
        mid = cat[e0 - base:e1 - base]
        if tail_clamped:  # the last row has no successor: in[clamp(i+1)] == in[total-1]
            hi = np.concatenate((cat[e0 + 1 - base:e1 - base], cat[e1 - 1 - base:e1 - base]))
        else:
            hi = cat[e0 + 1 - base:e1 + 1 - base]
        if e0 == 0:  # the first row has no predecessor: in[clamp(-1)] == in[0]
            lo = np.concatenate((cat[0:1], cat[0:e1 - 1 - base]))
        else:
            lo = cat[e0 - 1 - base:e1 - 1 - base]
        self._next_emit = e1
        self._on_emit(e0, self._collapse(lo, mid, hi))


class GridTissueMaskStream(_RowGridTissueMaskStream):
    """Feed uint8 RGB rows of the (W, H) source; obtain per-cell tissue counts.

    Public contract (unchanged): ``feed_rows`` / ``finish`` / ``cell_counts`` /
    ``threshold`` / ``close``; additive (P09 F-09b): ``feed_band_columns`` (a row band given
    as column pieces, e.g. the tiles of one tile row) and ``band_columns_bytes``.
    Engines: ``python`` = block-vectorized numpy;
    ``cpp`` = the same block pipeline with the two BICUBIC passes in the native
    ``mask_resample`` module (only with a reviewed capability, else
    BackendUnavailable); ``auto`` (default) = ``cpp`` when approved and loadable,
    else ``python``; ``reference`` = the frozen row-by-row engine (test oracle).
    Every engine yields identical bytes for the blurred plane, the Otsu threshold
    and the counts; ``route`` records which one ran.

    Bounded memory: a few block buffers (<= ~4 MiB each, independent of the image
    size), O(wn) per ring row, the (nyc x nxc) int64 counts and the delete-on-close
    staging file of the 0.25-scale blurred plane (``height/4 * width/4`` bytes).
    """

    def __init__(
        self,
        width: int,
        height: int,
        *,
        staging: IO[bytes] | None = None,
        engine: str = "auto",
        backend: Any = None,
        report: dict[str, Any] | None = None,
        threads: int = 1,
    ) -> None:
        """``backend``: a P17 ``BackendRouter`` carrying a reviewed ``mask_resample``
        capability (see ``mask_backend_from_config``); None = closed gate.  ``threads``:
        native row-range threads (1 = no extra thread; results never depend on it)."""
        if engine not in _ENGINE_CHOICES:
            raise ValueError(f"engine must be one of {_ENGINES}, got {engine!r}")
        if not 1 <= int(threads) <= 64:
            raise ValueError("threads must be in [1, 64]")
        self.engine = engine
        self.route: dict[str, Any] = report if report is not None else {}
        self.route.update(engine=engine)
        if engine == "reference":
            super().__init__(width, height, staging=staging)
            self.route.update(backend="python-reference", kernel="row loop")
            return
        self.width = int(width)
        self.height = int(height)
        self.wn = max(1, int(self.width * _SCALE))
        self.hn = max(1, int(self.height * _SCALE))
        self._threads = int(threads)
        self._bh, self._kh = _COEFF_CACHE.get(self.width, self.wn)
        self._bv, self._kv = _COEFF_CACHE.get(self.height, self.hn)
        self._select_kernels(engine, backend)
        # horizontal block geometry (the numpy kernel's scratch exists only on the python route)
        self._h_rows = max(1, min(_H_BLOCK_MAX_ROWS, _H_BLOCK_OUT_BYTES // (self.wn * 3)))
        if self._hplan is not None:
            self._h_in = np.empty(self._hplan.max_span * self._h_rows * 3, np.float64)
            self._h_out = np.empty(self._hplan.chunk_cols * self._h_rows * 3, np.float64)
        self._hview_cache: dict[int, list[tuple[Any, ...]]] = {}
        self._h_geom: tuple[np.ndarray, np.ndarray] | None = None  # MỚI (P09 F-09b): (xmin, xend) per output column
        # vertical batch geometry and state
        self._vdtype = _int_acc_dtype(self._kv)
        self._vcoef = self._kv.astype(self._vdtype)
        self._v_last = self._bv[:, 0] + self._bv[:, 1] - 1
        if self._v_last.shape[0] > 1 and bool(np.any(np.diff(self._v_last) < 0)):
            raise RuntimeError("vertical taps are not monotonic")  # impossible for PIL BICUBIC
        row_bytes = self.wn * 3 * np.dtype(self._vdtype).itemsize
        self._v_batch = max(1, min(_V_BATCH_MAX_ROWS, _V_BATCH_BYTES // row_bytes))
        if self._native is None:
            self._vacc = np.empty((self._v_batch, self.wn * 3), self._vdtype)
            self._vtmp = np.empty_like(self._vacc)
        self._vlive = np.empty((0, self.wn, 3), np.uint8)  # resized rows [_vlive_lo, _next_in_row)
        self._vlive_lo = 0
        self._next_out_row = 0
        self._next_in_row = 0
        self._hist = np.zeros(256, np.int64)
        self._sum_total = 0
        self._staging = staging if staging is not None else tempfile.TemporaryFile()
        self._own_staging = staging is None
        self._blur_stage0 = _BlockWindowStage(self.hn, _vblur3_block, self._on_blur_block0)
        self._blur_stage1 = _BlockWindowStage(self.hn, _vblur3_block, self._on_blur_block1)
        self._blur_stage2 = _BlockWindowStage(self.hn, _vblur3_block, self._on_blur_final_block)
        self._rows_out = 0
        self._threshold = None
        self._closed = False

    # -- kernel selection (python | native) ------------------------------- #

    def _select_kernels(self, engine: str, backend: Any) -> None:
        """Resolve the two resample kernels through the P17 router (cpp_backend).

        ``python`` never discovers or imports native code.  ``auto`` uses the native
        ``mask_resample`` module only when a reviewed capability (binary SHA-256 +
        evidence) is supplied and loads; otherwise it falls back to numpy BEFORE any
        native execution.  ``cpp`` refuses loudly (``BackendUnavailable``) when no
        approved module loads.  A native failure DURING execution is never replayed in
        Python (``NativeExecutionError``): its arguments/state may have changed.
        """
        self._native: tuple[Callable[..., Any], Callable[..., Any]] | None = None
        self._hplan: _HorizontalPlan | None = None
        if engine == "auto" and backend is None:
            # The default router has no capability: its answer is known without importing
            # the native layer (keeps the default route free of the router's import cost).
            self.route.update(backend="python-fallback", reason="parity capability quarantined")
        elif engine != "python":
            self._native = self._resolve_native(engine, backend)
        if self._native is None:
            self._hplan = _HorizontalPlan(self._bh, self._kh)
            if engine == "python":
                self.route.update(backend="python", reason="python requested")
            self.route.update(kernel="numpy float64 GEMM (exact integers)")
            return
        self._kh32 = _as_int32(self._kh)
        self._kv32 = _as_int32(self._kv)
        self._v_ymin = np.ascontiguousarray(self._bv[:, 0])
        self._v_taps = np.ascontiguousarray(self._bv[:, 1])
        self.route.update(kernel=f"native {_NATIVE_MODULE} (exact integers)", threads=self._threads)

    def _resolve_native(self, engine: str, backend: Any) -> tuple[Callable[..., Any], Callable[..., Any]] | None:
        try:
            from src.utils.cpp_backend import BackendRouter
        except ImportError:  # module loaded outside the repository: no P17 router
            if engine == "cpp":
                raise RuntimeError("mask engine 'cpp' needs the native router src.utils.cpp_backend") from None
            self.route.update(backend="python-fallback", reason="native router not importable")
            return None
        router = backend if backend is not None else BackendRouter()
        hfun = router.resolve(_NATIVE_MODULE, "hresample_u8", engine)  # cpp: raises BackendUnavailable
        vfun = router.resolve(_NATIVE_MODULE, "vresample_u8", engine) if hfun is not None else None
        record = router.report().get(_NATIVE_MODULE, {})
        self.route.update({k: v for k, v in record.items() if k in ("backend", "reason", "generation", "evidence")})
        if hfun is None or vfun is None:
            self.route["backend"] = "python-fallback"
            return None
        return hfun, vfun

    def _native_call(self, which: int, *args: Any) -> None:
        assert self._native is not None
        try:
            self._native[which](*args)
        except Exception as error:  # noqa: BLE001 - re-raised as the P17 no-replay error
            from src.utils.cpp_backend import NativeExecutionError

            name = ("hresample_u8", "vresample_u8")[which]
            self.route.update(backend="failed", reason=f"native {type(error).__name__}; no retry")
            raise NativeExecutionError(f"{_NATIVE_MODULE}.{name}: native {type(error).__name__}; no fallback") from None

    # -- pass 1: resize -> gray -> blur -> hist + staging ------------------ #

    def feed_rows(self, rows: np.ndarray) -> None:
        """Consume consecutive source rows shaped (n, W, 3) uint8, y-ascending."""
        if self.engine == "reference":
            super().feed_rows(rows)
            return
        if rows.ndim != 3 or rows.shape[1] != self.width or rows.shape[2] != 3:
            raise ValueError(f"feed_rows expects (n, {self.width}, 3), got {rows.shape}")
        if rows.dtype != np.uint8:
            rows = rows.astype(np.uint8)
        # rows beyond the image height are never read by any resample tap
        usable = max(0, min(rows.shape[0], self.height - self._next_in_row))
        step = self._h_rows
        for b0 in range(0, usable, step):
            block = rows[b0:min(b0 + step, usable)]
            self._push_resized(self._hresample_block(block))

    def _hresample_block(self, rows: np.ndarray) -> np.ndarray:
        """Horizontal BICUBIC pass of ``n`` rows: bytes of ``_horizontal_row`` per row."""
        n = rows.shape[0]
        if n > self._h_rows:  # scratch buffers are sized for one block
            return np.concatenate(
                [self._hresample_block(rows[b:b + self._h_rows]) for b in range(0, n, self._h_rows)]
            )
        out = np.empty((n, self.wn, 3), np.uint8)
        if self._native is not None:
            self._native_call(0, np.ascontiguousarray(rows), self._bh, self._kh32, out, self._threads)
            return out
        rows_t = rows.transpose(1, 0, 2)  # (W, n, 3) view: output columns become the leading axis
        out_t = out.transpose(1, 0, 2)    # (wn, n, 3) view
        _gemm_chunks(self._hviews(n), rows_t, 0, out_t)  # SỬA (P09 F-09b): loop moved to the shared kernel, unchanged
        return out

    def _hviews(self, n: int) -> list[tuple[Any, ...]]:
        """Per-chunk scratch views for blocks of ``n`` rows (cached: n is almost always the
        same).  Views alias ``_h_in`` / ``_h_out``; chunks are processed one after the other."""
        views = self._hview_cache.get(n)
        if views is None:
            if len(self._hview_cache) >= 4:
                self._hview_cache.clear()
            views = []
            for j0, j1, xlo, xhi, dense in self._hplan.chunks:
                span, nj = xhi - xlo, j1 - j0
                src3 = self._h_in[: span * n * 3].reshape(span, n, 3)
                acc2 = self._h_out[: nj * n * 3].reshape(nj, n * 3)
                views.append((xlo, xhi, j0, j1, dense, src3, src3.reshape(span, n * 3), acc2,
                              acc2.reshape(nj, n, 3)))
            self._hview_cache[n] = views
        return views

    # -- pass 1, column-piece entry (MỚI, P09 F-09b) ------------------------ #

    @staticmethod
    def band_columns_bytes(width: int, rows: int) -> int:
        """Bytes ``feed_band_columns`` holds for ``rows`` source rows of a ``width``-wide source: the
        horizontally resized rows, ``rows x int(width / 4) x 3`` uint8 (1/4 of the raw band)."""
        return int(rows) * max(1, int(int(width) * _SCALE)) * 3

    def feed_band_columns(self, rows: int, pieces: Iterable[np.ndarray]) -> None:
        """Consume the next ``rows`` source rows delivered as consecutive COLUMN pieces.

        ``pieces`` yields arrays shaped (rows, w_i, 3) uint8 in ascending x whose widths sum to the source
        width -- typically the tiles of one tile row, left to right.  The outcome is byte-identical to
        ``feed_rows(np.concatenate(list(pieces), axis=1))`` (class A: the horizontal pass of an output column
        reads only its own taps, see ``_hresample_pieces``), but the engine holds one piece, the few carried raw
        columns and the horizontally resized band (``band_columns_bytes``) -- never a full-width raw band.
        Pieces are consumed lazily and each one is released before the next one is requested.
        """
        n = int(rows)
        if self.engine == "reference":  # frozen row engine: needs full-width rows (test oracle, not bounded)
            parts = [np.asarray(p) for p in pieces]
            band = np.concatenate(parts, axis=1) if parts else np.empty((n, 0, 3), np.uint8)
            if band.shape[0] != n:
                raise ValueError(f"feed_band_columns expects {n} rows, got {band.shape[0]}")
            self.feed_rows(band)
            return
        if n < 1 or self._next_in_row + n > self.height:
            raise ValueError(f"feed_band_columns: {n} rows do not fit the {self.height - self._next_in_row} remaining")
        old = self._vlive
        keep = old.shape[0]
        buf = np.empty((keep + n, self.wn, 3), np.uint8)  # [live rows | the n new horizontally resized rows]
        buf[:keep] = old
        self._vlive = np.empty((0, self.wn, 3), np.uint8)  # the ring now lives inside buf (``old`` is a few rows)
        try:
            self._hresample_pieces(n, pieces, buf[keep:])
        except BaseException:
            self._vlive = old  # a refused / failed band leaves the engine exactly as it was
            raise
        del old
        self._vlive = buf
        del buf
        self._next_in_row += n
        self._drain_vertical_block()
        live = self._vlive
        if live.base is not None and 2 * live.nbytes <= live.base.nbytes:
            self._vlive = live.copy()  # the few live rows must not pin the whole band until the next one

    def _column_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """(xmin, xend) of every output column: its taps are the source columns [xmin, xend)."""
        if self._h_geom is None:
            xmin = np.ascontiguousarray(self._bh[:, 0])
            xend = xmin + self._bh[:, 1]
            if xmin.shape[0] > 1 and bool(np.any(np.diff(xmin) < 0) or np.any(np.diff(xend) < 0)):
                raise RuntimeError("horizontal taps are not monotonic")  # impossible for PIL BICUBIC
            self._h_geom = (xmin, xend)
        return self._h_geom

    def _hresample_pieces(self, n: int, pieces: Iterable[np.ndarray], dest: np.ndarray) -> None:
        """Horizontal BICUBIC pass of an ``n``-row band given as column pieces, into ``dest`` (n, wn, 3).

        Output column j depends on the source columns [xmin_j, xend_j) only, and xmin / xend never decrease with
        j.  After each piece every column whose taps lie inside the columns received so far is computed (numpy
        route: each whole plan chunk; native route: the ready column range) with the arithmetic of
        ``_hresample_block``; the raw columns from the next uncomputed column's xmin on stay in ``win`` for the
        next piece.  ``dest`` therefore equals the full-width result byte for byte, whatever the piece widths.
        """
        xmin, xend = self._column_geometry()
        chunks = self._hplan.chunks if self._native is None else None
        win = np.empty((n, 0, 3), np.uint8)  # raw columns [win_x0, x)
        win_x0 = x = done = chunk = 0        # done: output columns computed (a chunk boundary on the numpy route)
        it = iter(pieces)
        while True:
            piece = next(it, None)
            if piece is None:
                break
            arr = np.ascontiguousarray(piece)
            if arr.dtype != np.uint8:
                arr = arr.astype(np.uint8)
            if arr.ndim != 3 or arr.shape[0] != n or arr.shape[2] != 3:
                raise ValueError(f"column piece must be shaped ({n}, w, 3), got {arr.shape}")
            if x + arr.shape[1] > self.width:
                raise ValueError(f"column pieces exceed the source width {self.width}")
            win = np.concatenate((win, arr), axis=1) if win.shape[1] else arr
            x += arr.shape[1]
            ready = int(np.searchsorted(xend, x, side="right"))  # columns whose taps all lie below x
            if chunks is not None:
                last = chunk
                while last < len(chunks) and chunks[last][1] <= ready:
                    last += 1
                if last > chunk:
                    self._hresample_chunk_range(win, win_x0, dest, chunk, last)
                    chunk, done = last, chunks[last - 1][1]
            elif ready > done:
                self._hresample_native_range(win, win_x0, dest, done, ready)
                done = ready
            keep_from = int(xmin[done]) if done < self.wn else x
            if keep_from > win_x0:
                # always a COPY of the few carried columns (a view would pin the whole piece)
                win = (win[:, keep_from - win_x0:].copy() if keep_from < x else np.empty((n, 0, 3), np.uint8))
                win_x0 = keep_from
            piece = arr = None  # released before the next piece is requested
        if x != self.width or done != self.wn:
            raise ValueError(f"column pieces cover {x} of {self.width} columns")

    def _hresample_chunk_range(self, win: np.ndarray, win_x0: int, dest: np.ndarray, k0: int, k1: int) -> None:
        """Numpy route: plan chunks [k0, k1) over the raw columns ``win`` (source columns from ``win_x0``)."""
        n = win.shape[0]
        step = self._h_rows
        for r0 in range(0, n, step):
            m = min(step, n - r0)
            rows_t = win[r0:r0 + m].transpose(1, 0, 2)
            out_t = dest[r0:r0 + m].transpose(1, 0, 2)
            _gemm_chunks(self._hviews(m)[k0:k1], rows_t, win_x0, out_t)

    def _hresample_native_range(self, win: np.ndarray, win_x0: int, dest: np.ndarray, j0: int, j1: int) -> None:
        """Native route: output columns [j0, j1) over the raw columns ``win``; the tap bounds are shifted to
        the window (``hresample_u8`` indexes its own ``src``)."""
        n, nj = win.shape[0], j1 - j0
        bounds = self._bh[j0:j1].copy()
        bounds[:, 0] -= win_x0
        coeffs = self._kh32[j0:j1]
        step = max(1, min(n, _H_BLOCK_OUT_BYTES // (nj * 3)))
        for r0 in range(0, n, step):
            m = min(step, n - r0)
            out = np.empty((m, nj, 3), np.uint8)
            self._native_call(0, win[r0:r0 + m], bounds, coeffs, out, self._threads)
            dest[r0:r0 + m, j0:j1] = out

    def _push_resized(self, resized: np.ndarray) -> None:
        if self._vlive.shape[0] == 0:
            self._vlive = resized
        else:
            self._vlive = np.concatenate((self._vlive, resized))
        self._next_in_row += resized.shape[0]
        self._drain_vertical_block()

    def _drain_vertical_block(self) -> None:
        ready = int(np.searchsorted(self._v_last, self._next_in_row - 1, side="right"))
        while self._next_out_row < ready:
            i0 = self._next_out_row
            i1 = min(ready, i0 + self._v_batch)
            small = self._vresample_rows(i0, i1)
            self._next_out_row = i1
            # rows strictly below the next output row's first tap are dead
            keep_from = int(self._bv[i1, 0]) if i1 < self.hn else int(self._bv[i1 - 1, 0])
            drop = min(max(0, keep_from - self._vlive_lo), self._vlive.shape[0])
            if drop:
                self._vlive = self._vlive[drop:]
                self._vlive_lo += drop
            self._blur_stage0.push(_hblur3_block(_rgb_to_l_block(small)))

    def _vresample_rows(self, i0: int, i1: int) -> np.ndarray:
        """Vertical BICUBIC pass for output rows [i0, i1): bytes of ``_drain_vertical``."""
        live, lo = self._vlive, self._vlive_lo
        ymin = self._bv[i0:i1, 0]
        if int(ymin[0]) < lo or int(self._v_last[i1 - 1]) - lo >= live.shape[0]:
            raise RuntimeError("vertical ring invariant violated")  # internal bug, never data
        m = i1 - i0
        flat = live.reshape(live.shape[0], self.wn * 3)
        if self._native is not None:
            small = np.empty((m, self.wn * 3), np.uint8)
            self._native_call(
                1, flat, self._v_ymin[i0:i1], self._v_taps[i0:i1], self._kv32[i0:i1], lo, small, self._threads
            )
            return small.reshape(m, self.wn, 3)
        acc, tmp = self._vacc[:m], self._vtmp[:m]
        acc.fill(1 << (_PRECISION_BITS - 1))
        coef = self._vcoef[i0:i1]
        last = flat.shape[0] - 1
        for k in range(int(self._bv[i0:i1, 1].max())):
            idx = ymin + (k - lo)
            np.clip(idx, 0, last, out=idx)  # taps past a row's own count carry coefficient 0
            np.multiply(flat[idx], coef[:, k:k + 1], out=tmp, dtype=self._vdtype)
            acc += tmp
        np.right_shift(acc, _PRECISION_BITS, out=acc)
        np.clip(acc, 0, 255, out=acc)
        return acc.astype(np.uint8).reshape(m, self.wn, 3)

    def close(self) -> None:
        """Close the staging file and drop every block buffer at once.

        The blur stages hold bound methods of this engine (a reference cycle); without
        this the buffers of a closed engine would wait for the cyclic garbage collector,
        and a folder of many small images would pile them up (measured: +5 MB peak RSS
        over 160 images of 224x224 before this release)."""
        super().close()
        if self.engine == "reference":
            return
        self._blur_stage0 = self._blur_stage1 = self._blur_stage2 = None  # type: ignore[assignment]
        self._hplan = None
        self._hview_cache = {}
        self._h_geom = None
        self._h_in = self._h_out = self._vacc = self._vtmp = None
        self._vlive = np.empty((0, self.wn, 3), np.uint8)
        self._native = None

    def _on_blur_block0(self, index: int, rows: np.ndarray) -> None:
        self._blur_stage1.push(rows)

    def _on_blur_block1(self, index: int, rows: np.ndarray) -> None:
        self._blur_stage2.push(rows)

    def _on_blur_final_block(self, index: int, rows: np.ndarray) -> None:
        self._staging.write(memoryview(np.ascontiguousarray(rows)).cast("B"))
        self._hist += np.bincount(rows.ravel(), minlength=256)
        self._sum_total += int(rows.sum(dtype=np.uint64))
        self._rows_out += rows.shape[0]

    # -- pass 2: threshold + Min/Max + NEAREST cell counting --------------- #

    def cell_counts(self, patch_size: int) -> np.ndarray:
        """Second pass over the staged blurred plane; return per-cell counts.

        counts[iy, ix] == int(patch_mask.sum()) of the legacy full-res mask
        for cell = rows [iy*size, iy*size+size) x cols [ix*size, ix*size+size).
        """
        if self.engine == "reference":
            return super().cell_counts(patch_size)
        if self._threshold is None:
            raise RuntimeError("call finish() before cell_counts")
        threshold = self._threshold
        size = int(patch_size)
        nyc = (self.height - size) // size + 1 if self.height >= size else 0
        nxc = (self.width - size) // size + 1 if self.width >= size else 0
        counts = np.zeros((nyc, nxc), np.int64)
        if nyc == 0 or nxc == 0:
            return counts

        row_map, row_ok = nearest_axis_map(self.hn, self.height)
        col_map, col_ok = nearest_axis_map(self.wn, self.width)
        rs, re_ = _map_spans(row_map, row_ok, self.hn)
        cs, ce = _map_spans(col_map, col_ok, self.wn)
        run_len_col = (ce - cs).astype(np.int64)
        starts = np.arange(nxc, dtype=np.int64) * size
        end_last = starts + size - 1  # window [a, a+size)
        c0 = col_map[starts]
        c1 = col_map[end_last]
        ov_left = ce[c0] - starts            # overlap of span c0 with window
        ov_right = starts + size - cs[c1]    # overlap of span c1 with window
        same = c0 == c1
        wn, hn = self.wn, self.hn

        def on_cleaned(first: int, block: np.ndarray) -> None:
            self._accumulate_block(
                counts, first, block, rs, re_, run_len_col, c0, c1, ov_left, ov_right, same, size, nyc
            )

        max_stage = _BlockWindowStage(hn, _or_rows, on_cleaned)
        min_stage = _BlockWindowStage(
            hn, _and_rows, lambda first, block: max_stage.push(_clamped3_block(block, "or"))
        )
        block_rows = max(1, min(_P2_BLOCK_MAX_ROWS, _P2_BLOCK_BYTES // (wn * 8)))
        staging = self._staging
        staging.seek(0)
        for i0 in range(0, hn, block_rows):
            m = min(block_rows, hn - i0)
            raw = staging.read(m * wn)
            if len(raw) != m * wn:
                raise RuntimeError("blurred-plane staging is truncated")
            plane = np.frombuffer(raw, dtype=np.uint8).reshape(m, wn)
            # note: legacy binary = (blur <= threshold) * 255
            binary = np.where(plane > threshold, np.uint8(0), np.uint8(255))
            min_stage.push(_clamped3_block(binary, "and"))
        min_stage.flush()
        max_stage.flush()
        return counts

    @staticmethod
    def _accumulate_block(
        counts: np.ndarray,
        r0: int,
        bits_u8: np.ndarray,
        rs: np.ndarray,
        re_: np.ndarray,
        run_len_col: np.ndarray,
        c0: np.ndarray,
        c1: np.ndarray,
        ov_left: np.ndarray,
        ov_right: np.ndarray,
        same: np.ndarray,
        size: int,
        nyc: int,
    ) -> None:
        """Fold cleaned small rows [r0, r0+m) into the per-cell counts (NEAREST)."""
        m = bits_u8.shape[0]
        rs_b = rs[r0:r0 + m]
        re_b = re_[r0:r0 + m]
        has = re_b > rs_b
        if not bool(has.any()):
            return
        bits64 = (bits_u8 > 0).astype(np.int64)
        pref = np.zeros((m, bits64.shape[1] + 1), np.int64)
        np.cumsum(bits64 * run_len_col, axis=1, out=pref[:, 1:])
        middle = pref[:, c1] - pref[:, c0 + 1]
        b0, b1 = bits64[:, c0], bits64[:, c1]
        s_row = np.where(same, b0 * size, b0 * ov_left + middle + b1 * ov_right)  # (m, nxc)
        # distribute over the overlapped cell rows (each small row spans a contiguous run)
        lo_cell = rs_b[has] // size
        hi_cell = (re_b[has] - 1) // size
        for iy in range(int(lo_cell.min()), min(int(hi_cell.max()), nyc - 1) + 1):
            cell_lo = iy * size
            mult = np.minimum(re_b, cell_lo + size) - np.maximum(rs_b, cell_lo)
            mult = np.where(has & (mult > 0), mult, 0)
            sel = np.flatnonzero(mult)
            if sel.size:
                counts[iy] += mult[sel] @ s_row[sel]
