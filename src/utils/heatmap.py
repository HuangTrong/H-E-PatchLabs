"""Patch-grid rasterization and heatmap rendering shared by 07b and 07d.

Why this module exists
----------------------
07b_make_heatmap.py and 07d_make_vlm_heatmap.py were near-identical copies of a
broken implementation, so the fix lives in one place and both scripts became
thin CLIs.

The bug it fixes
----------------
The old code used ``downsample`` (default 8) as the *coordinate divisor* while
patch coordinates are spaced by the patch stride (512 px in the Chula exports)::

    canvas = np.zeros((max_y // 8 + 1, max_x // 8 + 1))     # 13k x 13k = 1.4 GB
    canvas[int(y // 8), int(x // 8)] += score               # one pixel per patch

For the real 15,670-patch slide that allocated 112,466,497 cells to hold 15,670
values (0.014% fill) and produced a near-black image with isolated dots -- plus
a 15,670-iteration Python loop.

What it does instead
--------------------
* infer the patch stride straight from the coordinates (gcd of the unique
  coordinate differences, robust to missing/dropped tiles),
* map coordinates onto that grid: 116 x 185 = 21,460 cells for the same slide,
  a 5,240x reduction, 73% filled,
* aggregate with ``np.add.at`` (vectorized, no Python loop),
* keep empty cells as NaN so background is visually distinct from a real score
  of 0.0 (the old ``jet`` render made them the same dark blue),
* render with an explicit vmin/vmax and a colorbar so the image is readable,
* composite the overlay with a real alpha channel (``Image.blend`` ignores the
  alpha channel entirely, so the old ``alpha=120`` did nothing) and align the
  heat grid to the thumbnail by coordinate extent instead of stretching it.

ANOMALY_SCORING session
------------------------
* ``apply_eb_shrinkage`` adds optional empirical-Bayes shrinkage of per-cell
  means toward a global/prior mean for grids with sparsely populated cells
  (small ``n_c``). It returns a brand-new ``PatchGrid`` -- the grid passed in
  (and therefore the raw score channel) is never mutated, so callers can
  render both the raw and the shrunk heatmap side by side.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

LOGGER = logging.getLogger("heatmap")

DEFAULT_STRIDE = 256
Aggregation = Literal["mean", "max"]


@dataclass
class PatchGrid:
    """Scores rasterized onto the slide's own patch lattice.

    ``values`` is (rows, cols) float32 with NaN where no patch exists.
    ``origin``/``stride`` map a cell back to slide pixel coordinates:
        slide_x = origin_x + col * stride_x
    """

    values: np.ndarray
    counts: np.ndarray
    origin: tuple[float, float]
    stride: tuple[int, int]

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape  # type: ignore[return-value]

    @property
    def fill_ratio(self) -> float:
        return float((self.counts > 0).mean())

    def extent(self) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) in slide pixels covered by the grid."""
        rows, cols = self.values.shape
        x0, y0 = self.origin
        return x0, y0, x0 + cols * self.stride[0], y0 + rows * self.stride[1]

    def stats(self) -> dict[str, Any]:
        finite = self.values[np.isfinite(self.values)]
        return {
            "grid_shape": [int(self.values.shape[0]), int(self.values.shape[1])],
            "stride": [int(self.stride[0]), int(self.stride[1])],
            "n_cells": int(self.values.size),
            "n_filled": int((self.counts > 0).sum()),
            "fill_ratio": round(self.fill_ratio, 6),
            "mean": round(float(finite.mean()), 6) if finite.size else None,
            "max": round(float(finite.max()), 6) if finite.size else None,
        }


def infer_stride(values: np.ndarray, fallback: int = DEFAULT_STRIDE) -> int:
    """Patch stride along one axis, from the gcd of unique coordinate gaps.

    gcd (not min) so a slide whose tissue skips columns still lands on the true
    lattice: gaps of 512/1024/1536 all give 512.
    """
    unique = np.unique(np.rint(np.asarray(values, dtype=np.float64)).astype(np.int64))
    if unique.size < 2:
        return int(fallback)
    diffs = np.diff(unique)
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return int(fallback)
    stride = int(np.gcd.reduce(diffs))
    return stride if stride > 0 else int(fallback)


def rasterize_scores(
    x: np.ndarray,
    y: np.ndarray,
    scores: np.ndarray,
    stride: tuple[int, int] | int | None = None,
    aggregation: Aggregation = "mean",
    max_cells: int = 40_000_000,
) -> PatchGrid:
    """Place per-patch scores on the slide's patch lattice. Vectorized."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if not (len(x) == len(y) == len(scores)):
        raise ValueError(f"Length mismatch: x={len(x)} y={len(y)} scores={len(scores)}")
    if len(x) == 0:
        raise ValueError("No patches to rasterize")
    if aggregation not in ("mean", "max"):
        raise ValueError(f"Unsupported aggregation '{aggregation}'")

    if stride is None:
        stride_x, stride_y = infer_stride(x), infer_stride(y)
    elif isinstance(stride, int):
        stride_x = stride_y = int(stride)
    else:
        stride_x, stride_y = int(stride[0]), int(stride[1])
    stride_x, stride_y = max(1, stride_x), max(1, stride_y)

    x0, y0 = float(x.min()), float(y.min())
    cols = np.rint((x - x0) / stride_x).astype(np.int64)
    rows = np.rint((y - y0) / stride_y).astype(np.int64)
    n_cols, n_rows = int(cols.max()) + 1, int(rows.max()) + 1

    if n_rows * n_cols > max_cells:
        raise ValueError(
            f"Refusing to allocate a {n_rows} x {n_cols} grid ({n_rows * n_cols} cells) for "
            f"{len(x)} patches. Inferred stride was ({stride_x}, {stride_y}); pass an explicit "
            "--stride if the coordinates are not on a regular lattice."
        )

    counts = np.zeros((n_rows, n_cols), dtype=np.int32)
    np.add.at(counts, (rows, cols), 1)

    if aggregation == "mean":
        totals = np.zeros((n_rows, n_cols), dtype=np.float64)
        np.add.at(totals, (rows, cols), scores)
        values = np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)
    else:
        values = np.full((n_rows, n_cols), -np.inf, dtype=np.float64)
        np.maximum.at(values, (rows, cols), scores)
        values[counts == 0] = np.nan

    grid = PatchGrid(
        values=values.astype(np.float32),
        counts=counts,
        origin=(x0, y0),
        stride=(stride_x, stride_y),
    )
    LOGGER.info(
        "Rasterized %d patches onto %dx%d cells (stride=%dx%d, fill=%.1f%%)",
        len(x), n_rows, n_cols, stride_x, stride_y, 100 * grid.fill_ratio,
    )
    return grid


def apply_eb_shrinkage(grid: PatchGrid, kappa: float = 5.0, prior_mean: float | None = None) -> PatchGrid:
    """Empirical-Bayes (James-Stein-style) shrinkage of per-cell means toward a
    global (or supplied) prior mean, for grids with sparsely populated cells.

        theta_hat_c = (n_c * m_c + kappa * mu) / (n_c + kappa)

    ``grid.values`` already holds m_c (NaN where n_c == 0); ``grid.counts``
    holds n_c. ``mu`` defaults to the grid's own finite-cell mean (a slide-
    level empirical prior) when ``prior_mean`` is not given.

    Cells with n_c == 0 stay NaN (there is nothing to shrink; filling them
    with the pure prior would misleadingly imply an observation that does not
    exist).

    Returns a NEW PatchGrid -- the input grid (and therefore the raw score
    channel) is left untouched, so callers can render both.
    """
    if kappa < 0:
        raise ValueError("kappa must be >= 0")

    counts = grid.counts.astype(np.float64)
    values = grid.values.astype(np.float64)
    finite = values[np.isfinite(values)]
    mu = float(prior_mean) if prior_mean is not None else (float(finite.mean()) if finite.size else 0.0)

    numerator = counts * np.nan_to_num(values, nan=0.0) + kappa * mu
    denominator = counts + kappa
    with np.errstate(invalid="ignore", divide="ignore"):
        shrunk = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    shrunk = np.where(counts > 0, shrunk, np.nan).astype(np.float32)

    return PatchGrid(values=shrunk, counts=grid.counts, origin=grid.origin, stride=grid.stride)


def grid_to_rgba(
    grid: PatchGrid,
    cmap: str = "inferno",
    vmin: float | None = 0.0,
    vmax: float | None = 1.0,
    alpha: float = 1.0,
) -> np.ndarray:
    """Colorize the grid to (rows, cols, 4) uint8 with alpha=0 on empty cells."""
    import matplotlib

    colormap = matplotlib.colormaps[cmap]
    finite = grid.values[np.isfinite(grid.values)]
    low = float(vmin) if vmin is not None else (float(finite.min()) if finite.size else 0.0)
    high = float(vmax) if vmax is not None else (float(finite.max()) if finite.size else 1.0)
    if high <= low:
        high = low + 1e-6

    normalized = (np.nan_to_num(grid.values, nan=low) - low) / (high - low)
    rgba = (colormap(np.clip(normalized, 0.0, 1.0)) * 255).astype(np.uint8)
    rgba[..., 3] = np.where(grid.counts > 0, int(np.clip(alpha, 0.0, 1.0) * 255), 0)
    return rgba


def render_heatmap(
    grid: PatchGrid,
    output_path: str | Path,
    title: str | None = None,
    cmap: str = "inferno",
    vmin: float | None = 0.0,
    vmax: float | None = 1.0,
    colorbar_label: str = "anomaly score",
    cell_pixels: int = 6,
    max_pixels: int = 4000,
) -> Path:
    """Write a readable PNG: one patch = one cell, colorbar, NaN background white."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    rows, cols = grid.shape
    scale = min(cell_pixels, max(1, max_pixels // max(rows, cols)))
    fig_w = max(3.0, cols * scale / 100)
    fig_h = max(2.5, rows * scale / 100)

    colormap = matplotlib.colormaps[cmap].with_extremes(bad="white")
    figure, axes = plt.subplots(figsize=(fig_w + 1.2, fig_h), dpi=100)
    image = axes.imshow(
        np.ma.masked_invalid(grid.values),
        cmap=colormap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        origin="upper",
    )
    axes.set_xlabel(f"patch column (stride {grid.stride[0]} px)")
    axes.set_ylabel(f"patch row (stride {grid.stride[1]} px)")
    if title:
        axes.set_title(title, fontsize=10)
    figure.colorbar(image, ax=axes, fraction=0.035, pad=0.02, label=colorbar_label)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def render_overlay(
    grid: PatchGrid,
    thumbnail_path: str | Path,
    output_path: str | Path,
    alpha: float = 0.5,
    cmap: str = "inferno",
    vmin: float | None = 0.0,
    vmax: float | None = 1.0,
    slide_size: tuple[int, int] | None = None,
) -> Path | None:
    """Alpha-composite the heat grid onto a slide thumbnail, aligned by coordinates.

    The thumbnail is assumed to span the whole slide. Slide dimensions default to
    the coordinate extent plus one patch; pass ``slide_size`` when the real WSI
    dimensions are known and the tissue does not reach the slide border.
    """
    from PIL import Image

    thumb_file = Path(thumbnail_path).expanduser().resolve()
    if not thumb_file.exists():
        LOGGER.warning("Thumbnail not found, skipping overlay: %s", thumb_file)
        return None

    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(thumb_file) as handle:
        thumbnail = handle.convert("RGBA")
    thumb_w, thumb_h = thumbnail.size

    rows, cols = grid.shape
    x0, y0, x1, y1 = grid.extent()
    slide_w, slide_h = slide_size if slide_size else (x1, y1)
    if slide_w <= 0 or slide_h <= 0:
        LOGGER.warning("Degenerate slide size (%s, %s); skipping overlay", slide_w, slide_h)
        return None

    scale_x, scale_y = thumb_w / float(slide_w), thumb_h / float(slide_h)
    box = (
        max(0, int(round(x0 * scale_x))),
        max(0, int(round(y0 * scale_y))),
        min(thumb_w, int(round(x1 * scale_x))),
        min(thumb_h, int(round(y1 * scale_y))),
    )
    target_w, target_h = max(1, box[2] - box[0]), max(1, box[3] - box[1])

    heat = Image.fromarray(grid_to_rgba(grid, cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha))
    heat = heat.resize((target_w, target_h), Image.NEAREST)

    overlay = thumbnail.copy()
    overlay.alpha_composite(heat, dest=(box[0], box[1]))
    overlay.convert("RGB").save(path)
    LOGGER.info("Overlay written to %s (heat placed at %s of a %dx%d thumbnail)", path, box, thumb_w, thumb_h)
    return path


def load_score_npz(npz_path: str | Path, score_key: str = "anomaly_score") -> dict[str, np.ndarray]:
    """Read x/y/score arrays from a pipeline .npz, closing the file properly."""
    npz_file = Path(npz_path).expanduser().resolve()
    if not npz_file.exists():
        raise FileNotFoundError(f"Score NPZ not found: {npz_file}")
    with np.load(npz_file, allow_pickle=False) as data:
        if score_key not in data:
            available = ", ".join(sorted(data.files))
            raise KeyError(f"'{score_key}' not in {npz_file.name} (available: {available})")
        record = {
            "x": np.asarray(data["x"], dtype=np.float64) if "x" in data else None,
            "y": np.asarray(data["y"], dtype=np.float64) if "y" in data else None,
            "score": np.asarray(data[score_key], dtype=np.float32),
            "score_source": (
                data["score_source"][0].decode("utf-8") if "score_source" in data else "unknown"
            ),
        }
    if record["x"] is None or record["y"] is None:
        raise KeyError(f"{npz_file.name} has no x/y coordinates; cannot build a spatial heatmap")
    return record


def find_thumbnail(slide_id: str, search_dirs: list[str | Path], suffixes: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff")) -> Path | None:
    """Locate a thumbnail for a slide (mask thumbs from 02, or a raw slide image)."""
    for directory in search_dirs:
        base = Path(directory).expanduser()
        if not base.exists():
            continue
        for stem in (f"{slide_id}_thumb", slide_id):
            for suffix in suffixes:
                candidate = base / f"{stem}{suffix}"
                if candidate.exists():
                    return candidate
    return None
