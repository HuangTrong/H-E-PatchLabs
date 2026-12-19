"""
cpp_accel.py — Unified Python adapter for C++ acceleration modules

This module provides a unified interface to the C++ Core/Shim modules,
with automatic fallback to Python implementations when C++ modules
are unavailable.

Architecture:
  • C++ modules (Core/Shim): src/cpp/bindings/*_bind.cpp
  • Python fallbacks: use existing Python implementations
  • This adapter: src/utils/cpp_accel.py

Usage:
  >>> from src.utils import cpp_accel as accel
  >>> accel.cosine_topk(queries, bank, topk=10)
  >>> accel.backend_report()

Dispatch provenance is available through backend_report(); default native gates are closed.
"""

from __future__ import annotations

from functools import wraps
from importlib.util import find_spec
from inspect import Parameter, signature
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.utils.cpp_backend import BackendRouter, NativeExecutionError
from src.utils.logger import get_logger

LOGGER = get_logger("cpp_accel")
_DEFAULT_BACKEND = BackendRouter()


def _dispatch(module: str, function: str) -> Callable:
    """MỚI: Keep legacy arguments; add explicit keyword engine/backend injection."""
    def decorate(reference: Callable) -> Callable:
        reference_signature = signature(reference)
        @wraps(reference)
        def wrapped(*args: Any, engine: str = "auto", backend: BackendRouter | None = None,
                    **kwargs: Any) -> Any:
            router = backend if backend is not None else _DEFAULT_BACKEND
            native = router.resolve(module, function, engine)
            if native is None:
                return reference(*args, **kwargs)
            # Bind/default arguments before execution, without retrying invalid calls.
            bound = reference_signature.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)
            if "path" in arguments:
                arguments["path"] = str(arguments["path"])
            try:
                result = native(**arguments)
            except MemoryError:
                if module not in {"hdf5_stream", "memguard"}:
                    # SỬA: keep other modules' existing no-replay error contract.
                    router._record(module, backend="failed", reason="native MemoryError; no retry", function=function)
                    raise NativeExecutionError(f"{module}.{function}: native MemoryError; no fallback") from None
                # MỚI (P19): preserve the admission signal; never replay native I/O.
                from src.utils.h5_chunk_adapter import TaskTooLarge
                router._record(module, backend="failed", reason="native memory admission; no retry", function=function)
                raise TaskTooLarge(f"{module}.{function}: memory budget exceeded; split request") from None
            except Exception as error:
                router._record(module, backend="failed", reason=f"native {type(error).__name__}; no retry", function=function)
                raise NativeExecutionError(f"{module}.{function}: native {type(error).__name__}; no fallback") from None
            if reference.__name__ == "get_h5_shape":
                return (result["n_rows"], result["dim"])
            return result
        # SỬA: Introspection exposes the same additive keywords accepted by calls.
        wrapped.__signature__ = reference_signature.replace(parameters=[
            *reference_signature.parameters.values(),
            Parameter("engine", Parameter.KEYWORD_ONLY, default="auto", annotation=str),
            Parameter("backend", Parameter.KEYWORD_ONLY, default=None, annotation=BackendRouter | None),
        ])
        return wrapped
    return decorate


# ============================================================================
# Fallback imports (lazy)
# ============================================================================

def _get_h5py_streaming():
    """Get Python HDF5 streaming fallback."""
    from src.kernel import streaming
    return streaming


def _get_gpu_fallback():
    """Get GPU fallback for kNN."""
    from src.utils import gpu
    return gpu


def _get_heatmap_fallback():
    """Get heatmap Python implementation."""
    from src.utils import heatmap
    return heatmap


def _get_slide_reader_fallback():
    """Get slide reader fallback."""
    from src.utils import slide_reader
    return slide_reader


# ============================================================================
# HDF5 functions
# ============================================================================



@_dispatch("hdf5_stream", "read_aligned_chunk")
def read_aligned_chunk(path: str | Path, start: int, stop: int, *,
                       include_features: bool = True, budget_bytes: int = 64 * 1024**2,
                       live_bytes: int = 0) -> dict:
    """SỬA (P19): bounded aligned read; exact coordinates and IDs, no scientific math."""
    from src.utils.h5_chunk_adapter import read_chunk
    return read_chunk(path, start, stop, include_features=include_features,
                      budget_bytes=budget_bytes, live_bytes=live_bytes)


@_dispatch("hdf5_stream", "estimate_chunk_bytes")
def estimate_h5_chunk_bytes(path: str | Path, start: int, stop: int,
                            include_features: bool = True) -> int:
    """MỚI: reserve live buffers, conversions, IDs, caches and decoded storage chunks."""
    from src.utils.h5_chunk_adapter import estimate_chunk_bytes
    return estimate_chunk_bytes(path, start, stop, include_features)


@_dispatch("hdf5_stream", "probe_h5_shape")
def get_h5_shape(path: str | Path) -> tuple[int, int]:
    """SỬA: strict metadata-only probe; malformed sources never synthesize rows."""
    from src.utils.h5_chunk_adapter import probe_shape
    return probe_shape(path)


# ============================================================================
# kNN functions
# ============================================================================



@_dispatch("knn", "cosine_topk")
def cosine_topk(
    queries: np.ndarray,
    bank: np.ndarray,
    topk: int,
    exclude_mask: np.ndarray | None = None,
    *,
    use_half: bool = False,
    query_chunk: int = 4096,
    bank_chunk: int = 262144,
    n_threads: int = 1
) -> np.ndarray:
    """
    Compute cosine top-k similarity.

    Falls back to gpu.topk_similarity_gpu if C++ module unavailable.
    """


    # Python fallback
    gpu_mod = _get_gpu_fallback()
    return gpu_mod.topk_similarity_gpu(
        queries, bank, topk,
        bank_exclude_mask=exclude_mask,
        query_chunk=query_chunk,
        bank_chunk=bank_chunk
    )


# ============================================================================
# Heatmap functions
# ============================================================================



@_dispatch("heatmap", "rasterize_mean_sparse")
def rasterize_mean_sparse(
    rows: np.ndarray,
    cols: np.ndarray,
    scores: np.ndarray,
    n_rows_grid: int,
    n_cols_grid: int
) -> np.ndarray:
    """Rasterize sparse scores using mean aggregation."""


    # Python fallback: compute directly
    heatmap_mod = _get_heatmap_fallback()

    # Build grid
    totals = np.zeros((n_rows_grid, n_cols_grid), dtype=np.float64)
    counts = np.zeros((n_rows_grid, n_cols_grid), dtype=np.int32)
    np.add.at(totals, (rows, cols), scores.astype(np.float64))
    np.add.at(counts, (rows, cols), 1)

    # Compute mean, NaN for empty
    with np.errstate(invalid="ignore"):
        result = np.where(counts > 0, totals / counts, np.nan)

    return result.astype(np.float32)


@_dispatch("heatmap", "rasterize_max_sparse")
def rasterize_max_sparse(
    rows: np.ndarray,
    cols: np.ndarray,
    scores: np.ndarray,
    n_rows_grid: int,
    n_cols_grid: int
) -> np.ndarray:
    """Rasterize sparse scores using max aggregation."""


    # Python fallback: compute directly
    result = np.full((n_rows_grid, n_cols_grid), -np.inf, dtype=np.float64)
    np.maximum.at(result, (rows, cols), scores.astype(np.float64))
    result = np.where(np.isfinite(result), result, np.nan).astype(np.float32)

    return result


@_dispatch("heatmap", "apply_eb_shrinkage")
def apply_eb_shrinkage(
    values: np.ndarray,
    counts: np.ndarray,
    kappa: float = 5.0,
    prior_mean: float | None = None
) -> np.ndarray:
    """
    Apply Empirical-Bayes shrinkage.

    Formula: θ̂_c = (n_c · m_c + κ · μ) / (n_c + κ)
    """


    # Python fallback
    heatmap_mod = _get_heatmap_fallback()
    grid = heatmap_mod.PatchGrid(
        values=values,
        counts=counts,
        origin=(0.0, 0.0),
        stride=(1, 1)
    )
    shrunk = heatmap_mod.apply_eb_shrinkage(grid, kappa=kappa, prior_mean=prior_mean)
    return shrunk.values


# ============================================================================
# WSI tile functions
# ============================================================================



# MỚI: Context ownership and geometry validation are shared by Python callers.
class WsiTileReader:
    """One source/job per process; RGB output, level-0 OpenSlide origins.

    # SỬA (PB-008): every route follows the native border contract -- the
    requested origin is kept and pixels outside the image are black (0),
    including negative origins and windows entirely outside the image
    (= SlideReader.read_window(..., pad=True)); in-image pixels are unchanged.
    Scientific color/intensity transforms remain those of the Python reference.
    Python DecodeBudget remains cumulative; native buffers have per-call bounds.
    """

    def __init__(self, path: str | Path, *, engine: str = "auto",
                 backend: BackendRouter | None = None, output_bytes: int = 64 * 1024**2,
                 scratch_bytes: int = 8 * 1024**2, cache_bytes: int = 16 * 1024**2,
                 decoder_bytes: int = 16 * 1024**2) -> None:
        import os
        from threading import RLock
        from src.utils.cpp_backend import BackendUnavailable
        self._pid = os.getpid()
        self._lock = RLock()
        self._path = Path(path).expanduser().resolve()
        self._closed = False
        self._reader = None
        self._native = None
        self._level = None
        self._output_bytes = _wsi_int(output_bytes, "output_bytes")
        if self._output_bytes <= 0:
            raise ValueError("output_bytes must be positive")
        scratch_bytes = _wsi_int(scratch_bytes, "scratch_bytes")
        cache_bytes = _wsi_int(cache_bytes, "cache_bytes")
        decoder_bytes = _wsi_int(decoder_bytes, "decoder_bytes")
        if scratch_bytes < 4 or cache_bytes < 0 or decoder_bytes < 0:
            raise ValueError("Invalid WSI memory budgets")
        router = backend if backend is not None else _DEFAULT_BACKEND
        factory = router.resolve("wsi_tile", "WsiReader", engine)
        if factory is not None:
            probe = _get_slide_reader_fallback().inspect_reader_source(self._path)
            # A vendor probe alone is not a channel policy for OME/multichannel.
            supported = bool(probe.get("openslide_vendor")) and not probe.get("is_ome") and probe.get("samples") in (None, 3)
            if not supported:
                if engine == "cpp":
                    raise BackendUnavailable("Source has no approved native RGB route")
                router._record("wsi_tile", backend="python-fallback", reason="source capability unavailable", function="WsiReader")
                factory = None
        if factory is not None:
            try:
                self._native = factory(str(self._path), cache_bytes=cache_bytes,
                    output_bytes=output_bytes, scratch_bytes=scratch_bytes, decoder_bytes=decoder_bytes)
            except Exception as error:
                raise NativeExecutionError(f"WSI constructor failed: {type(error).__name__}; no fallback") from None

    def _check_owner(self) -> None:
        import os
        if self._pid != os.getpid():
            raise RuntimeError("WSI context belongs to another process")
        if self._closed:
            raise RuntimeError("WSI context is closed")

    def read_tile(self, level: int, x: int, y: int, w: int, h: int) -> np.ndarray:
        """Return independent contiguous RGB uint8; never publish partial reads."""
        self._check_owner()
        level, x, y, w, h = (_wsi_int(v, n) for v, n in zip(
            (level,x,y,w,h), ("level","x","y","w","h")))
        if level < 0 or level > 2**31-1 or w <= 0 or h <= 0:
            raise ValueError("Invalid tile size or level")
        if w*h*3 > self._output_bytes:
            raise MemoryError("WSI RGB output exceeds allocation budget")
        if x == -(2**63) or y == -(2**63) or x+w > 2**63-1 or y+h > 2**63-1:
            raise OverflowError("WSI coordinate range exceeds int64")
        with self._lock:
            self._check_owner()
            if self._native is not None:
                try:
                    return self._native.read_tile(level,x,y,w,h)
                except Exception as error:
                    self._native.close()
                    self._closed = True
                    raise NativeExecutionError(f"WSI read failed: {type(error).__name__}; no fallback") from None
            if self._reader is None or self._level != level:
                if self._reader is not None:
                    self._reader.close()
                self._reader = _get_slide_reader_fallback().SlideReader(self._path, level)
                self._level = level
            try:
                reader = self._reader
                if reader.backend != "tifffile":
                    # SỬA (PB-008): pad=True is the native border (black, origin kept).
                    return np.array(reader.read_window(x,y,w,h,pad=True), dtype=np.uint8, order="C")
                return _tiff_rgb_window(reader,x,y,w,h,self._output_bytes)
            except Exception:
                self.close()
                raise

    def close(self) -> None:
        """Release handles on completion/error; safe to call repeatedly."""
        import os
        if self._pid != os.getpid():
            raise RuntimeError("WSI context belongs to another process")
        with self._lock:
            self._closed = True
            if self._native is not None:
                self._native.close()
            if self._reader is not None:
                self._reader.close()
                self._reader = None

    def __enter__(self) -> "WsiTileReader":
        self._check_owner()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def _wsi_int(value: int, name: str) -> int:
    """Reject floats/bools and narrowing overflow before decoder entry."""
    import operator
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    result = operator.index(value)
    if not -(2**63) <= result < 2**63:
        raise OverflowError(f"{name} exceeds int64")
    return result


def _tiff_rgb_window(reader: Any, x: int, y: int, w: int, h: int,
                     output_bytes: int) -> np.ndarray:
    """Preserve P05 integer scaling; do not infer an OME policy.

    # SỬA (PB-008): native border contract -- black (0) outside the image, requested
    origin kept (negative origins and windows entirely outside included). Only the
    in-image part is decoded, through a fully-inside read_window, so the conversion
    working set is unchanged and in-image pixels are byte-identical to before.
    """
    from src.utils.slide_reader import ChannelPolicyUndefined
    probe = reader._probe  # materialized by reader.backend, metadata only
    if probe.get("is_ome") and probe.get("ome_sizec") not in (1, 3):
        raise ChannelPolicyUndefined("Explicit OME channel conversion policy required")
    # SỬA: Reserve native values, scaling/clip temporaries, RGB repeat and pad.
    itemsize = np.dtype(probe["dtype"]).itemsize
    samples = int(probe["samples"])
    conversion_bytes = samples * (itemsize + 4 * max(itemsize, 4)) + 9
    if w*h*conversion_bytes > output_bytes:
        raise MemoryError("TIFF conversion working buffers exceed budget")
    x0, y0 = max(0,x), max(0,y)
    x1, y1 = min(int(reader.width),x+w), min(int(reader.height),y+h)
    if x1 <= x0 or y1 <= y0:
        if samples not in (1, 3, 4):
            raise ChannelPolicyUndefined("Explicit channel conversion policy required")
        return np.zeros((h,w,3),dtype=np.uint8)
    arr = reader.read_window(x0,y0,x1-x0,y1-y0)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.integer):
            arr = (arr.astype(np.float32) / np.iinfo(arr.dtype).max * 255).clip(0,255).astype(np.uint8)
        else:
            arr = (arr*255).clip(0,255).astype(np.uint8)
    if arr.shape[2] == 1:
        arr = np.repeat(arr,3,axis=2)
    elif arr.shape[2] == 4:
        arr = arr[:,:,:3]
    elif arr.shape[2] != 3:
        raise ChannelPolicyUndefined("Explicit channel conversion policy required")
    result = np.zeros((h,w,3),dtype=np.uint8)  # SỬA (PB-008): black border (was 255)
    result[y0-y:y1-y,x0-x:x1-x] = arr
    return result


def read_tile(path: str | Path, level: int, x: int, y: int, w: int, h: int, *,
              engine: str = "auto", backend: BackendRouter | None = None) -> np.ndarray:
    """SỬA: Rectangular RGB read; use WsiTileReader to reuse a job handle."""
    with WsiTileReader(path, engine=engine, backend=backend) as reader:
        return reader.read_tile(level,x,y,w,h)


def prefetch_tiles(keys: list, max_batch: int = 64, *, engine: str = "auto",
                   backend: BackendRouter | None = None) -> int:
    """SỬA: Synchronous <=64 batch; mixed jobs and decode errors fail explicitly."""
    max_batch = _wsi_int(max_batch,"max_batch")
    if not 0 < max_batch <= 64 or len(keys) > max_batch:
        raise ValueError("Split prefetch into batches of at most 64 tiles")
    if not keys:
        router = backend if backend is not None else _DEFAULT_BACKEND
        router.resolve("wsi_tile", "WsiReader", engine)
        return 0
    def field(key: Any, name: str) -> Any:
        return key[name] if isinstance(key, dict) else getattr(key,name)
    path = Path(field(keys[0],"path")).expanduser().resolve()
    if any(Path(field(k,"path")).expanduser().resolve() != path for k in keys):
        raise ValueError("One slide per prefetch job")
    with WsiTileReader(path, engine=engine, backend=backend) as reader:
        for key in keys:
            reader.read_tile(*(field(key,name) for name in ("level","x","y","w","h")))
    return len(keys)


@_dispatch("wsi_tile", "set_cache_budget_mb")
def set_cache_budget_mb(mb: int = 512) -> None:
    """Python owns no tile cache; validate the shared API parameter."""
    if _wsi_int(mb,"mb") < 0:
        raise ValueError("Cache budget must be nonnegative")


@_dispatch("wsi_tile", "get_cache_info")
def get_cache_info() -> dict:
    """Python fallback retains no global slide handle or tile payload."""
    return {"current_bytes": 0, "hits": 0, "misses": 0}


# ============================================================================
# Spatial index functions
# ============================================================================



class QuadTreeWrapper:
    """Wrapper for QuadTree C++ class."""

    def __init__(self, width: int, height: int, max_depth: int = 6, *,
                 engine: str = "auto", backend: BackendRouter | None = None):
        self._cpp = None
        self._py = None
        router = backend if backend is not None else _DEFAULT_BACKEND
        native = router.resolve("spatial_index", "QuadTree", engine)
        if native is not None:
            try:
                self._cpp = native(width, height, max_depth)
            except Exception as error:
                router._record("spatial_index", backend="failed", reason=f"native {type(error).__name__}; no retry")
                raise NativeExecutionError("spatial_index.QuadTree: native constructor failed; no fallback") from None
            return


        # Python fallback: simple list-based implementation
        self._py = {
            "width": width,
            "height": height,
            "max_depth": max_depth,
            "tiles": []
        }

    def build_from_mask(self, mask: np.ndarray) -> None:
        if self._cpp is not None:
            self._cpp.build_from_mask(mask)
        else:
            # Simple Python fallback: compute tissue ratio per tile
            from src.utils.heatmap import rasterize_scores
            # This is a simplified fallback
            self._py["mask"] = mask

    def build_from_coords(self, x: np.ndarray, y: np.ndarray) -> None:
        if self._cpp is not None:
            self._cpp.build_from_coords(x, y)
        else:
            self._py["x"] = x
            self._py["y"] = y

    def get_tissue_tiles(self, tile_size: int, min_ratio: float = 0.05) -> list[dict]:
        if self._cpp is not None:
            return self._cpp.get_tissue_tiles(tile_size, min_ratio)

        # Python fallback: simple brute-force
        result = []
        for y0 in range(0, self._py["height"], tile_size):
            for x0 in range(0, self._py["width"], tile_size):
                x1 = min(x0 + tile_size, self._py["width"])
                y1 = min(y0 + tile_size, self._py["height"])

                if "mask" in self._py:
                    mask = self._py["mask"]
                    tile = mask[y0:y1, x0:x1]
                    tissue_ratio = (tile > 0).mean()
                elif "x" in self._py:
                    x, y = self._py["x"], self._py["y"]
                    mask = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
                    tissue_ratio = mask.mean() if len(mask) > 0 else 0.0
                else:
                    tissue_ratio = 0.0

                if tissue_ratio >= min_ratio:
                    result.append({
                        "x0": x0, "y0": y0,
                        "x1": x1, "y1": y1,
                        "tissue_ratio": tissue_ratio
                    })
        return result


def tissue_tiles(width: int, height: int, tile_size: int,
                 mask: np.ndarray | None = None,
                 x: np.ndarray | None = None,
                 y: np.ndarray | None = None,
                 min_ratio: float = 0.05, *, engine: str = "auto",
                 backend: BackendRouter | None = None) -> list[dict]:
    """Get tissue tiles from mask or coordinates."""
    qt = QuadTreeWrapper(width, height, engine=engine, backend=backend)
    if mask is not None:
        qt.build_from_mask(mask)
    elif x is not None and y is not None:
        qt.build_from_coords(x, y)
    return qt.get_tissue_tiles(tile_size, min_ratio)


# ============================================================================
# Memory guard functions
# ============================================================================



@_dispatch("memguard", "get_memory_info")
def get_memory_info() -> dict:
    """Get comprehensive memory information."""


    # Python fallback
    try:
        import psutil
        mem = psutil.virtual_memory()
        result = {
            "ram_total_mb": int(mem.total / (1024 * 1024)),
            "ram_available_mb": int(mem.available / (1024 * 1024)),
            "ram_used_mb": int(mem.used / (1024 * 1024)),
            "vram_total_mb": -1,
            "vram_available_mb": -1,
            "vram_used_mb": -1,
            "gpu_count": 0,
        }

        # Try CUDA
        try:
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info(0)
                result["vram_total_mb"] = int(total // 1024**2)
                result["vram_available_mb"] = int(free // 1024**2)
                result["vram_used_mb"] = int((total-free) // 1024**2)
                result["gpu_count"] = torch.cuda.device_count()
        except Exception:
            pass

        return result
    except (ImportError, OSError, RuntimeError):
        return {
            "ram_total_mb": -1,
            "ram_available_mb": -1,
            "ram_used_mb": -1,
            "vram_total_mb": -1,
            "vram_available_mb": -1,
            "vram_used_mb": -1,
            "gpu_count": 0,
        }


@_dispatch("memguard", "get_available_ram_mb")
def get_available_ram_mb() -> int:
    """Get available RAM in MB."""

    try:
        import psutil
        return int(psutil.virtual_memory().available / (1024 * 1024))
    except (ImportError, OSError, RuntimeError):
        return -1


@_dispatch("memguard", "get_available_vram_mb")
def get_available_vram_mb() -> int:
    """Get available VRAM in MB."""

    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.mem_get_info(0)[0] // 1024**2)
    except Exception:
        pass
    return -1


@_dispatch("memguard", "suggest_chunk_rows")
def suggest_chunk_rows(row_bytes: int, target_mb: int,
                       min_chunk: int = 1024, max_chunk: int = 1048576) -> int:
    """Suggest optimal chunk size based on available memory."""

    # SỬA (P19): hard cap overrides preferred minimum; all arithmetic is integral.
    from src.utils.h5_chunk_adapter import TaskTooLarge, integer
    row_bytes = integer(row_bytes, "row_bytes", minimum=1)
    target_mb = integer(target_mb, "target_mb", minimum=1)
    min_chunk = integer(min_chunk, "min_chunk", minimum=1)
    max_chunk = integer(max_chunk, "max_chunk", minimum=1)
    if max_chunk < min_chunk:
        raise ValueError("max_chunk must be >= min_chunk")
    if target_mb > (2**63-1) // 1024**2:
        raise OverflowError("target_mb overflows int64 bytes")
    rows = (target_mb * 1024**2) // row_bytes
    if not rows:
        raise TaskTooLarge("One row exceeds hard budget")
    return min(rows, max_chunk)


def memory_availability(*, engine: str = "auto", backend: BackendRouter | None = None) -> dict:
    """MỚI: typed unknown for admission; compatibility -1 never becomes a budget."""
    info = get_memory_info(engine=engine, backend=backend)
    return {kind: {"available_mb": value if isinstance(value := info.get(f"{kind}_available_mb"), int)
                  and not isinstance(value, bool) and value >= 0 else None,
                  "status": "known" if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else "unknown"}
            for kind in ("ram", "vram")}


def require_memory_budget(kind: str, *, reserve_mb: int = 0, engine: str = "auto",
                          backend: BackendRouter | None = None) -> int:
    """MỚI: fail closed when measurement is unknown or reserve consumes capacity."""
    from src.utils.h5_chunk_adapter import TaskTooLarge, integer
    if kind not in {"ram", "vram"}:
        raise ValueError("kind must be ram or vram")
    reserve_mb = integer(reserve_mb, "reserve_mb")
    available = memory_availability(engine=engine, backend=backend)[kind]["available_mb"]
    if available is None:
        raise RuntimeError("Memory availability unknown; explicit supervised budget required")
    if available <= reserve_mb:
        raise TaskTooLarge("No measured memory budget remains")
    return available - reserve_mb


# ============================================================================
# Backend report
# ============================================================================

def backend_report(*, backend: BackendRouter | None = None) -> dict:
    """SỬA: Return actual dispatch provenance without importing native modules."""
    report = (backend if backend is not None else _DEFAULT_BACKEND).report()
    report["MISSING_DEPENDENCIES"] = [
        f"{name} (for Python fallback)" for name in ("h5py", "psutil") if find_spec(name) is None
    ]
    return report


# SỬA: Legacy capability flags represent default parity gates, not disk presence.
HAS_CPP_HDF5 = False
HAS_CPP_KNN = False
HAS_CPP_HEATMAP = False
HAS_CPP_WSI_TILE = False
HAS_CPP_SPATIAL_INDEX = False
HAS_CPP_MEMGUARD = False
