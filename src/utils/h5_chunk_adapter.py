"""MỚI (P19): strict bounded adapter; scientific values and row order are invariant.

Budgets cover the controlled I/O working set, including caller-declared retained
buffers. Whole-process RSS still requires the existing per-job OS supervisor.
"""
from __future__ import annotations

import math
import operator
from pathlib import Path
from typing import Any

import h5py
import numpy as np

INT64_MAX = 2**63 - 1
DEFAULT_BUDGET = 64 * 1024**2
BASE_RESERVE = 8 * 1024**2


class TaskTooLarge(MemoryError):
    """A request cannot fit; caller may split row ranges without changing values."""


def integer(value: int, name: str, *, minimum: int = 0) -> int:
    """Reject bool, floating coercion, negative values and signed overflow."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    result = operator.index(value)
    if result < minimum:
        raise ValueError(f"{name} below minimum")
    if result > INT64_MAX:
        raise OverflowError(f"{name} exceeds int64")
    return result


def validated_path(path: str | Path) -> str:
    """Reject private writer candidates; verify published generation via P03."""
    source = Path(path).expanduser().resolve(strict=True)
    if source.suffix.lower() not in {".h5", ".hdf5"} or any(
        part.startswith((".txn-", ".merge-", ".feature-progress-", ".checkpoint", ".feature-checkpoint"))
        or part.lower().endswith((".tmp", ".part", ".partial")) for part in source.parts
    ):
        raise ValueError("Uncommitted HDF5 candidate is not readable")
    if ".artifact-generations" in source.parts:
        from src.utils.artifact_transactions import resolve_generation
        index = source.parts.index(".artifact-generations")
        root = Path(*source.parts[:index])
        snapshot = resolve_generation(root)
        if snapshot.file(source.relative_to(snapshot.directory).as_posix()) != source:
            raise ValueError("Generation not published")
    return str(source)


def _validate(handle: h5py.File, dataset: str) -> tuple[int, int]:
    """Metadata only: malformed/short arrays fail before any payload allocation."""
    if not dataset or "/" in dataset:
        raise ValueError("Root dataset name required")
    keys = (dataset, "coords", "x", "y", "patch_id")
    for key in keys:
        link = handle.get(key, getlink=True)
        if link is not None and not isinstance(link, h5py.HardLink):
            raise ValueError("Self-contained hard-linked datasets required")
        if key in handle:
            ds = handle[key]
            if not isinstance(ds, h5py.Dataset) or ds.is_virtual or ds.external:
                raise ValueError("Self-contained dataset required")
    feature = handle[dataset]
    if feature.ndim != 2 or feature.shape[1] <= 0 or feature.dtype.kind != "f" or feature.dtype.itemsize not in (4, 8):
        raise ValueError("Features must be floating (N,D), D>0")
    n, d = map(int, feature.shape)
    if ("x" in handle) != ("y" in handle) or ("coords" not in handle and "x" not in handle):
        raise ValueError("Aligned coordinates required")
    for key in keys[1:]:
        if key not in handle:
            continue
        ds = handle[key]
        if ds.shape != ((n, 2) if key == "coords" else (n,)):
            raise ValueError("Misaligned dataset shape")
        if key == "patch_id":
            if ds.dtype.kind != "S" and h5py.check_string_dtype(ds.dtype) is None:
                raise ValueError("String patch_id required")
            if ds.dtype.kind == "S" and not 1 <= ds.dtype.itemsize <= 4096:
                raise ValueError("Bounded patch_id storage width required")
        elif not (ds.dtype.kind in "iu" and ds.dtype.itemsize <= 8
                  or ds.dtype.kind == "f" and ds.dtype.itemsize in (4, 8)):
            raise ValueError("Unsupported coordinate dtype")
    for key, expected in (("committed_rows", n), ("n_patches", n), ("feat_dim", d)):
        if key in handle.attrs:
            value = handle.attrs[key]
            if np.ndim(value) != 0 or isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value != expected:
                raise ValueError("Uncommitted or inconsistent shape metadata")
    if any(key in handle.attrs for key in ("generation", "checkpoint_generation")) and "committed_rows" not in handle.attrs:
        raise ValueError("Generation missing committed_rows")
    return n, d


def _estimate(handle: h5py.File, n: int, d: int, include_features: bool) -> int:
    keys = [key for key in ("coords", "x", "y", "patch_id") if key in handle]
    if include_features:
        keys.append("features")
    storage = sum(math.prod(handle[key].chunks) * handle[key].dtype.itemsize for key in keys if handle[key].chunks)
    width = handle["patch_id"].dtype.itemsize if "patch_id" in handle else 0
    size = BASE_RESERVE + 3 * storage + n * (2048 + 2 * width + (16 * d if include_features else 0))
    if size > INT64_MAX:
        raise OverflowError("HDF5 byte count overflow")
    return size


def _open(path: str | Path) -> h5py.File:
    handle = h5py.File(validated_path(path), "r", rdcc_nbytes=65536, rdcc_nslots=17)
    try:
        if handle.mode != "r":
            raise ValueError("Source has an active writable handle")
        config = handle.id.get_mdc_config()
        config.set_initial_size = True
        config.initial_size = config.max_size = 2 * 1024**2
        config.min_size = 1024**2
        config.incr_mode = config.flash_incr_mode = config.decr_mode = 0
        handle.id.set_mdc_config(config)
        return handle
    except BaseException:
        handle.close()
        raise


def estimate_chunk_bytes(path: str | Path, start: int, stop: int, include_features: bool = True) -> int:
    """No payload read; includes native/Python conversion overlap and decode chunks."""
    start, stop = integer(start, "start"), integer(stop, "stop")
    if type(include_features) is not bool:
        raise TypeError("include_features must be bool")
    with _open(path) as handle:
        n, d = _validate(handle, "features")
        if not start <= stop <= n:
            raise IndexError("Invalid HDF5 row range")
        return _estimate(handle, stop - start, d, include_features)


def read_chunk(path: str | Path, start: int, stop: int, *, include_features: bool = True,
               budget_bytes: int = DEFAULT_BUDGET, live_bytes: int = 0) -> dict[str, Any]:
    """Reference adapter preserving P12 exact coordinates; no zero-fill or ID truncation."""
    from src.kernel.streaming import _read_strict_coords
    start, stop = integer(start, "start"), integer(stop, "stop")
    budget_bytes, live_bytes = integer(budget_bytes, "budget_bytes", minimum=1), integer(live_bytes, "live_bytes")
    if type(include_features) is not bool:
        raise TypeError("include_features must be bool")
    if live_bytes > budget_bytes or budget_bytes - live_bytes < BASE_RESERVE:
        raise TaskTooLarge("HDF5 metadata reserve exceeds hard budget")
    with _open(path) as handle:
        n, d = _validate(handle, "features")
        if not start <= stop <= n:
            raise IndexError("Invalid HDF5 row range")
        if _estimate(handle, stop - start, d, include_features) > budget_bytes - live_bytes:
            raise TaskTooLarge("Aligned chunk exceeds hard budget; split row range")
        result: dict[str, Any] = {}
        if include_features:
            result["features"] = handle["features"][start:stop].astype(np.float32)
        x, y, coords = _read_strict_coords(handle, start, stop)
        if "patch_id" in handle:
            ds = handle["patch_id"]
            # S101 is an overflow sentinel, never a returned truncated identifier.
            # Fixed destination bounds Python output even for HDF5 VL strings.
            raw = ds.astype("S101")[start:stop] if ds.dtype.kind == "O" else ds[start:stop]
            ids = [bytes(value).decode("utf-8", errors="strict") for value in raw]
        else:
            ids = [f"{Path(path).stem}_{i:06d}" for i in range(start, stop)]
        for value in ids:
            if not value or len(value.encode("utf-8")) > 100 or "\0" in value:
                raise ValueError("patch_id must contain 1..100 UTF-8 bytes without NUL")
        # Uniqueness across chunks is the upstream source validator's disk-index contract.
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate patch_id in row range")
        result.update(x=x, y=y, coords=coords, patch_id=ids, start=start, stop=stop)
        return result


def probe_shape(path: str | Path) -> tuple[int, int]:
    """Strict metadata-only shape probe with the same source contract as reads."""
    with _open(path) as handle:
        return _validate(handle, "features")
