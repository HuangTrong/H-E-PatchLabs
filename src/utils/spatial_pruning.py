"""MỚI (P20): bounded, row-ordered pruning with the stage03 mask predicate.

Only zero-tissue blocks are excluded. Ratios and threshold decisions remain
in stage03. Native capability approval is explicit and binary-specific.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.config import load_config
from src.utils.cpp_backend import BackendRouter, BackendUnavailable, Capability, NativeFileLoader, NativeExecutionError

MAX_PAGE_CELLS = 65536
MAX_SAT_BYTES = 64 * 1024**2


def backend_from_config(path: str | Path | None) -> BackendRouter:
    """Load an explicit reviewed capability; missing config keeps the gate closed."""
    if path is None:
        return BackendRouter()
    entry = load_config(path)['spatial_pruning']['native']
    digest, evidence = entry['sha256'], entry['evidence']
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('spatial native sha256 must be 64 lowercase hexadecimal characters')
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError('spatial native evidence is required')
    return BackendRouter(loader=NativeFileLoader(entry['lib_dir']), capabilities={
        'spatial_index': Capability(frozenset({'GridCandidates'}), digest, evidence)})


def iter_python_candidates(rows: Sequence[int], cols: Sequence[int], size: int,
                           predicate: Callable[[int, int, int, int], bool],
                           leaf_cells: int = 16, band_rows: int = 64) -> Iterator[tuple[int, int]]:
    """Yield exactly the old band-quadtree set in y/x order, with no set/sort.

    Revisit the root-to-leaf paths for each row. A node's original two-dimensional
    cell count determines the leaf decision, preserving old candidate membership.
    """
    if leaf_cells < 1 or band_rows < 1 or size < 1:
        raise ValueError('size, leaf_cells and band_rows must be positive')
    for ri, y in enumerate(rows):
        r0 = (ri // band_rows) * band_rows
        stack = [(r0, min(len(rows), r0 + band_rows), 0, len(cols))]
        while stack:
            r0, r1, c0, c1 = stack.pop()
            if c0 == c1 or not predicate(cols[c0], rows[r0], cols[c1-1]+size, rows[r1-1]+size):
                continue
            if (r1-r0)*(c1-c0) <= leaf_cells:
                for ci in range(c0, c1):
                    yield cols[ci], y
                continue
            if r1-r0 > 1:
                rm = r0 + (r1-r0)//2
                r0, r1 = (r0, rm) if ri < rm else (rm, r1)
            if c1-c0 > 1:
                cm = c0 + (c1-c0)//2
                stack.append((r0, r1, cm, c1))
                stack.append((r0, r1, c0, cm))
            else:
                stack.append((r0, r1, c0, c1))


def iter_grid_candidates(rows: Sequence[int], cols: Sequence[int], size: int,
                         predicate: Callable[[int, int, int, int], bool], *,
                         integral: np.ndarray | None = None,
                         downsample: tuple[float, float] = (1., 1.),
                         leaf_cells: int = 16, band_rows: int = 64,
                         page_cells: int = 4096, engine: str = 'auto',
                         backend: BackendRouter | None = None,
                         report: dict[str, Any] | None = None) -> Iterator[tuple[int, int]]:
    """Dispatch before traversal; native failures propagate without replay.

    The native SAT is a private bounded snapshot; output pages own their memory.
    Python handles legacy masks without allocating a full-resolution SAT.
    """
    if engine not in {'auto', 'python', 'cpp'}:
        raise ValueError('engine must be auto, python, or cpp')
    if not 1 <= page_cells <= MAX_PAGE_CELLS or min(size, leaf_cells, band_rows) < 1:
        raise ValueError('invalid spatial page/grid limits')
    info = report if report is not None else {}
    info.update(native_calls=0, native_pages=0, candidate_cells=0, page_high_water=0)
    router = backend if backend is not None else BackendRouter()
    native = None
    reason = None
    if engine != 'python':
        if integral is None:
            reason = 'legacy mask without thumbnail SAT'
        elif integral.nbytes > MAX_SAT_BYTES:
            reason = 'SAT exceeds native copy budget'
        elif any(not isinstance(axis, range) or axis.start != 0 or axis.step != size for axis in (rows, cols)):
            reason = 'native requires origin-zero regular grid ranges'
        elif any(not math.isfinite(d) or d <= 0 for d in downsample):
            raise ValueError('downsample must be positive and finite')
    if reason:
        info.update(backend='python-fallback' if engine == 'auto' else 'failed', reason=reason)
        if engine == 'cpp':
            raise BackendUnavailable(reason)
    else:
        native = router.resolve('spatial_index', 'GridCandidates', engine)
        info.update(router.report()['spatial_index'])
    if native is None:
        for cell in iter_python_candidates(rows, cols, size, predicate, leaf_cells, band_rows):
            info['candidate_cells'] += 1
            yield cell
        return
    try:
        info['native_calls'] += 1
        cursor = native(integral, len(rows), len(cols), size, *downsample, leaf_cells, band_rows)
        while True:
            info['native_calls'] += 1
            page = cursor.next_page(page_cells)
            info['native_pages'] += 1
            info['page_high_water'] = max(info['page_high_water'], len(page))
            if len(page) == 0:
                break
            # SỬA P20: C-level conversion only for this bounded page. At the
            # hard cap, <=65536 pairs exist; never materialize a band or slide.
            for x, y in page.tolist():
                info['candidate_cells'] += 1
                yield x, y
    except Exception as error:
        info.update(backend='failed', reason=f'native {type(error).__name__}; no replay')
        raise NativeExecutionError(f'spatial_index: native {type(error).__name__}; no fallback') from None
