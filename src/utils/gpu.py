"""Shared GPU helpers for the pipeline (RTX 4060 Laptop 8 GB oriented).

One place for device policy so 04/06/07/07c behave identically:
* pick CUDA when available, explain the fallback,
* turn on the inference-safe throughput knobs (TF32, cudnn.benchmark),
* halve the batch and retry on CUDA OOM instead of crashing a long run,
* chunked GPU nearest-neighbour search that replaces a FAISS CPU scan.

Everything degrades to CPU/NumPy when torch is missing, so the pipeline still
runs on a machine without a GPU stack.
"""

from __future__ import annotations

import traceback
from typing import Any, Callable, Iterator

import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

from .logger import get_logger

LOGGER = get_logger("gpu")


def require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "torch is not installed. Install the CUDA build:\n"
            "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
        )


def resolve_device(prefer: str = "auto") -> "torch.device":
    """Return the compute device for ``prefer`` in {auto, cuda, mps, cpu}."""
    require_torch()
    if prefer == "cpu":
        return torch.device("cpu")

    cuda_available = torch.cuda.is_available()
    mps_available = (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    )

    if prefer == "cuda":
        if not cuda_available:
            raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
        LOGGER.info("Using CUDA device: %s (%.1f GB)", torch.cuda.get_device_name(0), total_vram_gb())
        return torch.device("cuda")

    if prefer == "mps":
        if not mps_available:
            raise RuntimeError("--device mps requested but MPS is not available")
        LOGGER.info("Using MPS device")
        return torch.device("mps")

    if cuda_available:
        LOGGER.info("Using CUDA device: %s (%.1f GB)", torch.cuda.get_device_name(0), total_vram_gb())
        return torch.device("cuda")
    if mps_available:
        LOGGER.info("CUDA not available; using MPS device")
        return torch.device("mps")
    LOGGER.warning("CUDA not available; falling back to CPU (expect ~10-20x slower inference)")
    return torch.device("cpu")


def total_vram_gb() -> float:
    if not (TORCH_AVAILABLE and torch.cuda.is_available()):
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1024**3


def tune_backend() -> None:
    """Inference-safe throughput switches for Ada/Ampere GPUs."""
    if not (TORCH_AVAILABLE and torch.cuda.is_available()):
        return
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def empty_cache() -> None:
    if not TORCH_AVAILABLE:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def peak_vram_gb() -> float:
    if not (TORCH_AVAILABLE and torch.cuda.is_available()):
        return 0.0
    return torch.cuda.max_memory_allocated() / 1024**3


def run_with_oom_backoff(
    function: Callable[[int], Any],
    batch_size: int,
    min_batch_size: int = 1,
    label: str = "batch",
    *, on_retry: Callable[[int, int], None] | None = None,
) -> Any:
    """Call ``function(batch_size)``, halving the batch each time the device runs out of memory.

    A 20-minute feature-extraction run should not die because one slide has
    unusually large patches; it should just slow down.
    """
    require_torch()
    current = max(min_batch_size, int(batch_size))
    while True:
        try:
            return function(current)
        except RuntimeError as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                raise
            if current <= min_batch_size:
                raise
            # SỬA (P16): failed frames can retain loader/tensors through traceback.
            # Release them before cache reclamation and before entering the retry.
            traceback.clear_frames(exc.__traceback__)
        empty_cache()
        reduced = max(min_batch_size, current // 2)
        if on_retry is not None:
            on_retry(current, reduced)
        current = reduced
        LOGGER.warning("Device OOM; retrying with %s=%d", label, current)


def normalize_l2(features: np.ndarray) -> np.ndarray:
    """L2-normalize a feature matrix (NumPy, used by every script)."""
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return features / norms


def normalize_l2_gpu(features: np.ndarray, device: "torch.device | None" = None, chunk_size: int = 65536) -> np.ndarray:
    """L2-normalize on the GPU in chunks; falls back to NumPy without torch."""
    if not TORCH_AVAILABLE:
        return normalize_l2(features)
    device = device or resolve_device("auto")
    if device.type == "cpu":
        return normalize_l2(features)

    output = np.empty_like(features, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(features), chunk_size):
            block = torch.from_numpy(np.ascontiguousarray(features[start : start + chunk_size])).to(device)
            block = block / block.norm(dim=1, keepdim=True).clamp_min(1e-12)
            output[start : start + chunk_size] = block.cpu().numpy()
    empty_cache()
    return output


def topk_similarity_gpu(
    queries: np.ndarray,
    bank: np.ndarray,
    topk: int = 1,
    device: "torch.device | None" = None,
    query_chunk: int = 4096,
    bank_chunk: int = 262144,
    bank_exclude_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Cosine top-k similarity of every query against the bank, computed on the GPU.

    Both matrices are assumed L2-normalized, so a matmul *is* the cosine
    similarity. Chunked over queries and over the bank so a 100k x 1536 bank
    (~600 MB fp32) never has to fit in VRAM in one piece.

    ``bank_exclude_mask`` is a boolean array over bank rows: masked rows are
    forced to -inf similarity. This is how leave-one-slide-out scoring is done
    without materialising a filtered copy of the bank for every slide.

    Returns an array of shape ``(len(queries), topk)`` sorted descending.
    """
    if queries.ndim != 2 or bank.ndim != 2:
        raise ValueError(f"Expected 2D matrices, got {queries.shape} and {bank.shape}")
    if queries.shape[1] != bank.shape[1]:
        raise ValueError(f"Dimension mismatch: queries {queries.shape[1]} vs bank {bank.shape[1]}")
    if len(bank) == 0:
        raise ValueError("Normal bank is empty")

    if bank_exclude_mask is not None:
        bank_exclude_mask = np.asarray(bank_exclude_mask, dtype=bool)
        if bank_exclude_mask.shape != (len(bank),):
            raise ValueError(f"bank_exclude_mask must have shape ({len(bank)},), got {bank_exclude_mask.shape}")
        usable = int((~bank_exclude_mask).sum())
        if usable == 0:
            raise ValueError(
                "Every bank vector was excluded. With leave-one-slide-out scoring this means the "
                "cohort has only one slide -- add more slides or disable --leave-one-slide-out."
            )
    else:
        usable = len(bank)

    topk = max(1, min(int(topk), usable))
    if not TORCH_AVAILABLE:
        return _topk_similarity_numpy(queries, bank, topk, query_chunk, bank_exclude_mask)

    device = device or resolve_device("auto")
    if device.type == "cpu":
        return _topk_similarity_numpy(queries, bank, topk, query_chunk, bank_exclude_mask)

    scores = np.empty((len(queries), topk), dtype=np.float32)
    use_half = device.type == "cuda"
    neg_inf = -65504.0 if use_half else float("-inf")  # -inf overflows fp16
    with torch.inference_mode():
        for q_start in range(0, len(queries), query_chunk):
            q_block = torch.from_numpy(np.ascontiguousarray(queries[q_start : q_start + query_chunk])).to(device)
            if use_half:
                q_block = q_block.half()
            best: "torch.Tensor | None" = None
            for b_start in range(0, len(bank), bank_chunk):
                b_slice = slice(b_start, b_start + bank_chunk)
                b_block = torch.from_numpy(np.ascontiguousarray(bank[b_slice])).to(device)
                if use_half:
                    b_block = b_block.half()
                sims = q_block @ b_block.T
                if bank_exclude_mask is not None:
                    mask = torch.from_numpy(np.ascontiguousarray(bank_exclude_mask[b_slice])).to(device)
                    sims = sims.masked_fill(mask.unsqueeze(0), neg_inf)
                    del mask
                part = sims.topk(min(topk, sims.shape[1]), dim=1).values
                best = part if best is None else torch.cat([best, part], dim=1).topk(topk, dim=1).values
                del b_block, sims
            scores[q_start : q_start + query_chunk] = best.float().cpu().numpy()  # type: ignore[union-attr]
            del q_block, best
    empty_cache()
    return scores


def _topk_similarity_numpy(
    queries: np.ndarray,
    bank: np.ndarray,
    topk: int,
    chunk: int,
    bank_exclude_mask: np.ndarray | None = None,
) -> np.ndarray:
    scores = np.empty((len(queries), topk), dtype=np.float32)
    for start in range(0, len(queries), chunk):
        sims = queries[start : start + chunk] @ bank.T
        if bank_exclude_mask is not None:
            sims = np.where(bank_exclude_mask[None, :], -np.inf, sims)
        part = np.partition(sims, -topk, axis=1)[:, -topk:]
        scores[start : start + chunk] = -np.sort(-part, axis=1)
    return scores


def iter_batches(items: list[Any], batch_size: int) -> Iterator[list[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]
