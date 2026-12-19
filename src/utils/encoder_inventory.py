# MỚI (P10): encoder inventory + real-model probe utilities.
"""Inventory, checkpoint fingerprinting and probe utilities for image encoders.

Why this module exists
----------------------
P10 requires the encoder profile to be *measured*, never *assumed*: the feature
dimension D comes from a live probe of the loaded model (not from the H5 file
name, not from conventions like "1536"), preprocessing is introspected from the
transform object actually returned by the loader (never assumed equal to CLAM's
eval transform), and the checkpoint is fingerprinted with SHA-256.

Nothing here changes the production encode path -- these are *measurement*
tools feeding FEATURE_PROFILE.json and the gating tests.

Functions
---------
checkpoint_sha256(path)          -- streaming SHA-256 of a checkpoint file
describe_preprocess(preprocess)  -- DIAGNOSTIC description of a transform (never hash it)
canonical_preprocess_identity(p) -- the ONLY preprocess identity to hash/compare (P16)
probe_encoder(encoder, images)   -- run one real batch, sanity-check the output
pixel_digest(image)              -- exact byte digest of decoded pixels
compare_pixel_routes(...)        -- legacy-JPEG vs raw-region pixel comparison
"""

from __future__ import annotations

import hashlib
import inspect
import re
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .feature_checkpoint import fingerprint, preprocess_identity

# --------------------------------------------------------------------------- checkpoint identity


def checkpoint_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Stream the SHA-256 of a checkpoint file (handles multi-GB files)."""
    file_path = Path(path).expanduser()
    real = Path(file_path.resolve())  # resolve HF-cache symlinks to the blob
    digest = hashlib.sha256()
    with real.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_info(path: str | Path, chunk_size: int = 1 << 20) -> dict[str, Any]:
    """SHA-256 + size + resolved path for a checkpoint file."""
    file_path = Path(path).expanduser()
    real = Path(file_path.resolve())
    if not real.exists():
        raise FileNotFoundError(f"checkpoint not found: {file_path}")
    return {
        "path": str(file_path),
        "resolved_path": str(real),
        "bytes": int(real.stat().st_size),
        "sha256": checkpoint_sha256(real, chunk_size=chunk_size),
    }


# --------------------------------------------------------------------------- preprocess introspection


def describe_preprocess(preprocess: Any) -> dict[str, Any]:
    """Introspect a transform object into a recorded dict.

    Walks torchvision ``Compose`` (and single transforms) recording resize size,
    interpolation, antialias flag, ToTensor and Normalize mean/std. Unknown
    transforms are recorded by class name + repr -- the profile must state what
    ACTUALLY ran, not what we hope ran. Never assumes equivalence between a
    hand-rolled transform (e.g. CLAM's get_eval_transforms) and the preprocess
    returned by the checkpoint loader.

    SỬA (P10-I2): DIAGNOSTIC ONLY -- never hash this dict as an identity. Two
    different opaque callables can describe identically, so a hash of it could
    certify the wrong preprocessing; use :func:`canonical_preprocess_identity`.
    The repr is recorded without process memory addresses so the description
    itself is reproducible across processes.
    """
    steps: list[dict[str, Any]] = []
    for step in _flatten_steps(preprocess):
        steps.append(_describe_step(step))
    return {
        "class": type(preprocess).__name__,
        "n_steps": len(steps),
        "steps": steps,
        "repr": _stable_repr(preprocess),
    }


_ADDRESS = re.compile(r" at 0x[0-9A-Fa-f]+")


def _stable_repr(value: Any) -> str:
    """MỚI (P10-I2): repr without ``at 0x...`` process addresses."""
    return _ADDRESS.sub("", repr(value))


def canonical_preprocess_identity(preprocess: Any) -> dict[str, Any]:
    """MỚI (P10-I2): canonical preprocess identity shared with the P16 checkpoint.

    ``sha256`` is ``fingerprint(preprocess_identity(preprocess))`` -- the value
    FEATURE_PROFILE records as ``preprocess_sha256``. ``certified`` is False when
    any step is unresolved; such a transform gets a fresh random component per
    call (fail-closed: it can never match a profile or another run).
    """
    identity = preprocess_identity(preprocess)
    return {"sha256": fingerprint(identity), "certified": not _has_unresolved(identity)}


def _has_unresolved(identity: Any) -> bool:
    if isinstance(identity, dict):
        return "unresolved_preprocess" in identity or any(_has_unresolved(v) for v in identity.values())
    if isinstance(identity, (list, tuple)):
        return any(_has_unresolved(v) for v in identity)
    return False


def _flatten_steps(preprocess: Any) -> list[Any]:
    steps = getattr(preprocess, "transforms", None)
    if isinstance(steps, (list, tuple)):
        return list(steps)
    if preprocess is None:
        return []
    return [preprocess]


def _describe_step(step: Any) -> dict[str, Any]:
    info: dict[str, Any] = {"name": type(step).__name__}
    size = getattr(step, "size", None)
    if size is not None:
        info["size"] = list(size) if isinstance(size, (list, tuple)) else size
    interpolation = getattr(step, "interpolation", None)
    if interpolation is not None:
        info["interpolation"] = str(interpolation)
    antialias = getattr(step, "antialias", None)
    if antialias is not None:
        info["antialias"] = bool(antialias)
    mean = getattr(step, "mean", None)
    if mean is not None:
        info["mean"] = [float(v) for v in mean]
    std = getattr(step, "std", None)
    if std is not None:
        info["std"] = [float(v) for v in std]
    if isinstance(size, int):
        info["size"] = size
    # MỚI (P10-I2/I12): name plain functions deterministically and let wrapper
    # transforms (e.g. vlm.ClipProcessorImageTransform) expose their settings.
    target = step.func if isinstance(step, partial) else step
    if inspect.isfunction(target):
        info["qualname"] = f"{target.__module__}.{target.__qualname__}"
    config = getattr(step, "preprocess_config", None)
    if callable(config):
        info["config"] = config()
    return info


# --------------------------------------------------------------------------- golden probe


@dataclass
class ProbeResult:
    """Outcome of running one real batch through an encoder."""

    n_rows: int
    dim: int
    dtype: str
    digest: str  # sha256 over the float32 rows, C-order -- golden reference
    row_norms: list[float]
    finite: bool
    zero_rows: int
    distinct_rows: int
    mean_abs: float
    warnings: list[str] = field(default_factory=list)
    declared_dim: int | None = None  # MỚI (P10-I12): encoder.embedding_dim, for comparison only

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "dim": self.dim,
            "dtype": self.dtype,
            "digest": self.digest,
            "row_norms": self.row_norms,
            "finite": self.finite,
            "zero_rows": self.zero_rows,
            "distinct_rows": self.distinct_rows,
            "mean_abs": self.mean_abs,
            "warnings": self.warnings,
            "declared_dim": self.declared_dim,
        }


def feature_digest(rows: np.ndarray) -> str:
    """SHA-256 over the C-order float32 bytes of the feature matrix."""
    rows = np.ascontiguousarray(rows, dtype=np.float32)
    return hashlib.sha256(rows.tobytes(order="C")).hexdigest()


def validate_feature_rows(rows: np.ndarray) -> list[str]:
    """Hidden-failure checks for encoder outputs (P10 item 6).

    Returns a list of human-readable problems; empty means healthy. These are
    *diagnostics*: zero/collapsed rows get flagged, not silently deleted or
    re-normalized.
    """
    problems: list[str] = []
    if rows.ndim != 2:
        return [f"expected a 2-D feature matrix, got shape {rows.shape}"]
    if len(rows) == 0:
        return ["0 rows produced"]
    if not np.isfinite(rows).all():
        problems.append("non-finite values present (NaN/Inf)")
    norms = np.linalg.norm(rows, axis=1)
    if int((norms == 0).sum()):
        problems.append(f"{int((norms == 0).sum())} zero-norm row(s)")
    unique = np.unique(rows, axis=0)
    if len(unique) < len(rows):
        problems.append(f"collapsed features: {len(rows) - len(unique)} duplicate row(s)")
    if float(np.abs(rows).max(initial=0.0)) == 0.0:
        problems.append("all features are exactly zero")
    return problems


def probe_encoder(encoder: Any, image_tensors: Any, batch_size: int = 8) -> ProbeResult:
    """Run a golden batch through ``encoder.encode_image_batch`` and digest it.

    ``image_tensors`` is an iterable of preprocessed (C,H,W) tensors (or a single
    stacked tensor). The probe asserts eval-mode, finiteness, non-collapse and
    records the exact float32 digest as the golden reference.
    """
    import torch

    if isinstance(image_tensors, torch.Tensor):
        stacked = image_tensors
    else:
        stacked = torch.stack(list(image_tensors))
    if stacked.ndim != 4:
        raise ValueError(f"expected a stacked (N, C, H, W) tensor, got {tuple(stacked.shape)}")

    model = getattr(encoder, "model", None)
    warnings: list[str] = []
    if model is not None and getattr(model, "training", False):
        raise ValueError("encoder model is in TRAINING mode -- dropout/batchnorm would make features nondeterministic")

    outs: list[np.ndarray] = []
    for start in range(0, len(stacked), max(1, batch_size)):
        outs.append(encoder.encode_image_batch(stacked[start : start + batch_size]))
    rows = np.concatenate(outs, axis=0) if outs else np.zeros((0, 0), dtype=np.float32)

    problems = validate_feature_rows(rows)
    if problems:
        raise ValueError(f"probe rejected encoder output: {problems}")

    # MỚI (P10-I12): D is what the model outputs; a declared attribute (or a
    # loader default) that disagrees is reported, never copied into a profile.
    declared = getattr(encoder, "embedding_dim", None)
    declared = int(declared) if isinstance(declared, (int, np.integer)) and not isinstance(declared, bool) else None
    if declared is not None and declared != int(rows.shape[1]):
        warnings.append(
            f"declared embedding_dim={declared} differs from measured output dim={int(rows.shape[1])}; "
            "record the measured D"
        )

    norms = np.linalg.norm(rows, axis=1)
    return ProbeResult(
        n_rows=int(rows.shape[0]),
        dim=int(rows.shape[1]),
        dtype=str(rows.dtype),
        digest=feature_digest(rows),
        row_norms=[float(v) for v in norms],
        finite=bool(np.isfinite(rows).all()),
        zero_rows=int((norms == 0).sum()),
        distinct_rows=int(len(np.unique(rows, axis=0))),
        mean_abs=float(np.abs(rows).mean()),
        warnings=warnings,
        declared_dim=declared,
    )


# --------------------------------------------------------------------------- pixel-route comparison


def pixel_digest(image: Any) -> str:
    """Exact digest of decoded pixels (mode, size, raw bytes) of a PIL image."""
    arr = np.asarray(image)
    header = f"{getattr(image, 'mode', '?')}|{getattr(image, 'size', '?')}|{arr.dtype}|{arr.shape}".encode()
    digest = hashlib.sha256(header)
    digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()


def compare_pixel_routes(
    legacy_images: Sequence[Any],
    raw_images: Sequence[Any],
) -> dict[str, Any]:
    """Compare the legacy JPEG-decoded route against the raw-region route.

    The two routes are different INPUT POLICIES: JPEG decode bakes in lossy
    compression. This comparison *measures* the divergence (exact-equality rate
    and mean absolute pixel difference) so a route switch is a deliberate,
    recorded decision -- never claimed byte-identical.
    """
    if len(legacy_images) != len(raw_images):
        raise ValueError("route comparison requires the same number of images on both sides")
    n = len(legacy_images)
    exact = 0
    maes: list[float] = []
    per_index: list[dict[str, Any]] = []
    for i, (a, b) in enumerate(zip(legacy_images, raw_images)):
        da, db = pixel_digest(a), pixel_digest(b)
        arr_a = np.asarray(a).astype(np.float32)
        arr_b = np.asarray(b).astype(np.float32)
        same = da == db
        exact += int(same)
        mae = float(np.abs(arr_a - arr_b).mean()) if arr_a.shape == arr_b.shape else float("nan")
        maes.append(mae)
        per_index.append({"index": i, "exact": same, "mae": mae, "digest_a": da, "digest_b": db})
    return {
        "n": n,
        "exact_matches": exact,
        "exact_fraction": (exact / n) if n else 0.0,
        "mae_mean": float(np.nanmean(maes)) if n else float("nan"),
        "mae_max": float(np.nanmax(maes)) if n else float("nan"),
        "byte_identical_claim_allowed": bool(n > 0 and exact == n),
        "per_index": per_index,
    }
