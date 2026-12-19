"""# MỚI (P22): fail-closed profile and ordered row gates, without feature repair.

Equal dimensions, L2 normalization, or a shared backend do not establish the
image/text space. This gate requires trusted provenance; it cannot create it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
import zipfile

from .h5_chunk_adapter import probe_shape, read_chunk
from .vlm import EncoderMismatchError, parse_encoder_id


def scalar_text(value: Any) -> str:
    """Decode scalar text exactly, rejecting arrays, coercion and invalid UTF-8."""
    if isinstance(value, (bytes, np.bytes_)):
        value = bytes(value).decode("utf-8", errors="strict")
    if not isinstance(value, str) or not value or "\0" in value or len(value.encode("utf-8")) > 4096:
        raise ValueError("INVALID_TEXT_SCALAR")
    return value


def _sha(value: str) -> bool:
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class FeatureProfile:
    """Measured image representation; text profiles declare the paired image policy."""
    backend: str
    space: str
    dim: int
    checkpoint_sha256: str
    preprocess_sha256: str
    normalization: str
    dtype_policy: str
    fusion_sha256: str = "none"

    def validate(self) -> None:
        """Unknown never matches unknown, including checkpoint and fusion profiles."""
        if self.backend not in {"conch", "plip", "biomedclip", "resnet", "uni", "uni2", "fusion"}:
            raise EncoderMismatchError("UNKNOWN_BACKEND")
        if self.space not in {"contrastive", "mil", "generic", "fused"}:
            raise EncoderMismatchError("UNKNOWN_EMBEDDING_SPACE")
        if type(self.dim) is not int or self.dim <= 0:
            raise EncoderMismatchError("INVALID_FEATURE_DIMENSION")
        if not _sha(self.checkpoint_sha256) or not _sha(self.preprocess_sha256):
            raise EncoderMismatchError("VERIFIED_CHECKPOINT_PREPROCESS_REQUIRED")
        if self.normalization not in {"none", "l2"} or self.dtype_policy not in {"fp32", "fp16_cuda"}:
            raise EncoderMismatchError("UNKNOWN_NUMERICAL_POLICY")
        if self.fusion_sha256 != "none" and not _sha(self.fusion_sha256):
            raise EncoderMismatchError("UNKNOWN_FUSION_PROFILE")
        if (self.space == "fused" or self.backend == "fusion") and self.fusion_sha256 == "none":
            raise EncoderMismatchError("FUSION_PROFILE_REQUIRED")


def read_profile(path: str | Path) -> FeatureProfile:
    """Read measured dimension and scalar attrs; missing provenance fails closed."""
    _, dim = probe_shape(path)
    with h5py.File(path, "r") as h:
        if h["features"].dtype != np.dtype("float32"):
            raise EncoderMismatchError("FEATURE_DTYPE_MUST_BE_FLOAT32")
        info = parse_encoder_id(scalar_text(h.attrs.get("encoder")))
        space = scalar_text(h.attrs.get("encoder_space", info["space"]))
        if info["space"] is not None and space != info["space"]:
            raise EncoderMismatchError("CONFLICTING_EMBEDDING_SPACE")
        preprocess = h.attrs.get("preprocess_sha256")
        if "preprocess_profile_sha256" in h.attrs:
            version = h.attrs.get("preprocess_profile_version")
            if isinstance(version, (bool, np.bool_)) or not isinstance(version, (int, np.integer)) or version != 1:
                raise EncoderMismatchError("PREPROCESS_PROFILE_VERSION")
            preprocess = h.attrs["preprocess_profile_sha256"]
        profile = FeatureProfile(
            backend=str(info["backend"]), space=space, dim=dim,
            checkpoint_sha256=scalar_text(h.attrs.get("checkpoint_sha256")),
            preprocess_sha256=scalar_text(preprocess),
            normalization=scalar_text(h.attrs.get("normalization")),
            dtype_policy=scalar_text(h.attrs.get("dtype_policy")),
            fusion_sha256=scalar_text(h.attrs.get("fusion_sha256", "none")))
    profile.validate()
    return profile


def require_compatible(actual: FeatureProfile, expected: FeatureProfile, *,
                       purpose: Literal["knn", "text"] = "knn") -> None:
    """Verify before bank use/text dot; there is deliberately no mismatch override."""
    actual.validate()
    expected.validate()
    if purpose not in {"knn", "text"}:
        raise ValueError("UNKNOWN_COMPATIBILITY_PURPOSE")
    if purpose == "text" and (actual.space != "contrastive" or expected.space != "contrastive"
                              or actual.normalization != "l2" or actual.fusion_sha256 != "none"):
        raise EncoderMismatchError("TEXT_REQUIRES_PAIRED_CONTRASTIVE_SPACE")
    if actual != expected:
        differing = [key for key in actual.__dataclass_fields__ if getattr(actual, key) != getattr(expected, key)]
        raise EncoderMismatchError("PROFILE_MISMATCH:" + ",".join(differing))


def require_row_mapping(primary: str | Path, contrastive: str | Path, *, chunk_rows: int = 1024) -> None:
    """Verify same ordered coordinates/IDs across separate feature spaces.

    Dimension/features may differ. Stored row digests include features/generation
    and therefore must NOT be compared between MIL/fusion and contrastive H5.
    Missing legacy patch IDs use only the documented stem+row fallback.
    """
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError("INVALID_CHUNK_ROWS")
    chunk_rows = min(chunk_rows, 65536)
    n, _ = probe_shape(primary)
    m, _ = probe_shape(contrastive)
    if n != m:
        raise ValueError("ROW_COUNT_MISMATCH")
    with h5py.File(primary, "r") as left, h5py.File(contrastive, "r") as right:
        for key in ("slide_id", "patient_id", "coordinate_space"):
            a = left.attrs.get(key, Path(primary).stem if key == "slide_id" else None)
            b = right.attrs.get(key, Path(contrastive).stem if key == "slide_id" else None)
            if (a is None) != (b is None) or (a is not None and scalar_text(a) != scalar_text(b)):
                raise ValueError("ROW_IDENTITY_MISMATCH:" + key)
        for key in ("page", "level", "patch_size", "patch_level", "patch_size_units"):
            a, b = left.attrs.get(key), right.attrs.get(key)
            if (a is None) != (b is None) or (a is not None and (np.ndim(a) or np.ndim(b) or a != b)):
                raise ValueError("ROW_GEOMETRY_MISMATCH:" + key)
        for key in ("row_page", "row_level", "row_size"):
            if (key in left) != (key in right):
                raise ValueError("ROW_GEOMETRY_MISMATCH:" + key)
            if key not in left:
                continue
            expected_shape = (n, 2) if key == "row_size" else (n,)
            for handle in (left, right):
                ds = handle[key]
                if not isinstance(handle.get(key, getlink=True), h5py.HardLink) or ds.is_virtual or ds.external:
                    raise ValueError("ROW_GEOMETRY_LINK")
                if ds.shape != expected_shape or ds.dtype != np.dtype("int64"):
                    raise ValueError("ROW_GEOMETRY_SHAPE_OR_DTYPE")
                if ds.chunks and np.prod(ds.chunks) * ds.dtype.itemsize > 8*1024**2:
                    raise ValueError("ROW_GEOMETRY_DECODE_BUDGET")
            for start in range(0, n, chunk_rows):
                stop = min(start + chunk_rows, n)
                if not np.array_equal(left[key][start:stop], right[key][start:stop]):
                    raise ValueError("ROW_GEOMETRY_MISMATCH:" + key)
    for start in range(0, n, chunk_rows):
        stop = min(start + chunk_rows, n)
        a = read_chunk(primary, start, stop, include_features=False)
        b = read_chunk(contrastive, start, stop, include_features=False)
        if not np.array_equal(a["coords"], b["coords"]) or a["patch_id"] != b["patch_id"]:
            raise ValueError("ORDERED_ROW_MAPPING_MISMATCH")


def require_spatial_float32(path: str | Path, *, chunk_rows: int = 1024) -> None:
    """Legacy NPZ x/y consumers cannot preserve all int64 coordinates; reject loss."""
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError("INVALID_CHUNK_ROWS")
    n, _ = probe_shape(path)
    for start in range(0, n, chunk_rows):
        coords = read_chunk(path, start, min(n, start + chunk_rows), include_features=False)["coords"]
        # Python integer comparison avoids overflowing an int64 cast at 2**63.
        if any(int(np.float32(value)) != int(value) for value in coords.flat):
            raise ValueError("SPATIAL_FLOAT32_COORDINATE_LOSS")


def require_score_mapping(feature_path: str | Path, score_path: str | Path, *,
                          max_npz_bytes: int = 64*1024**2, chunk_rows: int = 1024) -> None:
    """Reject missing/permuted/truncated scores before MIL, never repair/reorder.

    NPZ is not row-streamable: this bounded fixture/small-profile adapter rejects
    decompressed members over the explicit cap. Large score storage is P23 work.
    """
    if type(max_npz_bytes) is not int or max_npz_bytes < 1 or type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError("INVALID_SCORE_BUDGET")
    n, _ = probe_shape(feature_path)
    with zipfile.ZipFile(score_path, "r") as archive:
        members = archive.infolist()
        if len(members) > 64 or sum(m.file_size for m in members) > max_npz_bytes:
            raise ValueError("SCORE_NPZ_DECODE_BUDGET")
    with np.load(score_path, allow_pickle=False) as data:
        if not {"patch_id", "x", "y", "anomaly_score"}.issubset(data.files):
            raise ValueError("SCORE_MAPPING_REQUIRED")
        ids, x, y, scores = (data[key] for key in ("patch_id", "x", "y", "anomaly_score"))
        if any(arr.shape != (n,) for arr in (ids, x, y, scores)):
            raise ValueError("SCORE_ROW_COUNT_MISMATCH")
        if ids.dtype.kind not in "SU" or not np.isfinite(scores).all():
            raise ValueError("INVALID_SCORE_ROWS")
        from src.kernel.streaming import exact_coordinates
        for start in range(0, n, chunk_rows):
            stop = min(n, start + chunk_rows)
            chunk = read_chunk(feature_path, start, stop, include_features=False)
            score_ids = [scalar_text(value) for value in ids[start:stop]]
            coords = exact_coordinates(np.column_stack((x[start:stop], y[start:stop])))
            if score_ids != chunk["patch_id"] or not np.array_equal(coords, chunk["coords"]):
                raise ValueError("SCORE_ORDERED_ROW_MAPPING_MISMATCH")
