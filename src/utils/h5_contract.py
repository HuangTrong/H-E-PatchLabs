"""# MỚI: Read-only, bounded HDF5 feature validation (contract version 1).

No feature normalization, repair, ID synthesis, or encoder inference occurs here.
An internally consistent digest is not evidence of the encoder or source image.
Callers own job/process admission; this synchronous API opens only one input.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Iterable, Iterator, Literal

import h5py
import numpy as np

from . import privacy, schema

BASE_KEYS = (schema.FEATURE_KEY, schema.COORDS_KEY, schema.X_KEY, schema.Y_KEY, schema.PATCH_ID_KEY)
ROW_KEYS = ("row_source", "row_page", "row_level", "row_size", "row_sha256")
IDENTITY_KEYS = ("encoder", "checkpoint_sha256", "preprocess_sha256", "normalization", "dtype_policy", "modality")
TEXT_KEYS = ("slide_id", "patient_id", "domain", *IDENTITY_KEYS, "generation", "source_fingerprint",
             "source_role", "coordinate_space", "geometry_policy", "ordered_rows_sha256")
INTEGER_KEYS = ("feat_dim", "n_patches", "h5_contract_version", "row_digest_version", "committed_rows", "page", "level", "patch_size")
# MỚI: default pseudonym salt is workspace-scoped (as SourceRegistry/GUI), never the caller's CWD.
_SALT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ValidationOptions:
    """Bound row buffers and decode chunks; the budget is not a total RSS limit.

    HDF5 native metadata and scalar variable-length attrs are a trusted-metadata
    boundary. Use a resource-limited job for untrusted files. Vlen *datasets*
    are rejected before reading because their row byte size is not bounded.
    """

    profile: Literal["legacy", "canonical"] = "legacy"
    chunk_rows: int = 1024
    buffer_bytes: int = 16 * 1024 * 1024
    max_issues: int = 32
    temp_dir: Path | None = None
    sqlite_max_bytes: int = 2 * 1024 * 1024 * 1024
    require_spatial: bool = False
    require_clinical: bool = False


@dataclass
class ValidationResult:
    """Bounded, pseudonymized diagnostics; PASS never claims end-to-end success."""

    artifact: str
    profile: str
    status: str = "INVALID"
    rows: int = 0
    dim: int = 0
    rows_checked: int = 0
    issues: list[dict[str, Any]] = field(default_factory=list)
    issue_count: int = 0
    errors: int = 0
    reviews: int = 0
    datasets: dict[str, Any] = field(default_factory=dict)
    attr_keys: list[str] = field(default_factory=list)
    identity: dict[str, str] | None = None
    ordered_rows_sha256: str | None = None
    alignment: str = "UNVERIFIED"
    max_read_rows: int = 0
    sqlite_peak_bytes: int = 0
    zero_rows: int = 0
    # MỚI (additive): "SCRATCH_IO" or "DECODE_BUDGET" when this run could not complete
    # the check (environment/admitted budget), not a data verdict. Status stays INVALID.
    unverifiable_reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.errors == 0

    @property
    def usable(self) -> bool:
        return self.ok and self.rows > 0 and self.reviews == 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize without raw paths, identifiers or HDF5 exception messages."""
        return {**asdict(self), "ok": self.ok, "usable": self.usable, "end_to_end_verified": False}


def row_digest(feature: np.ndarray, *, row: int, generation: str, source: str,
               page: int, level: int, x: int, y: int, size: tuple[int, int], patch_id: str) -> str:
    """Bind an ordered source tuple to exact float32 bytes, without transforming values.

    Version 1: compact UTF-8 JSON array followed by little-endian float32 C bytes.
    The prefix includes row index and generation, so a coherent permutation of
    stored row digests fails. A trusted external root is needed against rehashing.
    """
    header = ["h5-row-v1", int(row), generation, source, int(page), int(level),
              int(x), int(y), [int(size[0]), int(size[1])], patch_id]
    h = hashlib.sha256(json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    h.update(np.asarray(feature, dtype="<f4").tobytes(order="C"))
    return h.hexdigest()


def _hex64(value: str) -> bool:
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _text(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", errors="strict")
    if isinstance(value, str):
        return value
    raise ValueError("text scalar required")


def validate_h5(path: str | Path, *, options: ValidationOptions | None = None,
                expected_identity: dict[str, str] | None = None,
                expected_ordered_digest: str | None = None,
                expected_row_digests: Iterable[str] | None = None,
                expected_patient_id: str | None = None,
                salt: bytes | None = None) -> ValidationResult:
    """Validate all rows with bounded buffers and an external uniqueness index.

    Legacy fields may be absent; present malformed fields always fail. Canonical
    validation requires additive provenance. External expectations must come from
    a trusted extraction ledger, never inferred from a filename or dimension.
    SQLite disk exhaustion and HDF5 read errors fail closed with redacted errors;
    scratch/budget failures additionally set ``unverifiable_reason`` (still INVALID).
    """
    opt = options or ValidationOptions()
    if (opt.profile not in ("legacy", "canonical") or opt.chunk_rows < 1 or opt.buffer_bytes < 4096
            or opt.max_issues < 1 or opt.sqlite_max_bytes < 16384):
        raise ValueError("Invalid validation options")
    # SỬA: caller misuse raises before any I/O instead of being reported as an artifact failure.
    if expected_identity is not None and set(expected_identity) != set(IDENTITY_KEYS):
        raise ValueError("Expected identity must specify the full embedding space")
    file_path = Path(path)
    key = salt if salt is not None else privacy.get_salt(_SALT_ROOT)  # SỬA: not CWD-dependent
    result = ValidationResult(privacy.pseudonymize(str(file_path), salt=key, prefix="H5"), opt.profile)
    current: tuple[int, int] | None = None

    def issue(code: str, location: str, severity: str = "error", rows: tuple[int, int] | None = None) -> None:
        result.issue_count += 1
        result.errors += int(severity == "error")
        result.reviews += int(severity == "review")
        if len(result.issues) < opt.max_issues:
            result.issues.append({"code": code, "location": location, "severity": severity,
                                  "row_range": list(rows) if rows is not None else None})

    def label(name: str) -> str:
        return name if name in (*BASE_KEYS, *ROW_KEYS, *TEXT_KEYS, *INTEGER_KEYS) else privacy.pseudonymize(name, salt=key, prefix="KEY")

    try:
        with h5py.File(file_path, "r", rdcc_nbytes=0) as handle:
            datasets: dict[str, h5py.Dataset] = {}
            for index, name in enumerate(handle):
                if index >= 64:
                    issue("TOO_MANY_OBJECTS", "root")
                    break
                # Do not follow external/soft links, including unused additive keys.
                if not isinstance(handle.get(name, getlink=True), h5py.HardLink):
                    issue("NON_SELF_CONTAINED_LINK", label(name))
                    continue
                ds = handle[name]
                if not isinstance(ds, h5py.Dataset):
                    issue("UNSUPPORTED_GROUP", label(name))
                    continue
                if ds.is_virtual or ds.external:
                    issue("NON_SELF_CONTAINED_STORAGE", label(name))
                    continue
                if ds.dtype.hasobject or ds.dtype.fields or ds.dtype.kind not in "fiubS":
                    issue("UNBOUNDED_OR_UNSUPPORTED_DTYPE", label(name))
                    continue
                if ds.compression not in (None, "gzip", "lzf") or ds.scaleoffset is not None:
                    issue("UNSUPPORTED_OR_LOSSY_FILTER", label(name))
                # SỬA: only datasets decoded below need the decode-chunk guard; unread additive ones never decode.
                if name in (*BASE_KEYS, *ROW_KEYS) and ds.chunks and math.prod(ds.chunks) * ds.dtype.itemsize > opt.buffer_bytes // 2:
                    issue("DECODE_CHUNK_EXCEEDS_BUDGET", label(name))
                    result.unverifiable_reason = "DECODE_BUDGET"
                datasets[name] = ds
                result.datasets[label(name)] = {"shape": ds.shape, "dtype": str(ds.dtype), "chunks": ds.chunks,
                                                 "compression": ds.compression}
            attrs: dict[str, Any] = {}
            for index, name in enumerate(handle.attrs):
                if index >= 64:
                    issue("TOO_MANY_ATTRS", "attrs")
                    break
                result.attr_keys.append(label(name))
                if name not in (*TEXT_KEYS, *INTEGER_KEYS):
                    continue
                aid = handle.attrs.get_id(name)
                if aid.shape != () or aid.get_storage_size() > 4096:
                    issue("INVALID_ATTR_SHAPE_OR_SIZE", label(name))
                    continue
                value = handle.attrs[name]
                if name in TEXT_KEYS:
                    try:
                        value = _text(value)
                        if not value or len(value.encode("utf-8")) > 4096 or "\0" in value:
                            raise ValueError("invalid text")
                    except (ValueError, UnicodeError):
                        issue("INVALID_TEXT_ATTR", label(name))
                        continue
                elif isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                    issue("INVALID_INTEGER_ATTR", label(name))
                    continue
                attrs[name] = value

            feat = datasets.get(schema.FEATURE_KEY)
            if feat is None or feat.ndim != 2 or feat.shape[1] < 1:
                issue("FEATURE_SHAPE_OR_MISSING", "features")
                return result
            result.rows, result.dim = map(int, feat.shape)
            n, d = result.rows, result.dim
            if feat.dtype.kind != "f" or feat.dtype.itemsize != 4:
                issue("FEATURE_DTYPE", "features")
            shapes = {"coords": (n, 2), "x": (n,), "y": (n,), "patch_id": (n,), "row_source": (n,),
                      "row_page": (n,), "row_level": (n,), "row_size": (n, 2), "row_sha256": (n,)}
            for name, shape in shapes.items():
                if name not in datasets:
                    continue
                ds = datasets[name]
                if ds.shape != shape:
                    issue("ROW_SHAPE_MISMATCH", name)
                if name in ("coords", "row_page", "row_level", "row_size"):
                    valid = ds.dtype.kind == "i" and ds.dtype.itemsize == 8
                elif name in ("x", "y"):
                    valid = ds.dtype.kind == "f" and ds.dtype.itemsize == 4
                else:
                    valid = ds.dtype.kind == "S" and 1 <= ds.dtype.itemsize <= (100 if name == "patch_id" else 64)
                    if name == "row_sha256":
                        valid = ds.dtype == np.dtype("S64")
                    if name == "patch_id" and opt.profile == "canonical":
                        valid = ds.dtype == np.dtype("S100")
                if not valid:
                    issue("DATASET_DTYPE", name)
            if ("x" in datasets) != ("y" in datasets):
                issue("INCOMPLETE_XY_PAIR", "x/y")
            for name, value in (("feat_dim", d), ("n_patches", n), ("committed_rows", n)):
                if name in attrs and attrs[name] != value:
                    issue("ATTR_VALUE_MISMATCH", name)
            if "slide_id" in attrs and attrs["slide_id"] != file_path.stem:
                issue("FILENAME_SLIDE_MISMATCH", "slide_id", "error" if opt.profile == "canonical" else "review")
            if expected_patient_id is not None and attrs.get("patient_id") != expected_patient_id:
                issue("PATIENT_MAPPING_MISMATCH", "patient_id")
            if opt.require_clinical and (expected_patient_id is None or "patient_id" not in attrs):
                issue("VERIFIED_PATIENT_MAPPING_REQUIRED", "patient_id", "review")
            if opt.require_spatial and attrs.get("coordinate_space") != "level0":
                issue("SPATIAL_PROVENANCE_REQUIRED", "coordinate_space", "review")

            if opt.profile == "canonical":
                for name in (*BASE_KEYS, "row_sha256"):
                    if name not in datasets:
                        issue("CANONICAL_DATASET_REQUIRED", name)
                for name in ("slide_id", "feat_dim", "n_patches", *IDENTITY_KEYS, "generation", "h5_contract_version",
                             "row_digest_version", "committed_rows", "source_role", "coordinate_space", "geometry_policy", "ordered_rows_sha256"):
                    if name not in attrs:
                        issue("CANONICAL_ATTR_REQUIRED", name)
                for name in ("h5_contract_version", "row_digest_version"):
                    if name in attrs and attrs[name] != 1:
                        issue("UNSUPPORTED_VERSION", name)
                for name in BASE_KEYS:
                    if name in datasets and datasets[name].chunks is None:
                        issue("CANONICAL_CHUNKING_REQUIRED", name)
                if attrs.get("coordinate_space") not in ("level0", "synthetic"):
                    issue("COORDINATE_SPACE_REQUIRED", "coordinate_space")
            for name in ("checkpoint_sha256", "preprocess_sha256", "source_fingerprint", "ordered_rows_sha256"):
                if name in attrs and not _hex64(attrs[name]):
                    issue("INVALID_SHA256", name)
            if all(name in attrs for name in IDENTITY_KEYS):
                # Publish fingerprints, never untrusted free text metadata.
                result.identity = {name: hashlib.sha256(attrs[name].encode("utf-8")).hexdigest() for name in IDENTITY_KEYS}
                result.identity["feat_dim"] = str(d)
            else:
                issue("ENCODER_IDENTITY_UNVERIFIED", "encoder", "warning")
            if expected_identity is not None:
                if any(attrs.get(name) != value for name, value in expected_identity.items()):
                    issue("ENCODER_IDENTITY_MISMATCH", "encoder")
            has_digest = "row_sha256" in datasets
            if has_digest:
                if attrs.get("row_digest_version") != 1 or not attrs.get("generation") or "coords" not in datasets or "patch_id" not in datasets:
                    issue("ROW_DIGEST_PREREQUISITES", "row_sha256")
                for ds_name, attr_name in (("row_source", "source_fingerprint"), ("row_page", "page"),
                                           ("row_level", "level"), ("row_size", "patch_size")):
                    if ds_name not in datasets and attr_name not in attrs:
                        issue("ROW_PROVENANCE_REQUIRED", ds_name)
            elif expected_ordered_digest is not None or expected_row_digests is not None:
                issue("ROW_DIGEST_REQUIRED", "row_sha256")
            if result.errors:
                return result
            # Reserve half for HDF5 decode, then conservatively allow four row
            # copies plus per-ID/digest Python objects and NumPy temporaries.
            per_row = 4 * (d * 4 + 16 + 8 + 100 + 64 + 64 + 32) + 2048
            rows_per_read = min(opt.chunk_rows, (opt.buffer_bytes // 2) // per_row)
            if rows_per_read < 1:
                issue("ONE_ROW_EXCEEDS_BUDGET", "features")
                result.unverifiable_reason = "DECODE_BUDGET"  # MỚI
                return result
            expected_iter = iter(expected_row_digests) if expected_row_digests is not None else None
            ordered = hashlib.sha256()
            first_feature: np.ndarray | None = None
            identical = True
            # SỬA: an unusable owned scratch directory means "cannot check", not invalid data.
            try:
                scratch = tempfile.TemporaryDirectory(prefix="h5-contract-", dir=opt.temp_dir)
            except OSError:
                result.unverifiable_reason = "SCRATCH_IO"
                raise
            with scratch as tmp:
                db_path = Path(tmp) / "ids.sqlite"
                db = sqlite3.connect(db_path)
                try:
                    db.execute("PRAGMA cache_size=-1024")
                    db.execute("PRAGMA temp_store=FILE")
                    db.execute("PRAGMA journal_mode=OFF")  # disposable owned scratch index only
                    db.execute("PRAGMA synchronous=OFF")
                    db.execute(f"PRAGMA max_page_count={opt.sqlite_max_bytes // 4096}")
                    db.execute("CREATE TABLE ids (id BLOB PRIMARY KEY) WITHOUT ROWID")
                    for start in range(0, n, rows_per_read):
                        stop = min(start + rows_per_read, n)
                        current = (start, stop)
                        block = {name: ds[start:stop] for name, ds in datasets.items() if name in (*BASE_KEYS, *ROW_KEYS)}
                        result.max_read_rows = max(result.max_read_rows, stop - start)
                        values = block["features"]
                        if not np.isfinite(values).all():
                            issue("NONFINITE_FEATURE", "features", rows=current)
                        result.zero_rows += int(np.count_nonzero(np.all(values == 0, axis=1)))
                        if first_feature is None:
                            first_feature = values[0].copy()
                        identical = identical and bool(np.all(values == first_feature))
                        if "coords" in block:
                            coords = block["coords"]
                            if np.any(coords < 0):
                                issue("NEGATIVE_COORDINATE", "coords", rows=current)
                            # Python int compares exactly, including int64 values >2**53.
                            exact = all(int(float(np.float32(int(v)))) == int(v) for v in coords.flat)
                            if not exact:
                                issue("FLOAT32_COORDINATE_LOSS", "coords", "error" if opt.profile == "canonical" else "review", current)
                            if "x" in block and "y" in block:
                                for axis, name in enumerate(("x", "y")):
                                    # SỬA: legacy x/y equal to the int64->float32 cast of exact coords is the
                                    # documented consumer precision loss (FLOAT32_COORDINATE_LOSS review above).
                                    projection = coords[:, axis].astype(np.float32)
                                    if any(not np.isfinite(v) or (float(v) != int(c) and (opt.profile == "canonical" or v != p))
                                           for v, c, p in zip(block[name], coords[:, axis], projection)):
                                        issue("COORDINATE_ALIGNMENT", name, rows=current)
                        for name in ("x", "y"):
                            if name in block and (not np.isfinite(block[name]).all() or np.any(block[name] < 0)):
                                issue("INVALID_XY", name, rows=current)
                            # SỬA: legacy streaming casts XY to int64; fractional
                            # or overflowing values must not pass as exact coords.
                            if name in block and any(np.isfinite(v) and (float(v) != int(v) or int(v) >= 2**63) for v in block[name]):
                                issue("NONINTEGER_OR_OVERFLOW_XY", name, rows=current)
                        for offset in range(stop - start):
                            row_range = (start + offset, start + offset + 1)
                            pid = ""
                            if "patch_id" in block:
                                raw = bytes(block["patch_id"][offset])
                                try:
                                    pid = raw.decode("utf-8")
                                    if not raw or len(raw) > 100 or b"\0" in raw:
                                        raise ValueError("invalid identifier")
                                except (UnicodeError, ValueError):
                                    issue("INVALID_PATCH_ID", "patch_id", rows=row_range)
                                try:
                                    db.execute("INSERT INTO ids VALUES (?)", (raw,))
                                except sqlite3.IntegrityError:
                                    issue("DUPLICATE_PATCH_ID", "patch_id", rows=row_range)
                            if not has_digest:
                                continue
                            source = _text(block["row_source"][offset]) if "row_source" in block else attrs["source_fingerprint"]
                            page = int(block["row_page"][offset]) if "row_page" in block else int(attrs["page"])
                            level = int(block["row_level"][offset]) if "row_level" in block else int(attrs["level"])
                            size = tuple(map(int, block["row_size"][offset])) if "row_size" in block else (int(attrs["patch_size"]),) * 2
                            # SỬA: a scalar is truthful only when uniform across rows.
                            for ds_name, attr_name, row_value in (("row_source", "source_fingerprint", source),
                                    ("row_page", "page", page), ("row_level", "level", level),
                                    ("row_size", "patch_size", size)):
                                scalar = attrs.get(attr_name)
                                if ds_name == "row_size" and scalar is not None:
                                    scalar = (int(scalar), int(scalar))
                                if ds_name in block and scalar is not None and scalar != row_value:
                                    issue("SCALAR_ROW_PROVENANCE_CONFLICT", ds_name, rows=row_range)
                            if not _hex64(source) or page < 0 or level < 0 or min(size) < 1:
                                issue("INVALID_ROW_PROVENANCE", "row_sha256", rows=row_range)
                            digest = row_digest(values[offset], row=start + offset, generation=attrs["generation"], source=source,
                                                page=page, level=level, x=int(block["coords"][offset, 0]),
                                                y=int(block["coords"][offset, 1]), size=size, patch_id=pid)
                            if _text(block["row_sha256"][offset]) != digest:
                                issue("ROW_DIGEST_MISMATCH", "row_sha256", rows=row_range)
                            if expected_iter is not None and next(expected_iter, None) != digest:
                                issue("TRUSTED_ROW_MISMATCH", "row_sha256", rows=row_range)
                            ordered.update(bytes.fromhex(digest))
                        db.commit()
                        result.sqlite_peak_bytes = max(result.sqlite_peak_bytes, db_path.stat().st_size)
                        result.rows_checked = stop
                        del block, values
                finally:
                    db.close()
            if expected_iter is not None and next(expected_iter, None) is not None:
                issue("TRUSTED_ROW_COUNT_MISMATCH", "row_sha256", rows=(n, n))
            if has_digest:
                result.ordered_rows_sha256 = ordered.hexdigest()
                if "ordered_rows_sha256" in attrs and attrs["ordered_rows_sha256"] != ordered.hexdigest():
                    issue("ORDERED_DIGEST_MISMATCH", "ordered_rows_sha256", rows=(0, n))
                if expected_ordered_digest is not None and expected_ordered_digest != ordered.hexdigest():
                    issue("TRUSTED_ORDERED_DIGEST_MISMATCH", "ordered_rows_sha256", rows=(0, n))
                if not result.errors:
                    result.alignment = "TRUSTED_LEDGER_MATCH" if expected_ordered_digest is not None or expected_iter is not None else "INTERNAL_DIGEST_ONLY"
            else:
                issue("ROW_PROVENANCE_UNVERIFIED", "row_sha256", "warning")
            if result.zero_rows:
                issue("ZERO_FEATURE_REQUIRES_ORACLE", "features", "review", (0, n))
            if n > 1 and identical:
                issue("COLLAPSED_FEATURES_REQUIRE_ORACLE", "features", "review", (0, n))
            result.status = "INVALID" if result.errors else "NO_PATCHES" if n == 0 else "REVIEW_REQUIRED" if result.reviews else "PASS"
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, OverflowError, sqlite3.Error) as exc:
        if isinstance(exc, sqlite3.Error):
            result.unverifiable_reason = "SCRATCH_IO"  # MỚI: SQLite backs only the owned scratch index
        issue("VALIDATION_IO_OR_METADATA_FAILURE", "artifact", rows=current)
        result.status = "INVALID"
    return result


def iter_validate_cohort(paths: Iterable[str | Path], *, options: ValidationOptions | None = None,
                         expected_identity: dict[str, str] | None = None,
                         salt: bytes | None = None) -> Iterator[ValidationResult]:
    """Check one file at a time; never infer compatibility from D or keep a cohort list.

    Consume the entire iterator and reject the cohort if any result is unusable.
    Earlier results are provisional until exhaustion. Equality of declared identity
    does not verify model weights; use externally verified expected_identity.
    """
    key = salt if salt is not None else privacy.get_salt(_SALT_ROOT)  # SỬA: not CWD-dependent
    first_identity: dict[str, str] | None = None
    for path in paths:
        result = validate_h5(path, options=options, expected_identity=expected_identity, salt=key)
        code = None
        if result.identity is None:
            code = "COHORT_IDENTITY_REQUIRED"
        elif first_identity is None:
            first_identity = result.identity
        elif result.identity != first_identity:
            code = "COHORT_EMBEDDING_SPACE_MISMATCH"
        if code:
            result.errors += 1
            result.issue_count += 1
            result.status = "INVALID"
            if len(result.issues) < (options or ValidationOptions()).max_issues:
                result.issues.append({"code": code, "location": "encoder", "severity": "error", "row_range": None})
        yield result
