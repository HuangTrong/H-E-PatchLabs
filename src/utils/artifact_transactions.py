"""# MỚI: Local, cooperative artifact transactions; no compute transformations.

Writers own a persistent OS lock and publish only closed, validated files.
Readers pin one immutable generation. Files are fsynced before replacement;
POSIX directories are fsynced too. Windows process-kill visibility is supported,
not power-loss durability or unverified network-storage locking semantics.
Never delete lock anchors, foreign staging, or committed generations here.
"""
from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
import ntpath
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import sqlite3
import tempfile
import time
from typing import Any, Callable, Iterable, Iterator
import uuid

Validator = Callable[[Path], Any]
Checkpoint = Callable[[str], None] | None
BLOCK_BYTES = 1024 * 1024
METADATA_BYTES = 64 * 1024
GENERATION_DIR = ".artifact-generations"


class ArtifactConflict(RuntimeError):
    """An owner is active or the caller's expected revision is stale."""


class ArtifactValidationError(ValueError):
    """A complete artifact could not be proven; raw metadata is not logged."""


class ArtifactUnverifiable(ArtifactValidationError):
    """# MỚI: The check could not run (I/O, scratch, budget); not a contract verdict.

    Still fail-closed: existing ``except ArtifactValidationError`` callers are
    unchanged. ``reason`` mirrors P02 ``unverifiable_reason`` or is ``"IO"``.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(f"Artifact could not be verified ({reason}); not a contract rejection")
        self.reason = reason

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.reason,)  # pickle/copy rebuild from reason, not the message


# MỚI: P02 may set unverifiable_reason and still report real contract errors (e.g. a
# budget-exceeding chunk plus missing canonical keys). Only a result whose every error
# is a budget/scratch condition is "could not check"; anything else is a rejection.
_BUDGET_ERROR_CODES = frozenset({"DECODE_CHUNK_EXCEEDS_BUDGET", "ONE_ROW_EXCEEDS_BUDGET"})


def _unverifiable_reason(result: Any) -> str | None:
    reason = getattr(result, "unverifiable_reason", None)
    issues = getattr(result, "issues", None)
    if not reason or not isinstance(issues, list) or getattr(result, "issue_count", None) != len(issues):
        return None  # truncated diagnostics cannot prove the absence of a data error
    allowed = _BUDGET_ERROR_CODES | ({"VALIDATION_IO_OR_METADATA_FAILURE"} if reason == "SCRATCH_IO" else set())
    if any(issue.get("severity") == "error" and issue.get("code") not in allowed for issue in issues):
        return None
    return reason


# MỚI: Windows readers open without FILE_SHARE_DELETE, so replacing or opening a
# pointer can fail transiently. Bounded (~1 s) retry; other platforms re-raise.
_SHARING_RETRY_DELAYS_S = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 0.5)


def _retry_sharing(operation: Callable[[], Any]) -> Any:
    for delay in (*_SHARING_RETRY_DELAYS_S, None):
        try:
            return operation()
        except PermissionError:
            if os.name != "nt" or delay is None:
                raise
            time.sleep(delay)


def _point(hook: Checkpoint, phase: str) -> None:
    if hook is not None:
        hook(phase)


def file_sha256(path: str | Path) -> str:
    """Hash in fixed byte blocks without materializing the artifact."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _hex(value: Any, length: int = 64) -> bool:
    return isinstance(value, str) and len(value) == length and all(c in "0123456789abcdef" for c in value)


def _plain_path(path: str | Path) -> Path:
    """Reject symlinks/junctions rather than following them into another owner."""
    target = Path(os.path.abspath(Path(path).expanduser()))
    for part in (target, *target.parents):
        if part.is_symlink() or (part.exists() and part.resolve() != part):
            raise ArtifactValidationError("Linked artifact paths are not supported")
    return target


def _sync_directory(path: Path) -> None:
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class OutputOwner:
    """One nonblocking OS lock, released on process death; PID is never proof.

    The lock may extend beyond EOF. Its inode/name must remain persistent.
    Descriptors are non-inheritable; each slide job acquires its own owner.
    """

    def __init__(self, lock_path: str | Path) -> None:
        self.path = _plain_path(lock_path)
        self.nonce = uuid.uuid4().hex
        self._fd: int | None = None

    def __enter__(self) -> OutputOwner:
        if self._fd is not None:
            raise ArtifactConflict("Owner is already active")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.set_inheritable(fd, False)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            elif os.name == "posix":
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                raise OSError("Unsupported locking platform")
        except OSError as exc:
            os.close(fd)
            raise ArtifactConflict("Output ownership unavailable") from exc
        self._fd = fd
        return self

    def __exit__(self, *args: Any) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


def _expect_file(path: Path, expected_sha256: str | None) -> None:
    if expected_sha256 is None:
        if path.exists():
            raise ArtifactConflict("Output already exists; explicit revision required")
    elif not _hex(expected_sha256) or not path.is_file() or file_sha256(path) != expected_sha256:
        raise ArtifactConflict("Output revision changed")


@contextmanager
def _publish(path: Path, validator: Validator, *, expected_sha256: str | None = None,
             checkpoint: Checkpoint = None) -> Iterator[Path]:
    """Caller holds ownership; validate before replace, clean only our temp."""
    _expect_file(path, expected_sha256)
    staging = Path(tempfile.mkdtemp(prefix=f".txn-{os.getpid()}-", dir=path.parent))
    # SỬA: same stem keeps H5 slide_id/filename validation, but an orphan left by a
    # hard kill no longer matches recursive "*.h5"/"*.csv" discovery (as P16).
    candidate = staging / path.with_suffix(".part").name
    try:
        yield candidate
        _point(checkpoint, "closed")
        with candidate.open("r+b") as handle:
            os.fsync(handle.fileno())
        result = validator(candidate)
        if result is False or (hasattr(result, "ok") and not result.ok):
            # SỬA: "could not check" stays distinguishable from a data rejection.
            reason = _unverifiable_reason(result)
            if reason:
                raise ArtifactUnverifiable(reason)
            raise ArtifactValidationError("Artifact validator rejected output")
        _point(checkpoint, "validated")
        _expect_file(path, expected_sha256)
        attempts = 0

        def replace() -> None:
            nonlocal attempts
            if attempts:  # SỬA: a retry never skips the CAS/create-only check
                _expect_file(path, expected_sha256)
            attempts += 1
            os.replace(candidate, path)

        _retry_sharing(replace)  # SỬA: Windows sharing violation is retried, bounded
        _point(checkpoint, "replaced")
        _sync_directory(path.parent)
    finally:
        # Never glob other .tmp paths and never recursively delete a directory.
        candidate.unlink(missing_ok=True)
        # SỬA: An empty staging lock must not mask the publication result/error.
        try:
            staging.rmdir()
        except OSError:
            pass


@contextmanager
def atomic_output(path: str | Path, validator: Validator, *, expected_sha256: str | None = None,
                  _checkpoint: Checkpoint = None) -> Iterator[Path]:
    """Yield a private path. Caller must close all handles before returning.

    Default is create-only; replacements require a SHA256 compare-and-swap.
    A grouped artifact must use GenerationWriter instead of separate flat files.
    """
    target = _plain_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with OutputOwner(target.with_name(f".{target.name}.owner.lock")):
        with _publish(target, validator, expected_sha256=expected_sha256, checkpoint=_checkpoint) as candidate:
            yield candidate


def _write_fragments(path: Path, fragments: Iterable[str], *, newline: str | None,
                     checkpoint: Checkpoint = None) -> str:
    """Encode bounded UTF-8 blocks; compute a proof of the actual written bytes."""
    if newline not in (None, "", "\n", "\r", "\r\n"):
        raise ValueError("Unsupported newline")
    digest = hashlib.sha256()
    replacement = os.linesep if newline is None else newline
    with path.open("xb") as handle:
        for fragment in fragments:
            if not isinstance(fragment, str):
                raise TypeError("Text fragments must be strings")
            for offset in range(0, len(fragment), 16384):
                text = fragment[offset:offset + 16384]
                if replacement not in ("", "\n"):
                    text = text.replace("\n", replacement)
                block = text.encode("utf-8")
                handle.write(block)
                digest.update(block)
            _point(checkpoint, "writing")
        handle.flush()
        os.fsync(handle.fileno())
    return digest.hexdigest()


def atomic_write_text(path: str | Path, fragments: Iterable[str], *, newline: str | None = None,
                      validator: Validator | None = None, expected_sha256: str | None = None,
                      _checkpoint: Checkpoint = None) -> Path:
    """Preserve text/newline values; reject incomplete producers and byte loss."""
    proof: str | None = None

    def validate(candidate: Path) -> Any:
        if proof != file_sha256(candidate):
            raise ArtifactValidationError("Written byte proof mismatch")
        return validator(candidate) if validator else None

    with atomic_output(path, validate, expected_sha256=expected_sha256, _checkpoint=_checkpoint) as candidate:
        proof = _write_fragments(candidate, fragments, newline=newline, checkpoint=_checkpoint)
    return Path(path).expanduser().absolute()


def atomic_write_json(path: str | Path, value: Any, *, indent: int | None = 2,
                      ensure_ascii: bool = True, **publication: Any) -> Path:
    """Stream JSONEncoder output; no NaN/Inf and no partial JSON publication."""
    encoder = json.JSONEncoder(indent=indent, ensure_ascii=ensure_ascii, allow_nan=False)
    return atomic_write_text(path, encoder.iterencode(value), **publication)


def atomic_write_json_records(path: str | Path, records: Iterable[Any], **publication: Any) -> Path:
    """Stream a JSON array without collecting records; working memory is one record."""
    def fragments() -> Iterator[str]:
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False)
        yield "["
        for index, record in enumerate(records):
            if index:
                yield ", "
            yield from encoder.iterencode(record)
        yield "]"
    return atomic_write_text(path, fragments(), **publication)


def _csv_fragments(rows: Iterable[dict[str, Any]], fieldnames: Iterable[str] | None,
                   dialect: str, fmtparams: dict[str, Any]) -> Iterator[str]:
    import io
    iterator = iter(rows)
    first = next(iterator, None)
    names = list(fieldnames) if fieldnames is not None else list(first.keys()) if first is not None else []
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=names, dialect=dialect, **fmtparams)
    writer.writeheader()
    yield buffer.getvalue()
    for row in itertools.chain(() if first is None else (first,), iterator):
        buffer.seek(0)
        buffer.truncate()
        writer.writerow(row)
        yield buffer.getvalue()


def atomic_write_csv(path: str | Path, rows: Iterable[dict[str, Any]], *,
                     fieldnames: Iterable[str] | None = None, dialect: str = "excel",
                     fmtparams: dict[str, Any] | None = None, **publication: Any) -> Path:
    """Keep DictWriter field order/quoting/float format; buffer at most one row."""
    return atomic_write_text(path, _csv_fragments(rows, fieldnames, dialect, fmtparams or {}),
                             newline="", **publication)


def _validate_h5_publication(candidate: Path) -> Any:
    """# MỚI: Default flat H5 proof: P02 canonical profile (required keys/provenance)."""
    from .h5_contract import ValidationOptions, validate_h5
    return validate_h5(candidate, options=ValidationOptions(profile="canonical", temp_dir=candidate.parent))


def atomic_write_h5(path: str | Path, chunks: Iterable[Any], write_chunk: Callable[[Any, Any], None], *,
                    initialize: Callable[[Any], None], finalize: Callable[[Any], None] | None = None,
                    validator: Validator | None = None, **publication: Any) -> Path:
    """Write caller-owned bounded chunks unchanged, close HDF5, then validate.

    SỬA: default is the canonical P02 profile; any P02 result must also be usable
    (rows > 0, no review). NO_PATCHES/REVIEW_REQUIRED are never published here.
    """
    import h5py
    check = validator or _validate_h5_publication

    def validate(candidate: Path) -> Any:
        result = check(candidate)
        if hasattr(result, "usable") and getattr(result, "ok", True) and not result.usable:
            raise ArtifactValidationError("HDF5 result is not usable (no rows or review required)")
        return result

    with atomic_output(path, validate, **publication) as candidate:
        with h5py.File(candidate, "w") as handle:
            initialize(handle)
            for chunk in chunks:
                write_chunk(handle, chunk)
                _point(publication.get("_checkpoint"), "writing")
            if finalize is not None:
                finalize(handle)
            handle.flush()
    return Path(path).expanduser().absolute()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def model_fingerprint(identity: dict[str, str]) -> str:
    """Version the complete encoder identity, never infer it from feature dimension."""
    from .h5_contract import IDENTITY_KEYS
    if set(identity) != set(IDENTITY_KEYS) or any(not isinstance(v, str) or not v for v in identity.values()):
        raise ArtifactValidationError("Full model identity required")
    return hashlib.sha256(_json_bytes(identity)).hexdigest()


def _provenance(value: dict[str, Any]) -> dict[str, Any]:
    keys = {"source_fingerprint", "config_sha256", "model_version", "geometry_version", "row_count",
            "row_range", "ordered_rows_sha256"}
    if not isinstance(value, dict) or set(value) != keys or len(_json_bytes(value)) > METADATA_BYTES:
        raise ArtifactValidationError("Invalid generation provenance")
    for key in ("source_fingerprint", "config_sha256", "model_version", "ordered_rows_sha256"):
        if not _hex(value[key]):
            raise ArtifactValidationError("Invalid provenance fingerprint")
    count, span = value["row_count"], value["row_range"]
    if (type(count) is not int or count < 0 or not isinstance(span, list) or len(span) != 2
            or any(type(v) is not int for v in span) or span[0] < 0 or span[1] - span[0] != count):
        raise ArtifactValidationError("Invalid committed row range")
    if not isinstance(value["geometry_version"], str) or not value["geometry_version"]:
        raise ArtifactValidationError("Geometry version required")
    return json.loads(_json_bytes(value))


def _is_directory(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _read_metadata(path: Path) -> dict[str, Any]:
    def read() -> bytes:
        try:
            with path.open("rb") as handle:
                return handle.read(METADATA_BYTES + 1)
        except PermissionError:
            if _is_directory(path):  # Windows open(dir): a layout error, never retried
                raise IsADirectoryError("Metadata path is a directory") from None
            raise

    try:
        raw = _retry_sharing(read)  # SỬA: pointer may be mid-replace on Windows
    except OSError as exc:
        # SỬA (PROCESSING_BUGS §4.2): an unreadable file is not proof of corruption.
        layout_error = isinstance(exc, (FileNotFoundError, IsADirectoryError, NotADirectoryError)) or _is_directory(path)
        if layout_error:
            raise ArtifactValidationError("Missing or corrupt completion metadata") from exc
        raise ArtifactUnverifiable("IO") from exc
    try:
        if len(raw) > METADATA_BYTES:
            raise ValueError("metadata cap")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("object required")
        return value
    except (ValueError, UnicodeError) as exc:
        raise ArtifactValidationError("Missing or corrupt completion metadata") from exc


def _windows_reserved(name: str) -> bool:
    """# MỚI: Check Windows names on every host, including Python 3.10-3.12."""
    checker = getattr(ntpath, "isreserved", None)
    if checker is not None:
        return checker(name)
    return PureWindowsPath(name).is_reserved()


def _member(directory: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or len(name.encode("utf-8")) > 512:
        raise ArtifactValidationError("Invalid artifact name")
    parts = name.split("/")
    head = parts[0].casefold()
    if (PurePosixPath(name).is_absolute() or any(p in ("", ".", "..") or p.startswith(".")
            or p.endswith((" ", ".")) or _windows_reserved(p)
            or any(c in p for c in '\x00\\:<>"|?*') for p in parts)
            or head in {"inventory.sqlite", "completion.json", "current.json"}
            or head.startswith("inventory.sqlite-")):  # SỬA: SQLite journal/WAL/SHM sidecars
        raise ArtifactValidationError("Unsafe or reserved artifact name")
    path = _plain_path(directory.joinpath(*parts))
    if not path.is_relative_to(directory):
        raise ArtifactValidationError("Artifact escaped generation")
    return path


def _connect_inventory(path: Path) -> sqlite3.Connection:
    # Read-only URI avoids creating a missing inventory or modifying a committed one.
    connection = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA cache_size=-2048")
    connection.execute("PRAGMA temp_store=FILE")
    return connection


@dataclass(frozen=True)
class GenerationSnapshot:
    """Pinned generation; pass file(name) to actual legacy readers explicitly."""
    directory: Path
    generation: str
    provenance: dict[str, Any]

    def file(self, name: str) -> Path:
        """Resolve within this snapshot, verify indexed bytes; never reread CURRENT."""
        path = _member(self.directory, name)
        try:  # SỬA: same exception taxonomy as resolve_generation
            db = _connect_inventory(self.directory / "inventory.sqlite")
            try:
                row = db.execute("SELECT size,sha256 FROM files WHERE name=?", (name,)).fetchone()
            finally:
                db.close()
        except sqlite3.Error as exc:
            raise ArtifactValidationError("Corrupt generation inventory") from exc
        if row is None or not path.is_file() or path.stat().st_size != row[0] or file_sha256(path) != row[1]:
            raise ArtifactValidationError("Missing or changed generation artifact")
        return path


def resolve_generation(root: str | Path, *, expected_provenance: dict[str, Any] | None = None) -> GenerationSnapshot:
    """Validate one complete generation in bounded memory; no image decoding."""
    base = _plain_path(root)
    pointer = _read_metadata(_plain_path(base / "CURRENT.json"))
    generation = pointer.get("generation")
    if (type(pointer.get("version")) is not int or pointer["version"] != 1
            or not _hex(generation, 32) or not _hex(pointer.get("completion_sha256"))):
        raise ArtifactValidationError("Invalid generation pointer")
    directory = _plain_path(base / GENERATION_DIR / generation)
    marker = _plain_path(directory / "completion.json")
    if (not marker.is_file() or marker.stat().st_size > METADATA_BYTES
            or file_sha256(marker) != pointer["completion_sha256"]):
        raise ArtifactValidationError("Stale completion marker")
    manifest = _read_metadata(marker)
    if (type(manifest.get("version")) is not int or manifest["version"] != 1 or manifest.get("state") != "COMPLETE"
            or manifest.get("generation") != generation or not _hex(manifest.get("owner_nonce"), 32)):
        raise ArtifactValidationError("Incomplete generation")
    provenance = _provenance(manifest.get("provenance"))
    if expected_provenance is not None and provenance != _provenance(expected_provenance):
        raise ArtifactConflict("Generation provenance changed")
    inventory = _plain_path(directory / "inventory.sqlite")
    if (not inventory.is_file() or file_sha256(inventory) != manifest.get("inventory_sha256")
            or type(manifest.get("file_count")) is not int or manifest["file_count"] < 1):
        raise ArtifactValidationError("Invalid generation inventory")
    db = _connect_inventory(inventory)
    count = 0
    try:
        required = db.execute("SELECT count(*) FROM required").fetchone()[0]
        if (required != manifest["file_count"]
                or db.execute("SELECT name FROM required EXCEPT SELECT name FROM files LIMIT 1").fetchone()
                or db.execute("SELECT name FROM files EXCEPT SELECT name FROM required LIMIT 1").fetchone()):
            raise ArtifactValidationError("Incomplete declared artifact set")
        for name, size, digest in db.execute("SELECT name,size,sha256 FROM files ORDER BY name"):
            path = _member(directory, name)
            if not path.is_file() or path.stat().st_size != size or file_sha256(path) != digest:
                raise ArtifactValidationError("Missing or corrupt generation payload")
            count += 1
    except sqlite3.Error as exc:
        raise ArtifactValidationError("Corrupt generation inventory") from exc
    finally:
        db.close()
    if count != manifest["file_count"]:
        raise ArtifactValidationError("Generation inventory count mismatch")
    return GenerationSnapshot(directory, generation, provenance)


class GenerationWriter:
    """One logical output transaction with bounded on-disk file inventory.

    No implicit last-writer-wins: a replacement requires expected_generation.
    Incomplete private generations remain as evidence after failure; a new owner
    starts fresh, never guesses ownership from a PID or scavenges old files.
    """

    def __init__(self, root: str | Path, provenance: dict[str, Any], *, required_files: Iterable[str],
                 expected_generation: str | None = None,
                 inventory_max_bytes: int = 2 * 1024**3, _checkpoint: Checkpoint = None) -> None:
        self.root = _plain_path(root)
        self.provenance = _provenance(provenance)
        self._provenance_bytes = _json_bytes(self.provenance)
        self.expected_generation = expected_generation
        self._required_files = iter(required_files)
        if inventory_max_bytes < 16384:
            raise ValueError("Inventory budget too small")
        self.inventory_max_bytes = inventory_max_bytes
        self.generation = uuid.uuid4().hex
        self.directory = self.root / GENERATION_DIR / self.generation
        self.owner = OutputOwner(self.root / ".output.owner.lock")
        self._db: sqlite3.Connection | None = None
        self._checkpoint = _checkpoint
        self._committed = False
        self._failed = False

    def __enter__(self) -> GenerationWriter:
        self.owner.__enter__()
        try:
            pointer = self.root / "CURRENT.json"
            if pointer.exists():
                snapshot = resolve_generation(self.root)
                if snapshot.generation != self.expected_generation:
                    raise ArtifactConflict("Current generation differs from expected revision")
            elif self.expected_generation is not None:
                raise ArtifactConflict("Expected generation is missing")
            self._previous_sha = file_sha256(pointer) if pointer.exists() else None
            _plain_path(self.directory).mkdir(parents=True, exist_ok=False)
            self._db = sqlite3.connect(self.directory / "inventory.sqlite")
            self._db.execute("PRAGMA cache_size=-2048")
            self._db.execute("PRAGMA temp_store=FILE")
            self._db.execute(f"PRAGMA max_page_count={self.inventory_max_bytes // 4096}")
            self._db.execute("CREATE TABLE files(name TEXT PRIMARY KEY, name_key TEXT UNIQUE, kind TEXT, size INTEGER, sha256 TEXT, proof TEXT)")
            self._db.execute("CREATE TABLE required(name TEXT PRIMARY KEY, name_key TEXT UNIQUE)")
            count = 0
            for name in self._required_files:
                _member(self.directory, name)
                self._db.execute("INSERT INTO required VALUES(?,?)", (name, name.casefold()))
                count += 1
            if not count:
                raise ArtifactValidationError("Declare at least one required artifact")
            self._db.commit()
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *args: Any) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None
        self.owner.__exit__()

    def add(self, name: str, producer: Callable[[Path], None], *, kind: str,
            validator: Validator) -> Path:
        """Stream one producer to a private path; require post-close validation.

        For HDF5 use add_h5, which enforces P02 and provenance automatically.
        Other application-specific validators must raise on contract violations.
        """
        if self._db is None or self._committed or self._failed:
            raise ArtifactConflict("Generation writer is not active")
        if kind not in ("text", "json", "csv", "h5", "binary"):
            raise ValueError("Unsupported artifact kind")
        path = _member(self.directory, name)
        if not self._db.execute("SELECT 1 FROM required WHERE name=?", (name,)).fetchone():
            raise ArtifactValidationError("Artifact is not declared for this output")
        proof: Any = None

        def validate(candidate: Path) -> Any:
            nonlocal proof
            proof = validator(candidate)
            if proof is False or (hasattr(proof, "ok") and not proof.ok):
                raise ArtifactValidationError("Artifact validator rejected output")
            if kind == "h5" or path.suffix.lower() in (".h5", ".hdf5"):
                proof = self._validate_h5(candidate)
            return proof

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with _publish(path, validate, checkpoint=self._checkpoint) as candidate:
                producer(candidate)
            proof_bytes = _json_bytes(proof if isinstance(proof, dict) else {})
            if len(proof_bytes) > METADATA_BYTES:
                raise ArtifactValidationError("Artifact proof exceeds metadata budget")
            self._db.execute("INSERT INTO files VALUES(?,?,?,?,?,?)", (name, name.casefold(), kind,
                path.stat().st_size, file_sha256(path), proof_bytes.decode("utf-8")))
            self._db.commit()
        except BaseException:
            self._failed = True
            raise
        return path

    def _validate_h5(self, path: Path) -> dict[str, Any]:
        import h5py
        from .h5_contract import IDENTITY_KEYS, ValidationOptions, _text, validate_h5
        result = validate_h5(path, options=ValidationOptions(profile="canonical", temp_dir=self.directory),
                             expected_ordered_digest=self.provenance["ordered_rows_sha256"])
        reason = _unverifiable_reason(result)
        if reason:  # SỬA: scratch/budget failure alone is not a data verdict
            raise ArtifactUnverifiable(reason)
        if (not result.usable or result.rows != self.provenance["row_count"]
                or self.provenance["row_range"] != [0, result.rows]):
            raise ArtifactValidationError("Canonical HDF5 contract rejected generation")
        with h5py.File(path, "r") as handle:
            try:  # SỬA: decode text attrs exactly as P02 `_text` (str or UTF-8 bytes)
                identity = {key: _text(handle.attrs[key]) for key in IDENTITY_KEYS}
                source = _text(handle.attrs["source_fingerprint"])
                geometry = _text(handle.attrs["geometry_policy"])
            except (KeyError, ValueError) as exc:
                raise ArtifactValidationError("HDF5 provenance does not match generation") from exc
            if (source != self.provenance["source_fingerprint"]
                    or geometry != self.provenance["geometry_version"]
                    or model_fingerprint(identity) != self.provenance["model_version"]):
                raise ArtifactValidationError("HDF5 provenance does not match generation")
        return {"contract": 1, "rows": result.rows, "ordered_rows_sha256": result.ordered_rows_sha256}

    def add_h5(self, name: str, producer: Callable[[Path], None]) -> Path:
        """Require canonical schema, trusted row digest and full source/model version."""
        return self.add(name, producer, kind="h5", validator=lambda path: None)

    def _add_fragments(self, name: str, fragments: Iterable[str], kind: str,
                       newline: str | None, validator: Validator | None) -> Path:
        proof: str | None = None
        def produce(path: Path) -> None:
            nonlocal proof
            proof = _write_fragments(path, fragments, newline=newline, checkpoint=self._checkpoint)
        def validate(path: Path) -> Any:
            if file_sha256(path) != proof:
                raise ArtifactValidationError("Written byte proof mismatch")
            return validator(path) if validator else None
        return self.add(name, produce, kind=kind, validator=validate)

    def add_text(self, name: str, fragments: Iterable[str], *, newline: str | None = None,
                 validator: Validator | None = None) -> Path:
        """Stream text into this generation with a post-close byte proof."""
        return self._add_fragments(name, fragments, "text", newline, validator)

    def add_csv(self, name: str, rows: Iterable[dict[str, Any]], *, fieldnames: Iterable[str] | None = None,
                dialect: str = "excel", fmtparams: dict[str, Any] | None = None,
                validator: Validator | None = None) -> Path:
        """Keep CSV formatting; a caller validator can require fields/count/order."""
        return self._add_fragments(name, _csv_fragments(rows, fieldnames, dialect, fmtparams or {}),
                                   "csv", "", validator)

    def add_json(self, name: str, value: Any) -> Path:
        """Stream a JSON encoder, preserving its values and rejecting NaN/Inf."""
        return self._add_fragments(name, json.JSONEncoder(indent=2, allow_nan=False).iterencode(value),
                                   "json", None, None)

    def commit(self) -> GenerationSnapshot:
        """Completion manifest first, CURRENT last; preserve old pinned generations."""
        if self._db is None or self._failed or self._committed:
            raise ArtifactConflict("Generation cannot be committed")
        if _json_bytes(self.provenance) != self._provenance_bytes:
            raise ArtifactValidationError("Provenance changed after writer admission")
        if self._db.execute("SELECT name FROM required EXCEPT SELECT name FROM files LIMIT 1").fetchone():
            raise ArtifactValidationError("Required artifacts are missing")
        count = 0
        for name, size, digest in self._db.execute("SELECT name,size,sha256 FROM files ORDER BY name"):
            path = _member(self.directory, name)
            if not path.is_file() or path.stat().st_size != size or file_sha256(path) != digest:
                raise ArtifactValidationError("Payload changed after validation")
            count += 1
        if not count:
            raise ArtifactValidationError("Empty output generation")
        self._db.close()
        self._db = None
        inventory = self.directory / "inventory.sqlite"
        with inventory.open("r+b") as handle:
            os.fsync(handle.fileno())
        manifest = {"version": 1, "state": "COMPLETE", "generation": self.generation,
                    "owner_nonce": self.owner.nonce, "provenance": self.provenance,
                    "file_count": count, "inventory_sha256": file_sha256(inventory)}
        marker = self.directory / "completion.json"
        atomic_write_json(marker, manifest)
        _sync_directory(self.directory)
        _sync_directory(self.directory.parent)
        _point(self._checkpoint, "completion")
        pointer = {"version": 1, "generation": self.generation, "completion_sha256": file_sha256(marker)}
        atomic_write_json(self.root / "CURRENT.json", pointer, expected_sha256=self._previous_sha)
        self._committed = True
        _point(self._checkpoint, "pointer")
        return resolve_generation(self.root, expected_provenance=self.provenance)
