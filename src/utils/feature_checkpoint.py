"""# MỚI (P16): immutable feature shards and durable ordered-range journal.

No numerical transformations. One P03 OS lock owns the output across recovery,
encoding and publication. Only closed/fsynced shards enter the SQLite FULL
transaction. A killed open H5 is never a source for recovery. Windows guarantees
here concern process death, not power loss or network filesystem semantics.
"""
from __future__ import annotations

import hashlib
import inspect
import importlib.metadata
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Callable, Iterator
import uuid

import h5py
import numpy as np

from .artifact_transactions import (ArtifactConflict, ArtifactValidationError, OutputOwner,
    _expect_file, _plain_path, _sync_directory, atomic_write_json, file_sha256)

BUFFER_BYTES = 1024**2
# Audited CoCa encode_image/_encode_image use visual only, never text_decoder.
# Unknown library source keeps its full state in the identity (fail closed).
_CONCH_IMAGE_ONLY_SOURCE = "7602191a10fd32fbf366b3e9eeeeb20ffa5b80ced04155f77c3766d81732bafd"
BASE = {"features", "coords", "x", "y", "patch_id"}
OPTIONAL = {"row_page", "row_level", "row_size", "row_source", "row_sha256"}


class CheckpointError(ArtifactValidationError):
    """Committed evidence is corrupt; never infer missing data from a marker."""


def fingerprint(value: Any) -> str:
    """Canonical bounded metadata fingerprint; no raw identifiers are logged."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False, default=str).encode()).hexdigest()


def update_arrays(digest: Any, arrays: dict[str, np.ndarray]) -> None:
    """Hash each row in stable key order, independent of execution batch size."""
    names = sorted(arrays)
    for i in range(len(next(iter(arrays.values())))):
        for name in names:
            value = np.asarray(arrays[name][i])
            digest.update(name.encode() + b"\0" + value.dtype.str.encode() + b"\0")
            digest.update(value.tobytes())


def preprocess_identity(preprocess: Any) -> dict[str, Any]:
    """Stable identity for supported deterministic inference transforms.

    Diagnostic repr may contain process addresses. Unknown transforms are not
    certified merely because their class/repr happens to match on restart.
    """
    name = type(preprocess).__name__
    module = type(preprocess).__module__
    if name == "Compose" and module.startswith("torchvision.transforms"):
        return {"compose": [preprocess_identity(step) for step in preprocess.transforms]}
    if inspect.isfunction(preprocess) and preprocess.__name__ == "_convert_to_rgb" and preprocess.__module__.startswith(("conch.", "open_clip.")) and not preprocess.__closure__:
        return {"function": preprocess.__module__ + "." + preprocess.__qualname__,
                "code": hashlib.sha256(inspect.getsource(preprocess).encode()).hexdigest()}
    if module.startswith("torchvision.transforms") and name in {
            "Resize", "CenterCrop", "ToTensor", "PILToTensor", "ConvertImageDtype", "Normalize"}:
        return {"class": module + "." + name, "config": vars(preprocess),
                "code": hashlib.sha256(inspect.getsource(type(preprocess)).encode()).hexdigest()}
    return {"unresolved_preprocess": uuid.uuid4().hex}


def _tensor_blocks(tensor: Any) -> Iterator[Any]:
    """Bounded contiguous CPU byte blocks in logical order, including channels_last."""
    import torch
    tensor = tensor.detach()
    step = max(1, BUFFER_BYTES // tensor.element_size())
    if tensor.numel() <= step:
        yield tensor.to("cpu").contiguous().view(-1).view(torch.uint8).numpy()
    elif tensor.is_contiguous():
        flat = tensor.view(-1)
        for start in range(0, flat.numel(), step):
            yield flat[start:start+step].to("cpu").contiguous().view(torch.uint8).numpy()
    else:
        # Reduce dimensions when even one outer row exceeds the transfer budget.
        row_values = tensor.numel() // tensor.shape[0]
        rows = max(1, step // row_values)
        for start in range(0, tensor.shape[0], rows):
            part = tensor.select(0, start) if rows == 1 else tensor[start:start+rows]
            yield from _tensor_blocks(part)


def encoder_identity(model: Any, preprocess: Any, policy: dict[str, Any]) -> dict[str, str]:
    """Hash actual weights in bounded CPU blocks; unknown models cannot resume.

    A custom non-Module encoder may supply checkpoint_identity for a controlled
    fixture/API contract. Production VLM wrappers expose their actual Module.
    Batch/worker counts are deliberately absent; precision/normalization remain.
    """
    import torch
    from .vlm import VLMEncoder
    module = model if isinstance(model, torch.nn.Module) else getattr(model, "model", None)
    identity: dict[str, Any] = dict(policy)
    identity.update(preprocess=preprocess_identity(preprocess), torch=torch.__version__,
                    model_class=type(model).__module__ + "." + type(model).__qualname__,
                    wrapper_policy={k: getattr(model, k, None) for k in
                                    ("name", "embedding_dim", "output_normalization", "fp16")})
    for name, obj in (("model_code", type(model)), ("transform_code", type(preprocess))):
        try:
            identity[name] = hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()
        except (OSError, TypeError):
            identity[name] = str(obj)
    identity["backend"] = dict(tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        tf32_cudnn=torch.backends.cudnn.allow_tf32, benchmark=torch.backends.cudnn.benchmark,
        deterministic=torch.backends.cudnn.deterministic)
    identity["packages"] = {}
    for package in ("numpy", "Pillow", "torchvision", "conch", "open-clip-torch", "transformers"):
        try:
            identity["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            identity["packages"][package] = None
    if isinstance(module, torch.nn.Module):
        model_file = inspect.getsourcefile(type(model))
        supported = isinstance(model, VLMEncoder) or (
            type(model).__name__ == "ResNetFeatureExtractor" and model_file is not None
            and Path(model_file).resolve() == Path(__file__).resolve().parents[2]/"scripts/04_extract_features.py")
        identity["custom_contract"] = None if supported else (getattr(model, "checkpoint_identity", None) or uuid.uuid4().hex)
        digest = hashlib.sha256()
        identity["architecture"] = repr(module)
        implementation = inspect.getsourcefile(type(module))
        implementation_hash = file_sha256(implementation) if implementation else None
        omit_decoder = (isinstance(model, VLMEncoder) and model.name == "conch"
            and type(module).__module__ == "conch.open_clip_custom.coca_model"
            and type(module).__name__ == "CoCa" and implementation_hash == _CONCH_IMAGE_ONLY_SOURCE)
        identity["model_implementation"] = implementation_hash
        identity["weight_scope"] = "without-unused-text-decoder" if omit_decoder else "full-state"
        checkpoint = getattr(model, "model_id", None)
        if checkpoint and Path(checkpoint).expanduser().is_file():
            identity["checkpoint_sha256"] = file_sha256(Path(checkpoint).expanduser())
        for key, tensor in module.state_dict().items():
            if omit_decoder and key.startswith("text_decoder."):
                continue
            if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
                # Opaque state cannot authorize cross-process reuse.
                identity["unresolved_state"] = uuid.uuid4().hex
                continue
            digest.update(f"{key}:{tuple(tensor.shape)}:{tensor.dtype}".encode())
            for block in _tensor_blocks(tensor):
                digest.update(memoryview(block))
        identity["weights"] = digest.hexdigest()
    else:
        identity["custom_identity"] = getattr(model, "checkpoint_identity", None) or uuid.uuid4().hex
    identity["checkpoint_code"] = file_sha256(__file__)
    return {"model_sha256": fingerprint(identity),
            "preprocess_sha256": fingerprint(identity["preprocess"]),
            "config_sha256": fingerprint(policy)}


def checkpoint_root(output: Path) -> Path:
    """Private progress directory for a flat H5 output, stable across processes."""
    return output.parent / (".feature-progress-" + hashlib.sha256(output.name.encode()).hexdigest()[:24])


def has_checkpoint(output: Path) -> bool:
    return (checkpoint_root(output) / "current.json").is_file()


class FeatureCheckpoint:
    """Persistent ordered prefix; only the lock owner can append or publish.

    Progress RAM is independent of total ranges; SQLite cursors and H5 slices
    are bounded. All obsolete/uncommitted evidence is retained, never borrowed
    or deleted by another generation. Caller owns source validation callbacks.
    """

    def __init__(self, output: str | Path, identity: dict[str, Any], n_rows: int, *,
                 overwrite: bool = False, _checkpoint: Callable[[str], None] | None = None) -> None:
        self.output = _plain_path(output)
        self.root = _plain_path(checkpoint_root(self.output))
        self.identity = fingerprint(identity)
        self.description = identity
        self.n_rows = n_rows
        self.overwrite = overwrite
        self.hook = _checkpoint
        self.owner = OutputOwner(self.output.with_name(f".{self.output.name}.owner.lock"))
        self.db: sqlite3.Connection | None = None
        self.committed_rows = 0
        self.meta: dict[str, Any] = {}
        self.generation = ""

    def point(self, name: str) -> None:
        if self.hook is not None:
            self.hook(name)

    def _connect(self, path: Path) -> sqlite3.Connection:
        db = sqlite3.connect(path)
        db.execute("PRAGMA cache_size=-1024")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA synchronous=FULL")
        return db

    def _save(self) -> None:
        assert self.db is not None
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (1,?)", (json.dumps(self.meta, sort_keys=True),))
        self.db.commit()

    def __enter__(self) -> FeatureCheckpoint:
        if self.n_rows < 1:
            raise ValueError("No patches to checkpoint")
        self.owner.__enter__()
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            pointer = self.root / "current.json"
            current = file_sha256(self.output) if self.output.exists() else None
            resume = False
            if pointer.exists():
                if pointer.stat().st_size > 4096:
                    raise CheckpointError("Oversized checkpoint pointer")
                generation = json.loads(pointer.read_text(encoding="utf-8"))["generation"]
                if not isinstance(generation, str) or len(generation) != 32 or any(c not in "0123456789abcdef" for c in generation):
                    raise CheckpointError("Invalid generation pointer")
                self.directory = _plain_path(self.root / generation)
                journal = _plain_path(self.directory / "journal.sqlite")
                if not journal.is_file():
                    raise CheckpointError("Missing checkpoint journal")
                self.db = self._connect(journal)
                result = self.db.execute("SELECT value FROM meta WHERE id=1").fetchone()
                self.meta = json.loads(result[0])
                if self.meta["generation"] != generation or self.meta["version"] != 1:
                    raise CheckpointError("Invalid checkpoint generation")
                resume = (self.meta["identity"] == self.identity and self.meta["n_rows"] == self.n_rows
                          and self.meta.get("reusable", True))
                # MỚI (P16 review F1): a released generation holds no shard rows; only its own
                # published final keeps it resumable, otherwise a fresh generation re-encodes.
                if resume and self.meta.get("shards_released") and (
                        current is None or current != self.meta.get("candidate_sha256")):
                    resume = False
                if resume:
                    if current != self.meta["expected_final"] and not (
                            current is not None and current == self.meta.get("candidate_sha256")):
                        raise ArtifactConflict("Output changed since checkpoint admission")
                    self.generation = generation
                    self._validate_ranges()
                else:
                    self.db.close()
                    self.db = None
            if not resume:
                if current is not None and not self.overwrite:
                    raise ArtifactConflict("Existing output requires explicit overwrite for changed lineage")
                self.generation = uuid.uuid4().hex
                self.directory = self.root / self.generation
                self.directory.mkdir()
                self.db = self._connect(self.directory / "journal.sqlite")
                self.db.executescript("CREATE TABLE meta(id INTEGER PRIMARY KEY,value TEXT NOT NULL);"
                    "CREATE TABLE ranges(start INTEGER PRIMARY KEY,stop INTEGER NOT NULL,"
                    "file TEXT UNIQUE NOT NULL,sha256 TEXT NOT NULL,schema TEXT NOT NULL);")
                self.meta = dict(version=1, generation=self.generation, identity=self.identity,
                    fingerprints=self.description, n_rows=self.n_rows, schema=None, feat_dim=None,
                    expected_final=current, attempts=0, oom_retries=0, committed_rows=0)
                self._save()
                atomic_write_json(pointer, {"generation": self.generation},
                                  expected_sha256=file_sha256(pointer) if pointer.exists() else None)
            self.meta.update(owner=self.owner.nonce, attempts=self.meta["attempts"]+1,
                             status="running", failure_class=None, committed_rows=self.committed_rows)
            self._save()
            return self
        except (sqlite3.DatabaseError, KeyError, TypeError, json.JSONDecodeError) as exc:
            self.__exit__(type(exc), exc, None)
            raise CheckpointError("Corrupt checkpoint journal") from None
        except BaseException as exc:
            self.__exit__(type(exc), exc, None)
            raise

    def _ranges(self) -> Iterator[tuple[Any, ...]]:
        assert self.db is not None
        yield from self.db.execute("SELECT start,stop,file,sha256,schema FROM ranges ORDER BY start")

    @staticmethod
    def _layout(arrays: Any) -> dict[str, Any]:
        return {key: {"dtype": value.dtype.str, "tail": list(value.shape[1:])}
                for key, value in arrays.items()}

    def _validate_ranges(self) -> None:
        if self.meta.get("shards_released"):
            # MỚI (P16 review F1): rows live only in the validated published final, which
            # __enter__ required to be byte-identical (candidate_sha256) before resuming.
            self.committed_rows = int(self.meta["committed_rows"])
            return
        next_row = 0
        for start, stop, name, digest, schema in self._ranges():
            if start != next_row or not start < stop <= self.n_rows:
                raise CheckpointError("Missing, overlapping or duplicate committed range")
            if name != Path(name).name or not name.endswith(".part"):
                raise CheckpointError("Invalid checkpoint member")
            path = _plain_path(self.directory / name)
            if not path.is_file() or file_sha256(path) != digest:
                raise CheckpointError("Missing or corrupt committed shard")
            with h5py.File(path, "r") as shard:
                if (dict(shard.attrs) != dict(start=start, stop=stop, generation=self.generation)
                        or self._layout(shard) != json.loads(schema)
                        or json.loads(schema) != self.meta["schema"]
                        or any(len(ds) != stop-start for ds in shard.values())):
                    raise CheckpointError("Committed shard schema or row identity mismatch")
            next_row = stop
        if next_row != self.meta["committed_rows"]:
            raise CheckpointError("Committed range gap disagrees with journal")
        self.committed_rows = next_row

    def commit(self, start: int, arrays: dict[str, np.ndarray]) -> None:
        """Closed data durable -> range durable, without modifying any old shard."""
        if not BASE <= arrays.keys() or arrays.keys() - BASE - OPTIONAL:
            raise ValueError("Invalid feature shard keys")
        arrays = {key: np.asarray(value) for key, value in arrays.items()}
        n = len(arrays["features"])
        stop = start+n
        if start != self.committed_rows or n < 1 or stop > self.n_rows or any(len(v) != n for v in arrays.values()):
            raise ValueError("Invalid feature committed range")
        features = arrays["features"]
        if features.ndim != 2 or features.shape[1] < 1 or features.dtype != np.dtype("f4") or not np.isfinite(features).all():
            raise ValueError("Invalid encoder feature shape/dtype or nonfinite values")
        required = {"coords": ("<i8", [2]), "x": ("<f4", []), "y": ("<f4", []), "patch_id": ("|S100", [])}
        layout = self._layout(arrays)
        if any(layout[k] != {"dtype": dtype, "tail": tail} for k, (dtype, tail) in required.items()):
            raise ValueError("Invalid metadata shape/dtype")
        if self.meta["schema"] is not None and layout != self.meta["schema"]:
            raise ValueError("Feature schema changed between ranges")
        name = uuid.uuid4().hex + ".part"
        shard = self.directory / name
        with h5py.File(shard, "x") as handle:
            handle.attrs.update(start=start, stop=stop, generation=self.generation)
            for key, value in arrays.items():
                if value.dtype.hasobject or value.ndim not in (1, 2):
                    raise ValueError("Unbounded feature shard dtype/rank")
                row_bytes = value.dtype.itemsize * max(1, int(np.prod(value.shape[1:])))
                if row_bytes > BUFFER_BYTES:
                    raise ValueError("Feature row exceeds merge buffer budget")
                handle.create_dataset(key, data=value, chunks=(min(n, max(1, BUFFER_BYTES//row_bytes)), *value.shape[1:]))
                self.point("shard_write")
            handle.flush()
            self.point("shard_flush")
        with shard.open("r+b") as stream:
            os.fsync(stream.fileno())
        with h5py.File(shard, "r") as handle:
            for key, value in arrays.items():
                step = max(1, BUFFER_BYTES // max(1, value[0].nbytes))
                for offset in range(0, n, step):
                    if not np.array_equal(handle[key][offset:offset+step], value[offset:offset+step]):
                        raise CheckpointError("Shard read-back mismatch")
        digest = file_sha256(shard)
        _sync_directory(self.directory)
        self.point("shard_durable")
        assert self.db is not None
        self.db.execute("INSERT INTO ranges VALUES(?,?,?,?,?)", (start, stop, name, digest, json.dumps(layout, sort_keys=True)))
        self.meta.update(schema=layout, feat_dim=features.shape[1], committed_rows=stop)
        self.db.execute("INSERT OR REPLACE INTO meta VALUES(1,?)", (json.dumps(self.meta, sort_keys=True),))
        self.point("checkpoint_write")
        self.db.commit()
        self.committed_rows = stop
        self.point("checkpoint_committed")

    def blocks(self) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        """Replay committed rows with a bounded aggregate buffer, in row order."""
        if self.meta.get("shards_released"):  # MỚI (P16 review F1): defensive, never replayed
            raise CheckpointError("Released generation has no shard rows")
        for start, stop, name, _, _ in self._ranges():
            with h5py.File(self.directory / name, "r") as shard:
                row_bytes = sum(ds.dtype.itemsize * max(1, int(np.prod(ds.shape[1:]))) for ds in shard.values())
                step = max(1, BUFFER_BYTES // row_bytes)
                for row in range(start, stop, step):
                    yield row, {k: ds[row-start:min(stop, row+step)-start] for k, ds in shard.items()}

    def retry(self, previous_batch: int, next_batch: int) -> None:
        """Record bounded OOM telemetry without storing exceptions or tensors."""
        self.meta.update(oom_retries=self.meta.get("oom_retries", 0)+1,
                         last_failure_class="DEVICE_OOM", previous_batch=previous_batch,
                         next_batch=next_batch, last_failure_committed_rows=self.committed_rows)
        self._save()

    def publish(self, attrs: dict[str, Any], validator: Callable[[Path], Any], *,
                compression: str | None = None, verify_source: Callable[[], None] | None = None) -> Path:
        """Merge complete ranges to ordinary H5; existing final survives failure."""
        self._validate_ranges()
        if self.committed_rows != self.n_rows:
            raise CheckpointError("Cannot publish incomplete feature ranges")
        def verify() -> None:
            if verify_source is not None:
                try:
                    verify_source()
                except Exception:
                    # An untrusted generation must not become reusable through
                    # an ABA restoration of the original source fingerprint.
                    self.meta["reusable"] = False
                    self._save()
                    raise
        expected = file_sha256(self.output) if self.output.exists() else None
        if expected is not None and expected == self.meta.get("candidate_sha256"):
            verify()
            result = validator(self.output)
            if result is False or (hasattr(result, "ok") and not result.ok):
                raise CheckpointError("Published checkpoint artifact is invalid")
            self.meta.update(status="complete", failure_class=None)
            self._save()
            self._release_published_shards()  # MỚI (P16 review F1)
            return self.output
        if expected != self.meta["expected_final"]:
            raise ArtifactConflict("Output changed during checkpoint generation")
        # SỬA (P16): P03 locking/CAS primitives with a non-discoverable candidate.
        # Same stem lets P02 validate slide identity; *.h5 consumers see finals only.
        staging = Path(tempfile.mkdtemp(prefix=".merge-", dir=self.directory))
        candidate = staging / self.output.with_suffix(".part").name
        try:
            with h5py.File(candidate, "w") as dst:
                for key, layout in self.meta["schema"].items():
                    dtype, tail = np.dtype(layout["dtype"]), tuple(layout["tail"])
                    row_bytes = dtype.itemsize * max(1, int(np.prod(tail)))
                    dst.create_dataset(key, (self.n_rows, *tail), dtype=dtype,
                        chunks=(min(self.n_rows, max(1, BUFFER_BYTES//row_bytes)), *tail), compression=compression)
                for start, block in self.blocks():
                    for key, values in block.items():
                        dst[key][start:start+len(values)] = values
                    self.point("merge_write")
                dst.attrs.update(attrs)
                dst.attrs.update(committed_rows=self.n_rows, n_patches=self.n_rows, feat_dim=self.meta["feat_dim"],
                                 checkpoint_generation=self.generation, checkpoint_identity=self.identity)
                dst.flush()
                self.point("merge_flush")
            self.point("closed")
            with candidate.open("r+b") as stream:
                os.fsync(stream.fileno())
            result = validator(candidate)
            if result is False or (hasattr(result, "ok") and not result.ok):
                raise CheckpointError("Artifact validator rejected output")
            verify()
            self.meta["candidate_sha256"] = file_sha256(candidate)
            self._save()
            self.point("validated")
            _expect_file(self.output, expected)
            os.replace(candidate, self.output)
            self.point("replaced")
            _sync_directory(self.output.parent)
        finally:
            try:
                candidate.unlink(missing_ok=True)
                staging.rmdir()
            except OSError:
                pass  # Retained private evidence cannot mask publication outcome.
        self.meta.update(status="complete", failure_class=None)
        self._save()
        self._release_published_shards()  # MỚI (P16 review F1)
        return self.output

    def _release_published_shards(self) -> None:
        """# MỚI (P16 review F1): retention after a validated publication.

        The committed ``.part`` shards of THIS generation are byte copies of rows that
        the validated final now holds (a shard copy per generation grew disk use
        linearly with every re-run). The lock owner first marks the journal released
        (durable), then deletes them, so a crash in between never leaves a journal that
        needs missing shards. Failed/uncommitted generations and other generations'
        evidence are untouched; the journal and range digests stay for audit.
        Trade-off: a final deleted later is re-encoded, no longer rebuilt from shards.
        """
        assert self.db is not None
        if self.meta.get("shards_released"):
            return
        names = [row[0] for row in self.db.execute("SELECT file FROM ranges")]
        self.meta["shards_released"] = True
        self._save()
        for name in names:
            if name == Path(name).name and name.endswith(".part"):
                try:
                    (self.directory / name).unlink(missing_ok=True)
                except OSError:
                    pass  # an unreferenced leftover is evidence, never a correctness input

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        try:
            if self.db is not None:
                if exc_type is not None:
                    try:
                        self.db.rollback()
                        # Reload the committed document; a failed transaction is not progress.
                        row = self.db.execute("SELECT value FROM meta WHERE id=1").fetchone()
                        if row is not None:
                            self.meta = json.loads(row[0])
                            self.meta.update(status="failed", failure_class=exc_type.__name__)
                            self._save()
                    except (sqlite3.Error, ValueError, TypeError):
                        pass
                self.db.close()
                self.db = None
        finally:
            self.owner.__exit__()
