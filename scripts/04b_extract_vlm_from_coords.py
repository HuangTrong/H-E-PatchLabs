"""Re-encode an existing feature .h5 with a VLM image tower, reusing its coords.

The problem this solves
-----------------------
Feature exports like::

    features  (15670, 1536)  float32     # GigaPath/UNI-style encoder
    coords    (15670, 2)     int64
    attrs: slide_id, patient_id, feat_dim, n_patches

cannot be scored with CONCH/PLIP/BiomedCLIP text prompts: those text towers are
512-d and live in their own contrastive space. A 1536-d vector has no valid dot
product with them, and feature vectors cannot be inverted back into images, so
there is no way to "convert" the file.

Re-encoding also requires verified source identity and crop geometry: coordinates
alone do not identify patch size, pyramid level, page or a parent patch image.
The result is a parallel .h5
with the SAME row order, coords and patch ids -- so every downstream artifact
(heatmaps, anomaly .npz, cluster tables) stays aligned with the original -- but in
a space where prompts mean something.

    original .h5 (1536-d, GigaPath)  --coords-->  crop from WSI  --CONCH-->  new .h5 (512-d, conch)

Patch sources
-------------
* ``--registry`` / ``--source-map``: P04 source identity before filename discovery.
* ``--wsi-dir``: exact unique source, level0 anchors and explicit/source geometry.
* ``--patch-map``: parent patch images for synthetic coordinates; no WSI fallback.

Row alignment is asserted, not assumed: the output has exactly as many rows as the
input, in the same order, or the script fails.

Usage
-----
    python scripts/04b_extract_vlm_from_coords.py \\
        --feature-dir data/features --wsi-dir data/raw/slides \\
        --output-dir data/features_conch --backbone conch

    python scripts/07c_vlm_prompt_scoring.py --feature-dir data/features_conch \\
        --score-mode hybrid --vlm-backend conch --sanity-check
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
import shutil
import sqlite3
import sys
import tempfile
import unicodedata
import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import vlm
from src.utils.gpu import empty_cache, resolve_device, run_with_oom_backoff, tune_backend
from src.utils.heatmap import DEFAULT_STRIDE
from src.utils.slide_reader import SlideReader
from src.utils.logger import get_logger
from src.utils.privacy import pseudonymize
from src.utils.artifact_transactions import OutputOwner, atomic_output, atomic_write_json, file_sha256
from src.utils.encoder_inventory import canonical_preprocess_identity, describe_preprocess
from src.utils.h5_contract import ValidationOptions, row_digest, validate_h5
from src.utils.feature_checkpoint import FeatureCheckpoint, encoder_identity, fingerprint, has_checkpoint
from src.utils.source_registry import bounded_csv, slide_key
from src.utils.config import load_config
from src.kernel import task_ledger
# MỚI: Session 1 kernel -- chỉ import, KHÔNG sửa src/kernel/.
from src.kernel.streaming import DEFAULT_CHUNK_ROWS, exact_coordinates, get_h5_shape, iter_h5_chunks

try:
    import torch
    from torch.utils.data import DataLoader, Dataset, Subset

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment,misc]
    _TORCH_AVAILABLE = False

LOGGER = get_logger("vlm_from_coords")

# SỬA (QC-02, 2026-11-10): + ".btf" (BigTIFF), so a slide stages 01/03b accept is found again here.
WSI_SUFFIXES = (".svs", ".ndpi", ".mrxs", ".scn", ".tif", ".tiff", ".btf", ".png", ".jpg", ".jpeg")
PATCH_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


# MỚI (P12): bounded identity, metadata and geometry contracts.
def _text(value: Any) -> str:
    return value.decode("utf-8", errors="strict") if isinstance(value, bytes) else str(value)


def _ids_s100(values: Sequence[Any], n_rows: int) -> np.ndarray:
    """Validate UTF-8 bytes BEFORE the fixed-width cast; preserve IDs exactly."""
    if len(values) != n_rows or np.asarray(values).ndim != 1:
        raise ValueError("patch_id must have shape (N,)")
    encoded = []
    for value in values:
        if not isinstance(value, (str, bytes, np.str_, np.bytes_)):
            raise ValueError("patch_id must be text")
        raw = _text(value).encode("utf-8", errors="strict")
        if not raw or b"\0" in raw or len(raw) > 100:
            raise ValueError("patch_id must contain 1..100 UTF-8 bytes without NUL")
        encoded.append(raw)
    return np.asarray(encoded, dtype="S100")


def _disk_db(path: str | Path) -> sqlite3.Connection:
    """Bound cache and temporary sort memory independently of input rows ("" = private temp file)."""
    db = sqlite3.connect(path)
    db.execute("PRAGMA cache_size=-2048")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA mmap_size=0")
    db.execute("PRAGMA max_page_count=524288")  # 2 GiB at SQLite's 4096-byte page size.
    return db


def infer_stride_disk(chunks: Iterable[np.ndarray], directory: Path,
                      fallback: int | None = DEFAULT_STRIDE) -> int | None:
    """Exact legacy rint/unique/sort/GCD, O(chunk) RAM and O(unique) disk.

    Finite float values use the legacy rounding rule. NaN/Inf/int64 overflow
    are invalid inputs, not values to convert silently to an int64 sentinel.
    SỬA (P12 Draft_v3): ``fallback=None`` returns None for an axis without a
    positive gap, so a crop-size caller can refuse the heatmap default.
    """
    with tempfile.TemporaryDirectory(prefix="stride-", dir=directory) as temp:
        db = _disk_db(Path(temp) / "axis.sqlite")
        try:
            db.execute("CREATE TABLE axis(value INTEGER PRIMARY KEY)")
            for chunk in chunks:
                raw = np.asarray(chunk, dtype=np.float64)
                rounded = np.rint(raw)
                if not np.isfinite(raw).all() or np.any(rounded < -(2**63)) or np.any(rounded >= 2**63):
                    raise ValueError("Invalid stride coordinates")
                db.executemany("INSERT OR IGNORE INTO axis VALUES(?)", ((int(v),) for v in rounded.flat))
                db.commit()
            previous, stride = None, 0
            for (value,) in db.execute("SELECT value FROM axis ORDER BY value"):
                if previous is not None:
                    gap = value - previous
                    # Match np.diff(int64) and its positive-gap filter exactly.
                    if gap >= 2**63:
                        gap -= 2**64
                    if gap > 0:
                        stride = math.gcd(stride, gap)
                previous = value
            return stride or (None if fallback is None else int(fallback))
        finally:
            db.close()


def _csv_match(path: Path, slide_id: str) -> dict[str, str]:
    """Bounded P04 alias/manifest lookup; ambiguity never picks the first row."""
    found = None
    for row in bounded_csv(path, 1024 * 1024):
        if slide_key(row.get("slide_id", "")) == slide_key(slide_id):
            if found is not None:
                raise ValueError("Ambiguous source mapping")
            found = row
    if found is None:
        raise FileNotFoundError("No source mapping for slide")
    return found


def resolve_source(slide_id: str, wsi_dir: str | Path | None, *, registry: Path | None = None,
                   source_map: Path | None = None, metadata: dict[str, Any] | None = None) -> tuple[Path, str]:
    """Resolve authoritative P04 identity before filename discovery; read-only registry."""
    metadata = metadata or {}
    if registry is not None:
        db = sqlite3.connect(Path(registry).resolve().as_uri() + "?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        try:
            run = db.execute("SELECT id,state FROM runs ORDER BY id DESC LIMIT 1").fetchone()
            if not run or run["state"] not in {"COMPLETE", "COMPLETE_WITH_REJECTIONS"}:
                raise ValueError("Registry membership incomplete")
            rows = db.execute("SELECT * FROM sources WHERE slide_key=? AND state='READY' AND seen_run=? LIMIT 2",
                              (slide_key(slide_id), run["id"])).fetchall()
            if len(rows) != 1:
                raise ValueError("Missing or ambiguous registry identity")
            row = rows[0]
            if metadata.get("source_id") and metadata["source_id"] != row["source_id"]:
                raise ValueError("Registry source identity mismatch")
            if metadata.get("source_generation") and metadata["source_generation"] != row["generation"]:
                raise ValueError("Registry generation mismatch")
            dependencies = 0
            path = Path(row["locator"]).resolve()
            primary_verified = False
            for dependency in db.execute("SELECT locator,proof FROM dependencies WHERE source_id=?", (row["source_id"],)):
                proof = json.loads(dependency["proof"] or "{}")
                if file_sha256(dependency["locator"]) != proof.get("sha256"):
                    raise ValueError("Registry dependency changed")
                dependencies += 1
                primary_verified |= Path(dependency["locator"]).resolve() == path
            if not dependencies or not primary_verified:
                raise ValueError("Registry has no verified primary dependency")
            if not path.is_file():
                raise FileNotFoundError("Registry source missing")
            return path, "p04-registry:" + row["generation"]
        finally:
            db.close()
    if source_map is not None:
        row = _csv_match(Path(source_map), slide_id)
        locator = row.get("source_locator") or row.get("wsi_path")
        if not locator:
            raise ValueError("Source mapping lacks locator")
        path = Path(locator).expanduser()
        if not path.is_absolute():
            path = Path(source_map).resolve().parent / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError("Mapped source missing")
        if row.get("sha256") and file_sha256(path) != row["sha256"]:
            raise ValueError("Mapped source changed")
        return path, "explicit-p04-mapping:" + file_sha256(source_map)
    if wsi_dir is None:
        raise ValueError("WSI source requires registry, source mapping or directory")
    path = find_slide(slide_id, wsi_dir)
    if path is None:
        raise FileNotFoundError("No exact source; prefix discovery requires explicit mapping")
    return path, "legacy-exact-identity"


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    """Do not truncate geometry or accept Boolean/NaN/Inf values."""
    from decimal import Decimal, InvalidOperation
    try:
        number = Decimal(str(value))
        if isinstance(value, (bool, np.bool_)) or not number.is_finite() or number != number.to_integral_value() or number < minimum or number >= 2**63:
            raise ValueError("Invalid " + name)
        return int(number)
    except InvalidOperation as exc:
        raise ValueError("Invalid " + name) from exc


def _geometry(meta: dict[str, Any], *, patch_size: int | None, level: int | None,
              page: int | None, coordinate_space: str | None, size_units: str | None) -> dict[str, Any]:
    """Require geometry evidence; explicit values must agree with saved geometry."""
    result: dict[str, Any] = {}
    for name, supplied, keys, minimum in (("patch_size", patch_size, ("patch_size",), 1),
                                         ("level", level, ("patch_level", "level"), 0),
                                         ("page", page, ("page",), 0)):
        candidates = [_integer(meta[key], name, minimum) for key in keys if key in meta]
        if supplied is not None:
            candidates.append(_integer(supplied, name, minimum))
        if not candidates or len(set(candidates)) != 1:
            raise ValueError("Missing or conflicting geometry: " + name)
        result[name] = candidates[0]
    for name, supplied, allowed in (("coordinate_space", coordinate_space, {"level0", "synthetic"}),
                                    ("patch_size_units", size_units, {"level_pixels", "level0_pixels"})):
        saved = meta.get(name)
        if supplied is not None and saved is not None and supplied != saved:
            raise ValueError("Conflicting geometry: " + name)
        value = supplied if supplied is not None else saved
        if value not in allowed:
            raise ValueError("Missing or invalid geometry: " + name)
        result[name] = value
    return result


# --------------------------------------------------------------------------- source .h5


def read_source_h5(path: str | Path) -> dict[str, Any]:
    """SỬA: bounded legacy convenience API; strict coords-only validation."""
    file = Path(path).expanduser().resolve()
    n_rows, dim = get_h5_shape(file)
    if n_rows > DEFAULT_CHUNK_ROWS:
        raise ValueError("Legacy array API is bounded; use reencode_slide for larger inputs")
    chunks = list(iter_h5_chunks(file, include_features=False))
    with h5py.File(file, "r") as handle:
        attrs = dict(handle.attrs)
    return dict(path=file, slide_id=_text(attrs.get("slide_id", file.stem)),
                patient_id=attrs.get("patient_id"), source_encoder=attrs.get("encoder"),
                source_dim=dim, n_rows=n_rows,
                coords=np.concatenate([c["coords"] for c in chunks]) if chunks else np.empty((0, 2), np.int64),
                patch_id=np.concatenate([c["patch_id"] for c in chunks]) if chunks else np.array([], dtype="U1"))


def _name_keys(text: str) -> tuple[str, str]:
    """MỚI (P12 Draft_v3): (NFC identity, platform match key); Windows keys are casefolded."""
    nfc = unicodedata.normalize("NFC", text)
    return nfc, (nfc.casefold() if os.name == "nt" else nfc)


def _same_entry(directory: Path, nfc_key: str, candidate: Path) -> bool:
    """MỚI (P12 Draft_v3): NTFS folds case with its own table, not str.casefold ('ß' != 'SS').

    A case-only match is the requested identity only when the filesystem itself
    resolves the requested name to this very file.
    """
    probe = directory / (nfc_key + candidate.suffix)
    try:
        return probe.is_file() and os.path.samefile(probe, candidate)
    except (OSError, ValueError):
        return False


def _select_exact(directory: Path, key: str, matches: Iterable[tuple[str, Path]], prefix_count: int) -> Path | None:
    """MỚI (P12 Draft_v3): one decision for find_slide and the patch-directory index.

    ``matches`` are (NFC stem, path) whose platform key equals the request.
    """
    nfc_key = _name_keys(key)[0]
    exact: Path | None = None
    folded = 0
    for stem, path in matches:
        if stem == nfc_key or _same_entry(directory, nfc_key, path):
            if exact is not None:
                raise ValueError("Ambiguous exact source identity; supply registry mapping")
            exact = path
        else:
            folded += 1
    if exact is not None and folded:
        raise ValueError("Ambiguous exact source identity; supply registry mapping")
    if exact is not None:
        return exact.resolve()
    if folded:
        raise ValueError("Case-insensitive candidates require explicit alias/provenance mapping")
    if prefix_count:
        raise ValueError("Prefix candidates require explicit alias/provenance mapping")
    return None


def find_slide(slide_id: str, wsi_dir: str | Path) -> Path | None:
    """SỬA: unique exact identity only; prefix is discovery, never source proof.

    SỬA (P12 Draft_v3): NFC equality is identity; a Windows case-only match must
    be the same filesystem entry, otherwise it needs alias/provenance mapping.
    """
    base = Path(wsi_dir).expanduser()
    if not base.exists():
        return None
    _, key = _name_keys(slide_id)
    matches: list[tuple[str, Path]] = []
    prefix_count = 0
    for candidate in base.iterdir():
        if not candidate.is_file() or candidate.suffix.lower() not in WSI_SUFFIXES:
            continue
        nfc_stem, stem = _name_keys(candidate.stem)
        if stem == key:
            matches.append((nfc_stem, candidate))
        elif stem.startswith(key) and len(stem) > len(key) and stem[len(key)] in "_- .":
            prefix_count += 1
    return _select_exact(base, slide_id, matches, prefix_count)


# --------------------------------------------------------------------------- slide readers
# SlideReader moved to src/utils/slide_reader.py so 03_extract_patches.py can
# reuse it too (streaming WSI reads instead of loading the whole slide into
# RAM). Imported below alongside the other src.utils imports.


class CoordPatchDataset(Dataset):  # type: ignore[misc]
    """Crop + preprocess patches on CPU workers, indexed exactly like the source .h5."""

    def __init__(self, slide_path: Path, coords: np.ndarray, patch_size: int, preprocess: Any, level: int = 0,
                 max_decode_bytes: int = 256 * 1024**2) -> None:
        self.slide_path = slide_path
        self.coords = coords
        self.patch_size = int(patch_size)
        self.preprocess = preprocess
        self.level = level
        self.max_decode_bytes = max_decode_bytes
        self._reader: SlideReader | None = None

    def __len__(self) -> int:
        return len(self.coords)

    def _lazy_reader(self) -> SlideReader:
        # opened per worker process, never pickled
        if self._reader is None:
            self._reader = SlideReader(self.slide_path, level=self.level, max_decode_bytes=self.max_decode_bytes)
        return self._reader

    def __getitem__(self, index: int):
        x, y = self.coords[index]
        patch = self._lazy_reader().read_patch(int(x), int(y), self.patch_size)
        return self.preprocess(patch), index

    def close(self) -> None:
        """MỚI: release the per-process reader after every bounded chunk."""
        if self._reader is not None:
            self._reader.close()
            self._reader = None


class PatchFileDataset(Dataset):  # type: ignore[misc]
    """Same contract, but reads already-extracted patch image files."""

    def __init__(self, paths: Sequence[Path], preprocess: Any, max_decode_bytes: int = 256 * 1024**2) -> None:
        self.paths = list(paths)
        self.preprocess = preprocess
        self.max_decode_bytes = max_decode_bytes

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        from PIL import Image

        with Image.open(self.paths[index]) as handle:
            if handle.width * handle.height * 12 > self.max_decode_bytes:
                raise ValueError("Parent patch exceeds decode budget")
            if getattr(handle, "n_frames", 1) != 1 or handle.mode not in {"RGB", "L"}:
                raise ValueError("Parent patch requires explicit channel/frame policy")
            image = handle.convert("RGB")
        return self.preprocess(image), index


def _blob(text: str) -> bytes:
    """MỚI (P12 Draft_v3): exact SQLite key for any Windows name, lone surrogates included."""
    return text.encode("utf-8", "surrogatepass")


class _PatchDirIndex:
    """MỚI (P12 Draft_v3): one os.scandir pass per candidate directory, indexed on disk.

    Replaces a full directory listing per patch_id (O(N^2) per slide). Lookups keep
    find_slide's per-directory decision and the two-directory ambiguity rule; the
    identity is fixed when the slide is indexed (pixels are still hashed per pass).
    """

    def __init__(self, db: sqlite3.Connection, patch_dir: str | Path, slide_id: str) -> None:
        base = Path(patch_dir).expanduser().resolve()
        if Path(slide_id).name != slide_id or slide_id in {".", ".."}:
            raise ValueError("Unsafe slide path component")
        self.db = db
        self.directories = [(number, directory) for number, directory in enumerate((base / slide_id, base))
                            if directory.exists()]
        db.execute("CREATE TABLE patch_files(dir INTEGER,key BLOB,nfc BLOB,path BLOB)")
        for number, directory in self.directories:
            with os.scandir(directory) as entries:
                db.executemany("INSERT INTO patch_files VALUES(?,?,?,?)", self._rows(number, entries))
        db.execute("CREATE INDEX patch_files_key ON patch_files(dir,key)")
        db.commit()

    @staticmethod
    def _rows(number: int, entries: Iterable[os.DirEntry]) -> Iterator[tuple[int, bytes, bytes, bytes]]:
        for entry in entries:
            name = Path(entry.name)
            try:
                if not entry.is_file() or name.suffix.lower() not in WSI_SUFFIXES:
                    continue
            except OSError:
                continue  # Path.is_file() semantics: unreadable entries are not candidates
            nfc, key = _name_keys(name.stem)
            yield number, _blob(key), _blob(nfc), _blob(entry.path)

    def resolve(self, patch_id: str) -> Path:
        if Path(patch_id).name != patch_id or patch_id in {".", ".."}:
            raise ValueError("Unsafe patch path component")
        _, key = _name_keys(patch_id)
        found: Path | None = None
        for number, directory in self.directories:
            matches = [(nfc.decode("utf-8", "surrogatepass"), Path(path.decode("utf-8", "surrogatepass")))
                       for nfc, path in self.db.execute("SELECT nfc,path FROM patch_files WHERE dir=? AND key=?",
                                                        (number, _blob(key)))]
            # Byte range [key+d, key+chr(d+1)) == stem.startswith(key + d) for an ASCII delimiter d.
            prefix_count = sum(self.db.execute(
                "SELECT count(*) FROM patch_files WHERE dir=? AND key>=? AND key<?",
                (number, _blob(key + delimiter), _blob(key + chr(ord(delimiter) + 1)))).fetchone()[0]
                for delimiter in "_- .")
            candidate = _select_exact(directory, patch_id, matches, prefix_count)
            if candidate is not None:
                if found is not None:
                    raise ValueError("Ambiguous parent patch source")
                found = candidate
        if found is None:
            raise FileNotFoundError("Parent patch source missing")
        return found


def resolve_patch_files(patch_dir: str | Path, slide_id: str, patch_ids: Sequence[str]) -> list[Path]:
    """Map patch_ids to files under ``patch_dir`` (flat or per-slide subdirectory).

    SỬA (P12 Draft_v3): one indexed scan per call instead of one listing per patch_id.
    """
    db = _disk_db("")
    try:
        index = _PatchDirIndex(db, patch_dir, slide_id)
        return [index.resolve(patch_id) for patch_id in patch_ids]
    finally:
        db.close()


# --------------------------------------------------------------------------- encoding


def encode_dataset(
    dataset: Any,
    encoder: "vlm.VLMEncoder",
    batch_size: int = 64,
    num_workers: int = 0,
    *, on_batch: Callable[[int, np.ndarray], None] | None = None,
    on_retry: Callable[[int, int], None] | None = None,
) -> np.ndarray | None:
    """Encode a dataset that yields (pixel_values, index); output rows follow index."""
    n_rows = len(dataset)
    if n_rows == 0:
        raise ValueError("Nothing to encode")
    device = encoder.device
    # SỬA (P16): keep only the uncommitted suffix on retry; production streams
    # each batch to the journal instead of buffering/re-encoding a whole chunk.
    outputs = np.zeros((n_rows, encoder.embedding_dim), dtype=np.float32) if on_batch is None else None
    written = 0

    def _run(current_batch: int) -> np.ndarray | None:
        nonlocal written
        loader = DataLoader(
            Subset(dataset, range(written, n_rows)),
            batch_size=current_batch,
            shuffle=False,
            num_workers=max(0, int(num_workers)),
            pin_memory=device.type == "cuda",
            persistent_workers=False,
            **({"prefetch_factor": 1} if num_workers > 0 else {}),
        )
        iterator = pixel_values = encoded = indices = index_array = None
        try:
            iterator = iter(loader)
            for pixel_values, indices in iterator:
                index_array = indices.numpy()
                if not np.array_equal(index_array, np.arange(written, written+len(index_array))) or written+len(index_array) > n_rows:
                    raise ValueError("Invalid or repeated encoder row indices")
                encoded = np.asarray(encoder.encode_image_batch(pixel_values), dtype=np.float32)
                if encoded.shape != (len(index_array), encoder.embedding_dim) or not np.isfinite(encoded).all():
                    raise ValueError("Invalid encoder shape or nonfinite values")
                if on_batch is None:
                    outputs[index_array] = encoded
                else:
                    on_batch(written, encoded)
                written += len(index_array)
                pixel_values = encoded = indices = index_array = None
        finally:
            if hasattr(iterator, "_shutdown_workers"):
                iterator._shutdown_workers()
            iterator = pixel_values = encoded = indices = index_array = loader = None
            if hasattr(dataset, "close"):
                dataset.close()
        if written != n_rows:
            raise RuntimeError("Rows were never encoded; refusing to write a misaligned file")
        return outputs

    return run_with_oom_backoff(_run, batch_size, label="--batch-size", on_retry=on_retry)


def write_reencoded_h5(
    output_path: str | Path, source: dict[str, Any], features: np.ndarray,
    encoder_id: str, patch_size: int, patch_source: str,
) -> Path:
    """SỬA: legacy arrays keep values; IDs migrate to S100 with atomic ownership."""
    n_rows = int(source["n_rows"])
    features = np.asarray(features, dtype=np.float32)
    coords = exact_coordinates(source["coords"])
    ids = _ids_s100(source["patch_id"], n_rows)
    if features.ndim != 2 or features.shape[0] != n_rows or coords.shape != (n_rows, 2) or not np.isfinite(features).all():
        raise ValueError("Invalid row alignment or nonfinite features")
    xy = coords.astype(np.float32)
    if any(int(a) != int(b) for a, b in zip(coords.flat, xy.flat)):
        raise ValueError("Coordinates not exactly representable as float32")
    path = Path(output_path).expanduser().resolve()
    _distinct_output(Path(source["path"]).resolve(), path)
    with atomic_output(path, validate_h5) as temp:
        with h5py.File(temp, "w") as handle:
            for name, values in (("features", features), ("coords", coords), ("x", xy[:, 0]), ("y", xy[:, 1]), ("patch_id", ids)):
                handle.create_dataset(name, data=values, chunks=True, compression="gzip")
            handle.attrs.update(slide_id=source["slide_id"], encoder=encoder_id,
                                feat_dim=features.shape[1], n_patches=n_rows, patch_size=patch_size,
                                patch_source=patch_source, source_file=str(source["path"]),
                                source_encoder=source.get("source_encoder") or "unknown", source_feat_dim=source["source_dim"],
                                generation=uuid.uuid4().hex)
            if source.get("patient_id"):
                handle.attrs["patient_id"] = source["patient_id"]
    return path


def _read_source_attrs(source_file: Path) -> dict[str, Any]:
    """SỬA: read scalar geometry and identity metadata, never old feature values."""
    with h5py.File(source_file, "r") as handle:
        raw = {key: _text(value) if isinstance(value, bytes) else value for key, value in handle.attrs.items()}
        raw["patch_id_origin"] = "source-dataset" if "patch_id" in handle else "legacy-row-index"
        if "coords" in handle:
            for key, value in handle["coords"].attrs.items():
                if key in {"patch_level", "patch_size"}:
                    if key in raw and raw[key] != value:
                        raise ValueError("Conflicting dataset geometry")
                    raw[key] = value
        if any(key in handle for key in ("row_page", "row_level", "row_size")):
            raw["mixed_geometry"] = True
    raw.setdefault("slide_id", source_file.stem)
    return raw


def _distinct_output(source: Path, target: Path) -> None:
    """Never overwrite the generic feature generation, including hardlink aliases."""
    if source == target or (source.exists() and target.exists() and os.path.samefile(source, target)):
        raise ValueError("VLM output must be a separate feature generation")


def _encoder_metadata(encoder: Any) -> dict[str, Any]:
    """Record actual P10 preprocessing and contrastive policy, without relabeling MIL."""
    if getattr(encoder, "output_normalization", None) != "l2":
        raise ValueError("VLM scoring requires a contrastive encoder; MIL is not convertible")
    description = describe_preprocess(encoder.preprocess)
    serialized = json.dumps(description, sort_keys=True, separators=(",", ":"), default=str)
    # SỬA (P10-I2): preprocess_sha256 is the canonical P16 identity (stable across
    # job processes, == FEATURE_PROFILE preprocess_sha256); preprocess_json stays a
    # diagnostic description and is no longer the hashed identity.
    result = dict(encoder=f"{encoder.provenance}:contrastive", encoder_space="contrastive",
                  normalization="l2", preprocess_json=serialized,
                  preprocess_sha256=canonical_preprocess_identity(encoder.preprocess)["sha256"],
                  dtype_policy="fp16_cuda" if getattr(encoder, "fp16", False) else "fp32",
                  encoder_provenance_status="checkpoint-unresolved")
    model_id = getattr(encoder, "model_id", None)
    if model_id and Path(model_id).expanduser().is_file():
        result.update(checkpoint_sha256=file_sha256(Path(model_id).expanduser()), encoder_provenance_status="local-checkpoint")
    # Unresolved hub checkpoint is disclosed; it cannot authorize cached resume.
    return result


# MỚI (P12 Draft_v3): static channel-policy fields; computed windows are data-derived state.
_POLICY_REPORT_KEYS = ("plane_kind", "plane_reason", "explicit_page", "rgb_conversion", "unresolved_reason")
_POLICY_FIELDS = ("policy_id", "version", "composition", "color_source", "colors", "window_mode",
                  "percentiles", "sample_pixels")


def _class_sources(cls: type) -> list[list[str | None]]:
    """MỚI (P12 Draft_v3): qualified name + defining-file SHA-256 for every class in the MRO."""
    result: list[list[str | None]] = []
    for klass in cls.__mro__:
        if klass is object:
            continue
        try:
            source = inspect.getsourcefile(klass)
        except (OSError, TypeError):
            source = None
        digest = file_sha256(source) if source and Path(source).is_file() else None
        result.append([f"{klass.__module__}.{klass.__qualname__}", digest])
    return result


def _pixel_decoder_identity(reader: Any | None) -> dict[str, Any]:
    """MỚI (P12 Draft_v3): what turns stored bytes into encoder pixels; no paths or IDs.

    P16 ``encoder_identity`` already holds 04b itself, preprocess and Pillow/numpy/torch.
    The WSI reader implementation, backend, codec versions and the resolved channel
    policy are added so a resume never mixes rows decoded by different readers.
    """
    from PIL import features
    identity: dict[str, Any] = {"pil_codecs": {name: features.version(name) for name in ("jpg", "zlib", "libtiff")}}
    if reader is None:  # parent-patch route: PIL decode inside this file
        return identity
    report_fn = getattr(reader, "capability_report", None)
    report = report_fn() if callable(report_fn) else {}
    policy = report.get("channel_policy") or {}
    resolved = policy.get("policy") or None
    identity.update(reader=_class_sources(type(reader)), backend=getattr(reader, "backend", None),
                    capabilities=report.get("capabilities"),
                    channel_policy={**{key: policy.get(key) for key in _POLICY_REPORT_KEYS},
                                    "policy": None if resolved is None else {key: resolved.get(key) for key in _POLICY_FIELDS}})
    return identity


def _patch_index(db: sqlite3.Connection, mapping: Path, slide_id: str) -> None:
    """Index parent patch mapping on disk in one pass; no synthetic WSI crops."""
    db.execute("CREATE TABLE patches(id TEXT PRIMARY KEY,path TEXT,x INTEGER,y INTEGER)")
    for row in bounded_csv(mapping, 1024 * 1024):
        if row.get("slide_id") != slide_id:
            continue
        pid = _text(_ids_s100([row.get("patch_id")], 1)[0])
        if not row.get("path"):
            raise ValueError("Parent patch mapping lacks path")
        locator = Path(row["path"]).expanduser()
        if not locator.is_absolute():
            locator = mapping.resolve().parent / locator
        try:
            db.execute("INSERT INTO patches VALUES(?,?,?,?)", (pid, str(locator.resolve()),
                        _integer(row.get("x"), "x"), _integer(row.get("y"), "y")))
        except sqlite3.IntegrityError as exc:
            raise ValueError("Duplicate parent patch identity") from exc
    db.commit()


def _work_directory(output_file: Path, stack: ExitStack) -> Path:
    """MỚI (P12 Draft_v3): lock-owned scratch, one per output instead of one per crash.

    P03 OutputOwner is released by the OS when its process dies (PID is never
    proof), so scratch found while holding the lock is provably orphaned and is
    reclaimed. A live owner raises ArtifactConflict and nothing of it is touched.
    The lock anchor persists, like every P03 lock file.
    """
    stack.enter_context(OutputOwner(output_file.with_name(f".{output_file.name}.04b-work.lock")))
    work = output_file.parent / (".04b-work-" + hashlib.sha256(output_file.name.encode("utf-8")).hexdigest()[:24])
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(exist_ok=True)
    stack.callback(shutil.rmtree, work, True)
    return Path(tempfile.mkdtemp(prefix="run-", dir=work))


def reencode_slide(
    source_path: str | Path, output_path: str | Path, encoder: "vlm.VLMEncoder",
    wsi_dir: str | Path | None = None, patch_dir: str | Path | None = None,
    patch_size: int | None = None, level: int | None = None,
    batch_size: int = 64, num_workers: int = 0, overwrite: bool = False,
    chunk_rows: int = DEFAULT_CHUNK_ROWS, *, page: int | None = None,
    coordinate_space: str | None = None, patch_size_units: str | None = None,
    registry: str | Path | None = None, source_map: str | Path | None = None,
    patch_map: str | Path | None = None, legacy_infer_patch_size: bool = False,
    decode_budget_mb: int = 256,
) -> dict[str, Any]:
    """SỬA (P12): exact source pixels, row identities and independent VLM generation.

    All source passes are coords-only; output rows are committed in source order.
    Existing files require explicit CAS overwrite, never existence-only resume.
    Crop anchors are level0, while crop dimensions are in the selected level.
    """
    source_file, output_file = Path(source_path).resolve(), Path(output_path).resolve()
    _distinct_output(source_file, output_file)
    if output_file.exists() and not overwrite and not has_checkpoint(output_file):
        raise ValueError("Existing output requires explicit overwrite; resume lineage not certified")
    if min(chunk_rows, batch_size, decode_budget_mb) < 1 or num_workers < 0:
        raise ValueError("Invalid resource/loader limits")
    n_rows, source_dim = get_h5_shape(source_file)
    if not n_rows:
        raise ValueError("NO_PATCHES: source has zero rows")
    meta = _read_source_attrs(source_file)
    slide_id = _text(meta["slide_id"])
    source_hash = file_sha256(source_file)
    encoder_meta = _encoder_metadata(encoder)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    patch_route = patch_dir is not None or patch_map is not None
    space = coordinate_space or meta.get("coordinate_space")
    if coordinate_space and meta.get("coordinate_space") and coordinate_space != meta["coordinate_space"]:
        raise ValueError("Conflicting coordinate space")
    if space not in {"level0", "synthetic"}:
        raise ValueError("Explicit coordinate space required")
    if not patch_route and space != "level0":
        raise ValueError("Synthetic coordinates require parent patch mapping")
    if patch_route and space == "synthetic" and patch_map is None:
        raise ValueError("Synthetic coordinates require parent patch mapping")
    if patch_route and any(value is not None for value in (patch_size, level, page, patch_size_units)):
        raise ValueError("Patch-file route reads mapped pixels; WSI crop overrides are invalid")

    with ExitStack() as stack:
        work = _work_directory(output_file, stack)  # SỬA (P12 Draft_v3): reclaimable after a hard kill
        db = _disk_db(work / "rows.sqlite")
        stack.callback(db.close)
        db.execute("CREATE TABLE ids(value BLOB PRIMARY KEY)")
        db.execute("CREATE TABLE images(path TEXT PRIMARY KEY,sha256 TEXT)")
        mapping_hash = file_sha256(patch_map) if patch_map is not None else None
        source_mapping_hash = file_sha256(source_map) if source_map is not None else None
        if patch_map is not None:
            _patch_index(db, Path(patch_map), slide_id)
            if file_sha256(patch_map) != mapping_hash:
                raise ValueError("Parent patch mapping changed while indexing")
        # MỚI (P12 Draft_v3): legacy --patch-dir lookups use one on-disk index per slide.
        patch_files = _PatchDirIndex(db, patch_dir, slide_id) if patch_route and patch_map is None else None
        inferred = False
        legacy_strides: list[int] | None = None
        if not patch_route and patch_size is None and "patch_size" not in meta and legacy_infer_patch_size:
            strides = []
            for axis in (0, 1):
                chunks = (c["coords"][:, axis] for c in iter_h5_chunks(source_file, chunk_rows=chunk_rows, include_features=False))
                strides.append(infer_stride_disk(chunks, work, fallback=None))
            # SỬA (P12 Draft_v3): DEFAULT_STRIDE is a heatmap default, not an inferred crop size.
            if any(stride is None for stride in strides):
                raise ValueError("Legacy stride inference found no coordinate gap on an axis; explicit geometry required")
            legacy_strides = [int(stride) for stride in strides]
            patch_size = max(legacy_strides)
            inferred = True
        if not patch_route:
            if meta.get("mixed_geometry"):
                raise ValueError("Mixed WSI geometry requires per-row geometry support; scalar crop is unsafe")
            geometry = _geometry(meta, patch_size=patch_size, level=level, page=page,
                                 coordinate_space=coordinate_space, size_units=patch_size_units)
            if geometry["page"] != 0:
                raise ValueError("Reader does not support page selection; nonzero page rejected")
            slide_path, resolution = resolve_source(slide_id, wsi_dir,
                registry=Path(registry) if registry else None, source_map=Path(source_map) if source_map else None, metadata=meta)
            image_hash = file_sha256(slide_path)
            db.execute("INSERT INTO images VALUES(?,?)", (str(slide_path), image_hash))
            with SlideReader(slide_path, level=0) as reader0:
                width0, height0 = reader0.width, reader0.height
            with SlideReader(slide_path, level=geometry["level"]) as reader:
                downsamples = reader.level_downsamples
                if geometry["level"] >= len(downsamples):
                    raise ValueError("Invalid pyramid level")
                downsample = float(downsamples[geometry["level"]])
                backend = reader.backend
                decoder = _pixel_decoder_identity(reader)  # MỚI (P12 Draft_v3)
            if not math.isfinite(downsample) or downsample < 1:
                raise ValueError("Invalid level downsample")
            size_level = float(geometry["patch_size"])
            if geometry["patch_size_units"] == "level0_pixels":
                size_level /= downsample
            if not size_level.is_integer() or size_level < 1:
                raise ValueError("Source footprint is not an exact integer crop at selected level")
            size_level = int(size_level)
            footprint = size_level * downsample
            effective = min(chunk_rows, batch_size * 4, max(1, decode_budget_mb * 1024**2 // max(1, size_level**2 * 12)))
            patch_source = "wsi:" + pseudonymize(slide_path) + ":" + backend
        else:
            effective = min(chunk_rows, batch_size * 4)
            resolution = "parent-patch-map" if patch_map else "legacy-exact-patch-id"
            patch_source = resolution
            geometry, image_hash = {}, ""
            decoder = _pixel_decoder_identity(None)  # MỚI (P12 Draft_v3)

        if encoder.embedding_dim < 1:
            raise ValueError("Invalid encoder dimension")
        # Bound the complete output buffer held by encode_dataset, including copies.
        feature_rows = (16 * 1024**2) // (int(encoder.embedding_dim) * 4 * 3 + 1024)
        if feature_rows < 1:
            raise ValueError("One feature row exceeds buffer budget")
        effective = min(effective, feature_rows)

        # SỬA (P16): preflight also fingerprints EVERY image dependency, including
        # committed rows, so changing an already encoded pixel invalidates reuse.
        for chunk in iter_h5_chunks(source_file, chunk_rows=effective, include_features=False):
            ids = _ids_s100(chunk["patch_id"], chunk["stop"] - chunk["start"])
            try:
                db.executemany("INSERT INTO ids VALUES(?)", ((bytes(value),) for value in ids))
            except sqlite3.IntegrityError as exc:
                raise ValueError("Duplicate patch identities") from exc
            if not patch_route:
                if any(int(x) + footprint > width0 or int(y) + footprint > height0 for x, y in chunk["coords"]):
                    raise ValueError("Crop footprint exceeds level0 source bounds")
            else:
                for pid, (x, y) in zip(chunk["patch_id"], chunk["coords"]):
                    if patch_map:
                        row = db.execute("SELECT path,x,y FROM patches WHERE id=?", (str(pid),)).fetchone()
                        if row is None or (row[1], row[2]) != (int(x), int(y)):
                            raise ValueError("Missing or misaligned parent patch mapping")
                        file = Path(row[0])
                    else:
                        file = patch_files.resolve(str(pid))  # SỬA (P12 Draft_v3)
                    if db.execute("SELECT 1 FROM images WHERE path=?", (str(file),)).fetchone() is None:
                        db.execute("INSERT INTO images VALUES(?,?)", (str(file), file_sha256(file)))
        db.commit()
        image_set = hashlib.sha256()
        for locator, digest in db.execute("SELECT path,sha256 FROM images ORDER BY path"):
            image_set.update(fingerprint([locator, digest]).encode())
        identity = dict(source_h5_sha256=source_hash, images_sha256=image_set.hexdigest(),
            mapping_sha256=mapping_hash, source_mapping_sha256=source_mapping_hash,
            geometry_sha256=fingerprint([geometry, space, resolution, inferred]),
            pixel_decoder_sha256=fingerprint(decoder),  # MỚI (P12 Draft_v3): no mixed-decoder resume
            **encoder_identity(encoder, encoder.preprocess, dict(stage="04b", metadata={
                key: value for key, value in encoder_meta.items() if key not in {"preprocess_json", "preprocess_sha256"}},
                device=str(encoder.device), implementation=file_sha256(__file__))))
        options = ValidationOptions(chunk_rows=min(effective, 1024), temp_dir=work)
        with FeatureCheckpoint(output_file, identity, n_rows, overwrite=overwrite) as progress:
            generation = progress.generation
            ordered = hashlib.sha256()
            active_batch = batch_size
            def on_retry(previous_batch: int, next_batch: int) -> None:
                nonlocal active_batch
                active_batch = next_batch
                progress.retry(previous_batch, next_batch)
            for _, block in progress.blocks():
                for digest in block["row_sha256"]:
                    ordered.update(bytes.fromhex(_text(digest)))
            for chunk in iter_h5_chunks(source_file, chunk_rows=effective, include_features=False,
                                        start_row=progress.committed_rows):
                start, stop = chunk["start"], chunk["stop"]
                ids = _ids_s100(chunk["patch_id"], stop-start)
                if patch_route:
                    files, hashes, sizes = [], [], []
                    for pid, (x, y) in zip(chunk["patch_id"], chunk["coords"]):
                        if patch_map:
                            row = db.execute("SELECT path,x,y FROM patches WHERE id=?", (str(pid),)).fetchone()
                            if row is None or (row[1], row[2]) != (int(x), int(y)):
                                raise ValueError("Missing or misaligned parent patch mapping")
                            file = Path(row[0])
                        else:
                            file = patch_files.resolve(str(pid))  # SỬA (P12 Draft_v3)
                        if not file.is_file():
                            raise FileNotFoundError("Parent patch missing")
                        digest = file_sha256(file)
                        previous = db.execute("SELECT sha256 FROM images WHERE path=?", (str(file),)).fetchone()
                        if previous and previous[0] != digest:
                            raise ValueError("Parent patch changed during encoding")
                        db.execute("INSERT OR IGNORE INTO images VALUES(?,?)", (str(file), digest))
                        from PIL import Image
                        with Image.open(file) as image:
                            sizes.append(image.size)
                        files.append(file)
                        hashes.append(digest)
                    dataset: Any = PatchFileDataset(files, encoder.preprocess, decode_budget_mb * 1024**2)
                    levels = np.zeros(stop-start, np.int64)
                    pages = np.zeros(stop-start, np.int64)
                else:
                    dataset = CoordPatchDataset(slide_path, chunk["coords"], size_level, encoder.preprocess,
                                                geometry["level"], decode_budget_mb * 1024**2)
                    hashes = [image_hash] * (stop-start)
                    sizes = [(size_level, size_level)] * (stop-start)
                    levels = np.full(stop-start, geometry["level"], np.int64)
                    pages = np.full(stop-start, geometry["page"], np.int64)
                def commit_batch(offset: int, embeddings: np.ndarray) -> None:
                    end = offset+len(embeddings)
                    digests = []
                    for local, feature in enumerate(embeddings, offset):
                        x, y = chunk["coords"][local]
                        digest = row_digest(feature, row=start+local, generation=generation, source=hashes[local],
                            page=int(pages[local]), level=int(levels[local]), x=int(x), y=int(y), size=sizes[local],
                            patch_id=_text(ids[local]))
                        digests.append(digest)
                    progress.commit(start+offset, dict(features=embeddings, coords=chunk["coords"][offset:end],
                        x=chunk["x"][offset:end], y=chunk["y"][offset:end], patch_id=ids[offset:end],
                        row_source=np.asarray(hashes[offset:end], dtype="S64"), row_size=np.asarray(sizes[offset:end], dtype="i8"),
                        row_page=pages[offset:end], row_level=levels[offset:end], row_sha256=np.asarray(digests, dtype="S64")))
                    for digest in digests:
                        ordered.update(bytes.fromhex(digest))
                encode_dataset(dataset, encoder, batch_size=active_batch, num_workers=num_workers,
                               on_batch=commit_batch, on_retry=on_retry)
                db.commit()
            attrs = dict(slide_id=slide_id, **encoder_meta,
                source_file=str(source_file), source_h5_sha256=source_hash, patch_id_origin=meta["patch_id_origin"],
                source_encoder=_text(meta.get("encoder", "unknown")), source_feat_dim=source_dim,
                generation=generation, h5_contract_version=1, row_digest_version=1,
                ordered_rows_sha256=ordered.hexdigest(), coordinate_space=space,
                source_role="prepped" if patch_route else "wsi", patch_source=patch_source,
                geometry_policy="explicit-legacy-stride-infer" if inferred else "validated-source-or-explicit",
                source_resolution=resolution, patch_size_units="native_image_pixels" if patch_route else "level_pixels")
            if not patch_route:
                attrs.update(patch_size=size_level, level=geometry["level"], patch_level=geometry["level"], page=0,
                             level_downsample=downsample, patch_footprint_level0=footprint, source_fingerprint=image_hash)
            if mapping_hash:
                attrs["parent_mapping_sha256"] = mapping_hash
            if legacy_strides is not None:  # MỚI (P12 Draft_v3): per-axis legacy provenance
                attrs["legacy_stride_xy"] = np.asarray(legacy_strides, dtype=np.int64)
            for key in ("patient_id", "domain"):
                if key in meta:
                    attrs[key] = meta[key]
            def verify_source() -> None:
                if file_sha256(source_file) != source_hash:
                    raise ValueError("Source H5 changed during re-encoding")
                if patch_map and file_sha256(patch_map) != mapping_hash:
                    raise ValueError("Parent patch mapping changed during re-encoding")
                if source_map and file_sha256(source_map) != source_mapping_hash:
                    raise ValueError("Source mapping changed during re-encoding")
                if registry and not patch_route:
                    resolved_again, proof_again = resolve_source(slide_id, wsi_dir, registry=Path(registry), metadata=meta)
                    if resolved_again != slide_path or proof_again != resolution:
                        raise ValueError("Registry source generation changed during re-encoding")
                for locator, digest in db.execute("SELECT path,sha256 FROM images"):
                    if file_sha256(locator) != digest:
                        raise ValueError("Pixel source changed during re-encoding")
            progress.publish(attrs, lambda candidate: validate_h5(candidate, options=options),
                             compression="gzip", verify_source=verify_source)
            out_dim = progress.meta["feat_dim"]
        return dict(slide_id=slide_id, n_patches=n_rows, source_dim=source_dim, new_dim=out_dim,
                    patch_size=None if patch_route else size_level, patch_source=patch_source,
                    encoder=encoder_meta["encoder"], generation=generation)


# --------------------------------------------------------------------------- CLI


# MỚI (P15): one common registry selector; legacy defaults remain available.
from src.kernel.job_selector import parse_stage_args, selected_job, selected_manifest_row, SelectorError

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-encode existing feature .h5 files with a VLM image tower, reusing their coords"
    )
    parser.add_argument("--feature-dir", default="data/features", help="Folder of source .h5 files (any encoder/dim)")
    parser.add_argument("--output-dir", default="data/features_conch", help="Where to write the re-encoded .h5 files")
    parser.add_argument("--wsi-dir", default="data/raw/slides", help="Slide images to crop from")
    parser.add_argument("--patch-dir", default=None, help="Use existing patch images (matched by patch_id) instead of a WSI")
    parser.add_argument("--backbone", choices=["conch", "plip", "biomedclip", "auto"], default="conch",
                        help="VLM image tower (default conch, since its text tower does the prompt scoring)")
    parser.add_argument("--model-id", default=None, help="Checkpoint override (hf_hub:MahmoodLab/conch or a local pytorch_model.bin)")
    parser.add_argument("--patch-size", type=int, default=None, help="Crop size, with explicit/source units")
    parser.add_argument("--level", type=int, default=None, help="Pyramid level (must agree with source geometry)")
    parser.add_argument("--page", type=int, default=None, help="Source page (reader currently supports page 0)")
    parser.add_argument("--coordinate-space", choices=["level0", "synthetic"])
    parser.add_argument("--patch-size-units", choices=["level_pixels", "level0_pixels"])
    parser.add_argument("--registry", help="Read-only P04 registry SQLite")
    parser.add_argument("--source-map", help="P04 aliases/manifest CSV")
    parser.add_argument("--patch-map", help="Parent patch CSV: slide_id,patch_id,path,x,y")
    parser.add_argument("--legacy-infer-patch-size", action="store_true", help="Explicit legacy stride-as-size policy; recorded in output")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Compute device")
    parser.add_argument("--batch-size", type=int, default=64, help="Patches per forward pass (halved on CUDA OOM)")
    parser.add_argument("--num-workers", type=int, default=0, help="Bounded DataLoader workers for cropping/decoding")
    parser.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS,
                        help="Row-chunk size for streaming source read + streaming .h5 write "
                             "(bounds RAM regardless of slide size; default: %(default)s)")
    parser.add_argument("--no-fp16", dest="fp16", action="store_false", help="Disable fp16 inference on CUDA")
    parser.add_argument("--slide-limit", type=int, default=None, help="Process at most this many slides")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")
    parser.add_argument("--config", help="Optional project YAML, reencode section")
    parser.add_argument("--ram-budget-gb", type=float, default=8)
    parser.add_argument("--vram-budget-gb", type=float, default=None)
    parser.add_argument("--decode-budget-mb", type=int, default=256)
    parser.add_argument("--job-timeout-seconds", type=float, default=3600)
    parser.add_argument("--child-source", help=argparse.SUPPRESS)
    parser.add_argument("--child-output", help=argparse.SUPPRESS)
    parser.add_argument("--child-result", help=argparse.SUPPRESS)
    parser.set_defaults(fp16=True)
    known, _ = parser.parse_known_args()
    if known.config:
        settings = load_config(known.config).get("reencode", {})
        allowed = {action.dest for action in parser._actions} - {"child_source", "child_output", "child_result", "config", "help"}
        if not isinstance(settings, dict) or set(settings) - allowed:
            raise ValueError("Invalid reencode configuration keys")
        parser.set_defaults(**settings)
    return parse_stage_args(parser, '04b')


# MỚI: reuse P11's tested process supervisor; no mutation of the stage 04 code.
def _supervise(command: list[str], *, rss_limit: int, timeout: float) -> dict[str, Any]:
    from src.kernel.process_supervisor import supervise
    result = supervise(command, rss_limit=rss_limit, timeout=timeout)
    result.pop("stdout_tail", None)
    result.pop("stderr_tail", None)
    return result


def _discover_sources(root: Path, db: sqlite3.Connection) -> Iterator[Path]:
    """Disk frontier and ordered task catalog; no million-file Python list."""
    db.executescript("CREATE TABLE dirs(seq INTEGER PRIMARY KEY,path TEXT); CREATE TABLE tasks(path TEXT PRIMARY KEY);")
    db.execute("INSERT INTO dirs(path) VALUES(?)", (str(root),))
    seq = 0
    while True:
        row = db.execute("SELECT seq,path FROM dirs WHERE seq>? ORDER BY seq LIMIT 1", (seq,)).fetchone()
        if row is None:
            break
        seq = row[0]
        with os.scandir(row[1]) as entries:
            for entry in entries:
                if entry.is_symlink():
                    raise ValueError("Linked source discovery is not supported")
                if entry.is_dir(follow_symlinks=False):
                    # MỚI (P16): progress is an internal journal, not a source slide.
                    if entry.name.startswith(".feature-progress-"):
                        continue
                    db.execute("INSERT INTO dirs(path) VALUES(?)", (entry.path,))
                elif entry.is_file() and Path(entry.name).suffix.lower() == ".h5":
                    db.execute("INSERT INTO tasks VALUES(?)", (entry.path,))
        db.commit()
    # SỬA (P22): downstream 07/08 use stems as output/join identities. Reject
    # ambiguous basenames for the whole selection before admitting any slide.
    from src.utils.feature_source import assert_unique_basenames
    assert_unique_basenames((Path(row[0]) for row in db.execute("SELECT path FROM tasks")), db)
    for (path,) in db.execute("SELECT path FROM tasks ORDER BY path"):
        yield Path(path)


def _child_command(args: argparse.Namespace, source: Path, output: Path, result: Path) -> list[str]:
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--child-source", str(source),
               "--child-output", str(output), "--child-result", str(result)]
    for key in ("backbone", "model_id", "device", "batch_size", "num_workers", "chunk_rows", "wsi_dir",
                "patch_dir", "patch_size", "level", "page", "coordinate_space", "patch_size_units", "registry",
                "source_map", "patch_map", "decode_budget_mb", "vram_budget_gb"):
        value = getattr(args, key, None)
        if value is not None:
            command += ["--" + key.replace("_", "-"), str(value)]
    for key in ("overwrite", "legacy_infer_patch_size"):
        if getattr(args, key, False):
            command += ["--" + key.replace("_", "-")]
    if not args.fp16:
        command.append("--no-fp16")
    return command


def run_cohort(args: argparse.Namespace) -> tuple[int, int]:
    """One fresh process per slide; single admission slot is explicit backpressure."""
    root, output = Path(args.feature_dir).resolve(), Path(args.output_dir).resolve()
    if root == output or root in output.parents or output in root.parents:
        raise ValueError("Source and output trees must be disjoint")
    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=".04b-run-", dir=output))
    ledger = run / "task_ledger.jsonl"
    succeeded = failed = 0
    db = _disk_db(run / "catalog.sqlite")
    try:
        for number, source in enumerate(_discover_sources(root, db)):
            if args.slide_limit is not None and number >= args.slide_limit:
                break
            alias = pseudonymize(source)
            target = output / source.relative_to(root)
            task_ledger.record(alias, "PENDING", ledger, stage="04b")
            task_ledger.record(alias, "RUNNING", ledger, stage="04b")
            try:
                result_file = run / "child-result.json"
                result_file.unlink(missing_ok=True)  # Only this sequential run owns it.
                outcome = _supervise(_child_command(args, source, target, result_file),
                                     rss_limit=int(args.ram_budget_gb*1024**3), timeout=args.job_timeout_seconds)
                if result_file.exists() and result_file.stat().st_size <= 4096:
                    report = json.loads(result_file.read_text(encoding="utf-8"))
                    outcome["inference_pid"] = report["pid"]
                    outcome["reason"] = report["reason"]
                    if report["status"] != "DONE" and not outcome["error"]:
                        outcome["error"] = "CHILD_REPORTED_FAILURE"
                elif not outcome["error"]:
                    outcome["error"] = "CHILD_RESULT_MISSING"
                if outcome["error"]:
                    failed += 1
                    task_ledger.record(alias, "FAILED", ledger, stage="04b", **outcome)
                else:
                    succeeded += 1
                    task_ledger.record(alias, "DONE", ledger, stage="04b", **outcome)
            except Exception as exc:
                failed += 1
                task_ledger.record(alias, "FAILED", ledger, stage="04b", error=type(exc).__name__)
    finally:
        db.close()
    atomic_write_json(run / "summary.json", dict(succeeded=succeeded, failed=failed, status="FAILED" if failed or not succeeded else "DONE"))
    return succeeded, failed


def _run_slide(args: argparse.Namespace) -> None:
    """Child loads one contrastive model and processes exactly one source H5."""
    device = resolve_device(args.device)
    if device.type == "cuda" and args.vram_budget_gb is not None:
        total = torch.cuda.get_device_properties(device).total_memory
        # SỬA (P15): allocator API requires an explicit CUDA ordinal.
        ordinal = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(min(1., args.vram_budget_gb*1024**3/total), ordinal)
    tune_backend()
    encoder = vlm.load_vlm(args.backbone, model_id=args.model_id, device=device, fp16=args.fp16,
                           **({"embedding_space": "contrastive"} if args.backbone in {"conch", "auto"} else {}))
    reencode_slide(args.child_source, args.child_output, encoder,
        **{key: getattr(args, key) for key in ("wsi_dir", "patch_dir", "patch_size", "level", "batch_size", "num_workers",
            "overwrite", "chunk_rows", "page", "coordinate_space", "patch_size_units", "registry", "source_map",
            "patch_map", "legacy_infer_patch_size", "decode_budget_mb")})


def _failure_code(exc: Exception) -> str:
    """MỚI: actionable categories without emitting raw source/reader exceptions."""
    message = str(exc).casefold()
    for token, code in (("ambiguous", "AMBIGUOUS_SOURCE"), ("candidates require", "ALIAS_PROOF_REQUIRED"),
                        ("geometry", "INVALID_GEOMETRY"), ("coordinate", "INVALID_COORDINATES"),
                        ("patch_id", "INVALID_PATCH_ID"), ("mapping", "INVALID_MAPPING"),
                        ("changed", "SOURCE_CHANGED"), ("overwrite", "REVISION_REQUIRED"),
                        ("bounds", "OUT_OF_BOUNDS"), ("no_patches", "NO_PATCHES")):
        if token in message:
            return code
    return type(exc).__name__


def _main(args: argparse.Namespace) -> None:
    if (args.batch_size < 1 or args.chunk_rows < 1 or args.num_workers < 0 or args.decode_budget_mb < 1
            or not math.isfinite(args.ram_budget_gb) or args.ram_budget_gb <= 0
            or not math.isfinite(args.job_timeout_seconds) or args.job_timeout_seconds <= 0
            or (args.slide_limit is not None and args.slide_limit < 0)
            or (args.vram_budget_gb is not None and (not math.isfinite(args.vram_budget_gb) or args.vram_budget_gb <= 0))):
        raise ValueError("Invalid resource limits")
    selected = getattr(args, "job_record", None)
    if selected:
        source = Path(selected["source"]).resolve()
        if source.suffix.lower() != ".h5" or not source.is_file():
            raise SelectorError("Selector must identify one existing source H5")
        attrs = _read_source_attrs(source)
        if _text(attrs.get("slide_id")) != selected["slide_id"]:
            raise SelectorError("Selected H5 slide identity mismatch")
        if args.page is not None and args.page != selected["page"]:
            raise SelectorError("Selected page mismatch")
        args.child_source = str(source)
        args.child_output = str(Path(args.output_dir).resolve()/source.relative_to(Path(args.feature_dir).resolve()))
        _run_slide(args)
        return
    if args.child_source:
        try:
            _run_slide(args)
        except Exception as exc:
            # Logs/ledger contain categories and pseudonyms, never raw patient paths.
            reason = _failure_code(exc)
            if args.child_result:
                atomic_write_json(args.child_result, dict(status="FAILED", pid=os.getpid(), reason=reason))
            LOGGER.error("Slide failed: %s", reason)
            raise SystemExit(1) from None
        if args.child_result:
            atomic_write_json(args.child_result, dict(status="DONE", pid=os.getpid(), reason="OK"))
        return
    succeeded, failed = run_cohort(args)
    LOGGER.info("Re-encoded files: %d succeeded; %d failed", succeeded, failed)
    if failed or not succeeded:
        raise SystemExit(1)



def main() -> None:
    """# MỚI: selected child owns exactly one job, including loader lifetime."""
    args = parse_args()
    with selected_job(args):
        _main(args)

if __name__ == "__main__":
    main()
