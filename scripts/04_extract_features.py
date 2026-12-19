"""Extract image embeddings using the existing P10 encoder policy.

SỬA (P11): CSV/fixed-width H5 metadata is indexed on disk. Indexed row
ranges preserve legacy slide/row order without cohort-sized Python lists.
Coordinates and UTF-8 IDs are validated before float32/S100 conversion.
Each CLI slide runs in a fresh supervised process; features and metadata
are streamed at matching offsets into an owned, validated H5 transaction.
Geometry is additive: uniform attrs or P02 row_page/row_level/row_size.
No model, crop, normalization, fp16 or TF32 formula is changed here.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np
import psutil
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import privacy, vlm
from src.utils.logger import get_logger
from src.utils.artifact_transactions import atomic_output, file_sha256
from src.utils.h5_contract import validate_h5
from src.utils.feature_checkpoint import FeatureCheckpoint, encoder_identity, fingerprint, has_checkpoint, update_arrays
from src.kernel import task_ledger
from src.utils.gpu import empty_cache, normalize_l2, resolve_device, run_with_oom_backoff, tune_backend

LOGGER = get_logger("extract_features")


def _pseudonym(value: Any, *, prefix: str = "SLIDE") -> str:
    """Pseudonymized identifier for log/error text (privacy rule: no raw IDs).

    Fail-safe: if the salt cannot be resolved (e.g. unusual import context) a
    fixed redaction marker is returned instead of leaking the raw value.
    """
    try:
        return privacy.pseudonymize(str(value), prefix=prefix)
    except Exception:  # noqa: BLE001 - logging must never crash the pipeline
        return "<redacted>"


class PatchDataset(Dataset):
    """Simple dataset that loads patches from disk."""

    def __init__(self, patch_paths: Any, transform: Any) -> None:
        self.patch_paths = patch_paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.patch_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.patch_paths[idx]
        try:
            with Image.open(path) as handle:
                image = handle.convert("RGB")
        except Exception as exc:
            # SỬA: paths may contain identifiers; retain row and exception type only.
            raise RuntimeError(f"Patch decode failed at row {idx}: {type(exc).__name__}") from None
        return self.transform(image)


def load_patch_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load patch metadata from a CSV manifest or an HDF5 patch-manifest file.

    Legacy eager API (small manifests, tests, probes). Row VALUES are identical
    to :func:`iter_manifest_rows`; the cohort path in ``main()`` never calls
    this -- it uses :class:`ManifestIndex` instead (P11: no whole-cohort
    materialisation).
    """
    manifest_file = Path(manifest_path).expanduser().resolve()
    if not manifest_file.exists():
        raise FileNotFoundError(f"Patch manifest not found: {manifest_file}")
    return list(iter_manifest_rows(manifest_file))


# MỚI (P11): lazy row iterator. CSV: DictReader đã là generator sẵn -- bản cũ
# chỉ khác ở chỗ bọc nó bằng list() (vật liệu hoá toàn bộ cohort). HDF5: đọc
# theo block 4096 hàng thay vì ``handle[name][:]`` toàn bộ dataset. Giá trị
# từng hàng giống hệt hành vi cũ (bytes -> utf-8 str, còn lại giữ nguyên
# kiểu numpy/DictReader).
# SỬA (P11 Draft_v3, critic C9/C11): CSV đọc bằng utf-8-sig -- BOM kiểu Excel
# từng làm cột đầu (vd. patch_id) biến mất và ID mặc định bị sinh thầm; file
# không BOM giải mã y hệt. ``keep_invalid_utf8`` (chỉ ManifestIndex dùng) giữ ô
# không giải mã được (H5: bytes, CSV: surrogateescape) để chỉ slide chứa ô đó
# thất bại; API eager legacy vẫn strict.
def iter_manifest_rows(manifest_path: str | Path, *, keep_invalid_utf8: bool = False) -> Iterator[dict[str, Any]]:
    """Yield manifest rows one at a time, in file order, O(1) Python RAM."""
    manifest_file = Path(manifest_path).expanduser().resolve()
    if not manifest_file.exists():
        raise FileNotFoundError(f"Patch manifest not found: {manifest_file}")

    if manifest_file.suffix.lower() in (".h5", ".hdf5"):
        with h5py.File(manifest_file, "r") as handle:
            if len(handle) > 64:
                raise ValueError("Manifest has more than 64 columns")
            names = list(handle.keys())
            if not names:
                return
            count = None
            row_bytes = 0
            for name in names:
                ds = handle[name]
                if not isinstance(ds, h5py.Dataset) or ds.ndim != 1 or ds.dtype.hasobject:
                    raise ValueError("Manifest columns must be fixed-width one-dimensional datasets")
                if count is not None and len(ds) != count:
                    raise ValueError("Manifest column lengths differ")
                count = len(ds)
                row_bytes += ds.dtype.itemsize
                if ds.chunks and np.prod(ds.chunks) * ds.dtype.itemsize > 16 * 1024**2:
                    raise ValueError("Manifest decode chunk exceeds 16 MiB")
            if row_bytes > 1024**2:
                raise ValueError("Manifest row exceeds 1 MiB")
            step = max(1, min(4096, 1024**2 // max(1, row_bytes)))
            for start in range(0, count, step):
                stop = min(start + step, count)
                blocks = {name: handle[name][start:stop] for name in names}
                for offset in range(stop - start):
                    row: dict[str, Any] = {}
                    for name in names:
                        value = blocks[name][offset]
                        if isinstance(value, bytes):
                            try:
                                value = value.decode("utf-8")
                            except UnicodeDecodeError:
                                if not keep_invalid_utf8:
                                    raise
                        row[name] = value
                    yield row
        return

    errors = "surrogateescape" if keep_invalid_utf8 else "strict"
    with manifest_file.open("r", encoding="utf-8-sig", errors=errors, newline="") as handle:
        yield from csv.DictReader(handle)


def _manifest_columns(manifest_file: Path) -> list[str]:
    """MỚI (P11 Draft_v3, C9): header names only, read before indexing rows."""
    if manifest_file.suffix.lower() in (".h5", ".hdf5"):
        with h5py.File(manifest_file, "r") as handle:
            return list(handle.keys())[:65]
    with manifest_file.open("r", encoding="utf-8-sig", errors="surrogateescape", newline="") as handle:
        return next(csv.reader(handle), [])


def _invalid_text(value: Any) -> bool:
    """True for a cell kept undecoded by ``iter_manifest_rows(keep_invalid_utf8=True)``."""
    if isinstance(value, (bytes, np.bytes_)):
        return True
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return True
    return False


# ==================================================================== MỚI (P11)
# Manifest streaming: disk-backed SQLite index + lazy per-slide row access.
#
# Invariants (không đổi thuật toán/schema):
# * Thứ tự slide = thứ tự xuất hiện đầu tiên trong manifest (legacy
#   dict-insertion order); thứ tự row trong mỗi slide = thứ tự manifest.
# * Interleaved slides được hỗ trợ nhờ index (slide_id, ord); không quét lại
#   manifest N hàng cho từng slide (không O(S x N)).
# * coords int64 dựng từ INTEGER GỐC của manifest (không qua float32); x/y
#   float32 chỉ được ghi khi mỗi giá trị biểu diễn chính xác được bằng float32.
# * patch_id: UTF-8 bytes, non-empty, <= 100 byte, không NUL, duy nhất trong
#   slide; kiểm TRƯỚC khi cast S100. Không silent truncation.
# * Một slide lỗi (row vi phạm contract) không chặn các slide khác: lỗi được
#   ghi vào index và slide đó nhận terminal status lúc lập kế hoạch.


class SlideContractError(RuntimeError):
    """Terminal, per-slide contract failure (row content or metadata)."""


_GEO_INT_COLUMNS = ("level", "size", "page")
_GEO_TEXT_COLUMNS = ("source_role",)
_EMPTY_PATH_DROPPED = "EMPTY_PATH_DROPPED"  # legacy behaviour: not a failure
# SỬA (P11 Draft_v3): v4 = BOM/UTF-8 containment, unattributed-row count and the
# 03b provenance columns; a v3 index lacks them and is never reused.
_INDEX_FORMAT_VERSION = 4
_REQUIRED_COLUMNS = ("slide_id", "path")
_USED_COLUMNS = ("path", "x", "y", "patch_id", "level", "size", "page", "source_role", "coord_space", "generation_fp")
# MỚI (P11 Draft_v3, C4): only the P02/04b vocabulary may enter ``coordinate_space``;
# other 03b values (source_local, padded_canvas) are carried verbatim as
# ``manifest_coord_space`` -- no mapping between the two vocabularies is guessed.
_P02_COORDINATE_SPACES = ("level0", "synthetic")


def _parse_coord(value: Any, *, field: str, slide: str, seq: int) -> int:
    """Exact integer coordinate from a manifest cell (P11, FIX-C1/C3).

    Chấp nhận int / chuỗi integer / giá trị float nguyên ("0", "256.0", "1e3"
    -> 1000). Reject phân số, âm, không hữu hạn, tràn int64. Trước P11 x/y đi
    qua float32 rồi mới cast int64 -> làm tròn ngầm tọa độ lớn.
    """
    number: Any = None
    if isinstance(value, bool) or value is None:
        number = None
    elif isinstance(value, (int, np.integer)):
        result = int(value)
        if 0 <= result <= 2**63 - 1:
            return result
        number = None
    elif isinstance(value, (float, np.floating)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if text:
            try:
                result = int(text)
                if 0 <= result <= 2**63 - 1:
                    return result
            except ValueError:
                pass
            try:
                number = Decimal(text)
            except InvalidOperation:
                number = None
    finite_integer = (number.is_finite() and number == number.to_integral_value()
                      if isinstance(number, Decimal) else
                      number is not None and np.isfinite(number) and number.is_integer())
    if finite_integer and 0 <= number < 2**63:
        result = int(number)
        if 0 <= result <= 2**63 - 1:
            return result
    raise SlideContractError(
        f"row {seq}: invalid {field} coordinate (fractional/negative/non-finite/overflow); "
        f"slide={_pseudonym(slide)}"
    )


def _float32_exact(value: int) -> bool:
    """True iff the integer is exactly representable as float32 (P11 FIX-C1).

    Không blanket-reject > 2**24: 2**27 hay 2**40 vẫn biểu diễn chính xác;
    chỉ giá trị bị làm tròn bởi float32 (ví dụ 2**24 + 1) mới bị từ chối.
    """
    try:
        converted = np.float32(value)
    except OverflowError:
        return False
    return bool(np.isfinite(converted)) and int(converted) == value


def _encode_patch_id(value: Any, *, slide: str, seq: int) -> bytes | None:
    """Validated UTF-8 bytes for S100 storage; None == absent (legacy default).

    Empty, overlength, NUL and invalid UTF-8 identifiers fail explicitly.
    Only an absent/None ID may use the caller's validated legacy default.
    """
    if value is None:
        return None
    if isinstance(value, (bytes, np.bytes_)):
        raw = bytes(value)
        try:
            raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise SlideContractError(
                f"row {seq}: patch_id is not valid UTF-8; slide={_pseudonym(slide)}"
            ) from exc
    else:
        raw = str(value).encode("utf-8", errors="strict")
    if not raw:
        raise SlideContractError(f"row {seq}: empty patch_id; slide={_pseudonym(slide)}")
    if b"\x00" in raw:
        raise SlideContractError(f"row {seq}: patch_id contains NUL byte; slide={_pseudonym(slide)}")
    if len(raw) > 100:
        raise SlideContractError(
            f"row {seq}: patch_id is {len(raw)} bytes (> 100); refusing to truncate; "
            f"slide={_pseudonym(slide)}"
        )
    return raw


def _text_cell(value: Any, *, field: str, seq: int) -> str | None:
    """MỚI (P11 Draft_v3): bounded scalar text cell (empty -> None), same rule as source_role."""
    if value is None or value == "":
        return None
    text = str(value)
    if len(text.encode("utf-8")) > 4096 or "\0" in text:
        raise SlideContractError(f"row {seq}: invalid {field}")
    return text


def _safe_slide_filename(slide: str) -> str:
    """MỚI: preserve valid legacy filenames, reject traversal and Windows aliases."""
    import ntpath
    stem = slide.split(".")[0].upper()
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if (not slide or slide in (".", "..") or slide != ntpath.basename(slide)
            or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in slide)
            or slide[-1] in " ." or stem in reserved or len(slide.encode("utf-8")) > 200):
        raise SlideContractError("Unsafe slide filename")
    return slide + ".h5"


class ManifestIndex:
    """SỬA: one streaming input pass plus content-hash scans.

    SQLite B-tree inserts/lookups are O(log N); no O(slides * rows) rescans.
    Counters, uniqueness and errors live on disk; cache/temp buffers are
    bounded independently of row/slide count. The index key includes its
    format version and the complete manifest SHA256.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
        self._conn.execute("PRAGMA query_only=ON")
        self._conn.execute("PRAGMA cache_size=-1024")
        self._conn.execute("PRAGMA temp_store=FILE")
        # MỚI (P11 Draft_v3): an index built under other parsing rules is never reused.
        try:
            version = self._conn.execute("SELECT value FROM meta WHERE key='format'").fetchone()
        except sqlite3.DatabaseError:
            version = None
        if version is None or version[0] != str(_INDEX_FORMAT_VERSION):
            self._conn.close()
            raise ValueError("Stale or invalid manifest index format")

    # ------------------------------------------------------------- construction

    @classmethod
    def open_or_build(cls, manifest_path: str | Path, index_dir: str | Path) -> "ManifestIndex":
        """SỬA: disk counters, bounded diagnostics, byte validation before S100.

        SỬA (P11 Draft_v3): required columns are checked before any row; rows
        without a decodable slide_id are counted as unattributed (never guessed
        into a slide); any other undecodable used cell fails only its slide.
        """
        manifest_file = Path(manifest_path).expanduser().resolve()
        missing = [name for name in _REQUIRED_COLUMNS if name not in _manifest_columns(manifest_file)]
        if missing:
            raise ValueError("Manifest lacks required column(s): " + ",".join(missing))
        source_sha256 = file_sha256(manifest_file)
        index_root = Path(index_dir).resolve()
        index_root.mkdir(parents=True, exist_ok=True)
        db_path = index_root / f"manifest-v{_INDEX_FORMAT_VERSION}-{source_sha256}.sqlite"
        if db_path.exists():
            return cls(db_path)
        fd, name = tempfile.mkstemp(prefix=".index-", suffix=".sqlite", dir=index_root)
        os.close(fd)
        tmp_path = Path(name)
        conn = sqlite3.connect(str(tmp_path))
        try:
            conn.execute("PRAGMA cache_size=-4096")
            conn.execute("PRAGMA temp_store=FILE")
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("PRAGMA synchronous=OFF")
            conn.executescript("""
                CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE slides (
                    slide_id TEXT PRIMARY KEY, first_seq INTEGER UNIQUE NOT NULL,
                    n_rows INTEGER NOT NULL DEFAULT 0, dropped INTEGER NOT NULL DEFAULT 0,
                    error TEXT, file_key TEXT UNIQUE COLLATE NOCASE
                );
                CREATE TABLE rows (
                    slide_id TEXT NOT NULL, ord INTEGER NOT NULL, seq INTEGER NOT NULL,
                    path TEXT NOT NULL, x INTEGER NOT NULL, y INTEGER NOT NULL,
                    pid BLOB NOT NULL, level INTEGER, size INTEGER, page INTEGER, role TEXT,
                    cspace TEXT, genfp TEXT,
                    PRIMARY KEY (slide_id, ord), UNIQUE (slide_id, pid)
                ) WITHOUT ROWID;
            """)
            count = unattributed = 0
            for seq, row in enumerate(iter_manifest_rows(manifest_file, keep_invalid_utf8=True)):
                count = seq + 1
                slide = row.get("slide_id")
                if slide is None or str(slide) == "" or _invalid_text(slide):
                    unattributed += 1  # SỬA (P11 Draft_v3, C3/C11): counted and reported, never guessed
                    continue
                slide = str(slide)
                conn.execute("INSERT OR IGNORE INTO slides(slide_id,first_seq) VALUES (?,?)", (slide, seq))
                ordinal, error = conn.execute("SELECT n_rows,error FROM slides WHERE slide_id=?", (slide,)).fetchone()
                if error:
                    continue  # bounded one terminal diagnostic per slide
                try:
                    _safe_slide_filename(slide)
                    conn.execute("UPDATE slides SET file_key=? WHERE slide_id=?", (slide.casefold(), slide))
                    path = row.get("path")
                    if not path:
                        conn.execute("UPDATE slides SET dropped=dropped+1 WHERE slide_id=?", (slide,))
                        continue
                    invalid = next((name for name in _USED_COLUMNS if _invalid_text(row.get(name))), None)
                    if invalid is not None:
                        raise SlideContractError(f"row {seq}: column {invalid} is not valid UTF-8")
                    coords = [_parse_coord(0 if row.get(key) is None or row.get(key) == "" else row[key],
                                           field=key, slide=slide, seq=seq) for key in ("x", "y")]
                    if not all(_float32_exact(v) for v in coords):
                        raise SlideContractError(f"row {seq}: coordinate not exactly representable as float32")
                    pid = _encode_patch_id(row.get("patch_id", f"{slide}_{ordinal:06d}"), slide=slide, seq=seq)
                    if pid is None:
                        pid = _encode_patch_id(f"{slide}_{ordinal:06d}", slide=slide, seq=seq)
                    geometry = []
                    for key in ("level", "size", "page"):
                        value = row.get(key)
                        parsed = None if value is None or value == "" else _parse_coord(value, field=key, slide=slide, seq=seq)
                        if key == "size" and parsed == 0:
                            raise SlideContractError(f"row {seq}: patch_size must be positive")
                        geometry.append(parsed)
                    role = row.get("source_role") or None
                    if role is not None and (len(str(role).encode("utf-8")) > 4096 or "\0" in str(role)):
                        raise SlideContractError(f"row {seq}: invalid source_role")
                    cspace = _text_cell(row.get("coord_space"), field="coord_space", seq=seq)
                    genfp = _text_cell(row.get("generation_fp"), field="generation_fp", seq=seq)
                    conn.execute("INSERT INTO rows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                 (slide, ordinal, seq, str(path), *coords, pid, *geometry, role, cspace, genfp))
                    conn.execute("UPDATE slides SET n_rows=n_rows+1 WHERE slide_id=?", (slide,))
                except (SlideContractError, sqlite3.IntegrityError, UnicodeError) as exc:
                    code = str(exc) if isinstance(exc, SlideContractError) else f"row {seq}: duplicate ID/filename or invalid UTF-8"
                    conn.execute("UPDATE slides SET error=? WHERE slide_id=?", (code, slide))
                if count % 4096 == 0:
                    conn.commit()
            if file_sha256(manifest_file) != source_sha256:
                raise ValueError("Manifest changed during indexing")
            conn.executemany("INSERT INTO meta VALUES (?,?)", [("format", str(_INDEX_FORMAT_VERSION)),
                             ("sha256", source_sha256), ("rows", str(count)),
                             ("unattributed_rows", str(unattributed))])
            conn.commit()
            conn.close()
            # Unique private temp; content-addressed immutable index, no borrowed temp deletion.
            os.replace(tmp_path, db_path)
        finally:
            conn.close()
            tmp_path.unlink(missing_ok=True)
        return cls(db_path)

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------- slide access

    def iter_slide_ids(self) -> Iterator[str]:
        """Legacy slide order: order of FIRST appearance in the manifest."""
        cursor = self._conn.execute("SELECT slide_id FROM slides ORDER BY first_seq")
        for (slide_id,) in cursor:
            yield slide_id

    def plan_slide(self, slide_id: str) -> "SlidePlan":
        """Validate + describe one slide; raises SlideContractError on fatal rows.

        Fault containment: hàng lỗi (coords/patch_id vi phạm) hoặc patch_id
        trùng trong slide làm SLIDE đó thất bại rõ ràng -- các slide khác vẫn
        plan/encode bình thường. Hàng empty-path được loại (legacy) và chỉ đếm.
        """
        n_rows, dropped, error = self._conn.execute(
            "SELECT n_rows,dropped,error FROM slides WHERE slide_id=?", (slide_id,)).fetchone()
        if error:
            raise SlideContractError(error)
        scalar_attrs: dict[str, Any] = {}
        row_geometry: set[str] = set()
        unknown_geometry: list[str] = []
        for column, attr in (("level", "level"), ("size", "patch_size"), ("page", "page")):
            present, distinct, lo, hi = self._conn.execute(
                f"SELECT COUNT({column}), COUNT(DISTINCT {column}), MIN({column}), MAX({column}) "
                f"FROM rows WHERE slide_id=?",
                (slide_id,),
            ).fetchone()
            if n_rows and present == n_rows:
                if distinct == 1:
                    scalar_attrs[attr] = int(lo)
                else:
                    row_geometry.add(column)  # mixed: honest per-row datasets
            elif present:
                unknown_geometry.append(column)  # partially known: never guess
        present, distinct = self._conn.execute(
            "SELECT COUNT(role), COUNT(DISTINCT role) FROM rows WHERE slide_id=?", (slide_id,)
        ).fetchone()
        role = None
        if n_rows and present == n_rows and distinct == 1:
            role = self._conn.execute(
                "SELECT role FROM rows WHERE slide_id=? LIMIT 1", (slide_id,)
            ).fetchone()[0]
            scalar_attrs["source_role"] = str(role)
        elif present:
            unknown_geometry.append("source_role")
        # MỚI (P11 Draft_v3, C4): 03b manifest V2 provenance. Uniform values become
        # attrs (and enter the geometry identity, so a relabel never reuses a stale
        # final); mixed/partial coord_space is incompatible geometry and fails.
        notes: list[str] = []
        for column, label in (("cspace", "coord_space"), ("genfp", "generation_fp")):
            present, distinct = self._conn.execute(
                f"SELECT COUNT({column}), COUNT(DISTINCT {column}) FROM rows WHERE slide_id=?", (slide_id,)
            ).fetchone()
            if n_rows and present == n_rows and distinct == 1:
                value = self._conn.execute(
                    f"SELECT {column} FROM rows WHERE slide_id=? LIMIT 1", (slide_id,)
                ).fetchone()[0]
                if label == "generation_fp":
                    scalar_attrs["patch_generation_fp"] = value
                elif value in _P02_COORDINATE_SPACES:
                    scalar_attrs["coordinate_space"] = value
                else:
                    scalar_attrs["manifest_coord_space"] = value
            elif present and label == "coord_space":
                unknown_geometry.append("coord_space")
            elif present:
                notes.append("GENERATION_FP_NOT_UNIFORM")  # lineage omitted, never guessed

        if unknown_geometry:
            raise SlideContractError("Incomplete geometry, mixed source_role or mixed coord_space: "
                                     + ",".join(unknown_geometry))
        # SỬA (P11 Draft_v3, C10/C10b/A6): the whole-manifest SHA256 is provenance of
        # the producing run, not slide lineage. It moved to ``manifest_sha256`` outside
        # the checkpoint identity; ``source_fingerprint`` is no longer mislabelled.
        scalar_attrs["p11_metadata_version"] = 2
        manifest_sha256 = self._conn.execute("SELECT value FROM meta WHERE key='sha256'").fetchone()[0]
        return SlidePlan(
            db_path=self.db_path,
            slide_id=slide_id,
            n_rows=n_rows,
            dropped_rows=int(dropped),
            scalar_attrs=scalar_attrs,
            row_geometry=frozenset(row_geometry),
            provenance_attrs={"manifest_sha256": manifest_sha256, "dropped_rows": int(dropped)},
            notes=tuple(notes),
        )

    @property
    def unattributed_rows(self) -> int:
        """MỚI (P11 Draft_v3, C3): rows without a decodable slide_id (never encoded)."""
        row = self._conn.execute("SELECT value FROM meta WHERE key='unattributed_rows'").fetchone()
        return int(row[0]) if row else 0

    def slide_count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM slides").fetchone()[0])


class SlidePlan:
    """Validated description of one slide; opens no resources of its own."""

    def __init__(
        self,
        db_path: Path,
        slide_id: str,
        n_rows: int,
        dropped_rows: int,
        scalar_attrs: dict[str, Any],
        row_geometry: frozenset[str],
        provenance_attrs: dict[str, Any] | None = None,
        notes: tuple[str, ...] = (),
    ) -> None:
        self.db_path = db_path
        self.slide_id = slide_id
        self.n_rows = n_rows
        self.dropped_rows = dropped_rows
        self.scalar_attrs = scalar_attrs  # identity-bearing (geometry/lineage of THIS slide)
        self.row_geometry = row_geometry
        # MỚI (P11 Draft_v3): additive provenance of the producing run, outside the identity.
        self.provenance_attrs = dict(provenance_attrs or {})
        self.notes = notes

    def row_source(self) -> "_SQLiteRowSource":
        return _SQLiteRowSource(self.db_path, self.slide_id, self.n_rows, self.row_geometry)

    def path_view(self) -> "LazyPathView":
        return LazyPathView(self.db_path, self.slide_id, self.n_rows)


class LazyPathView:
    """Map-style sequence of patch paths backed by the SQLite index (P11).

    Mở connection LAZY trong từng worker process (spawn pickle không mang theo
    open handle -- __getstate__ bỏ connection). Mỗi lookup là một point query
    theo PRIMARY KEY (slide_id, ord); không vật liệu hoá danh sách paths.
    """

    def __init__(self, db_path: Path, slide_id: str, n_rows: int) -> None:
        self._db_path = str(db_path)
        self._slide_id = slide_id
        self._n = n_rows
        self._conn: sqlite3.Connection | None = None
        self._pid: int | None = None

    def __len__(self) -> int:
        return self._n

    def __getstate__(self) -> dict[str, Any]:
        return {"_db_path": self._db_path, "_slide_id": self._slide_id, "_n": self._n, "_conn": None, "_pid": None}

    def _connection(self) -> sqlite3.Connection:
        if self._conn is not None and self._pid != os.getpid():
            self.close()
        if self._conn is None:
            self._conn = sqlite3.connect(Path(self._db_path).resolve().as_uri() + "?mode=ro", uri=True)
            self._pid = os.getpid()
            self._conn.execute("PRAGMA query_only=ON")
            self._conn.execute("PRAGMA cache_size=-1024")
            self._conn.execute("PRAGMA temp_store=FILE")
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __getitem__(self, index: int) -> str:
        if isinstance(index, slice):
            raise TypeError("LazyPathView supports integer indexing only")
        if index < 0:
            index += self._n
        if not 0 <= index < self._n:
            raise IndexError(index)
        row = self._connection().execute(
            "SELECT path FROM rows WHERE slide_id=? AND ord=?", (self._slide_id, index)
        ).fetchone()
        if row is None:
            raise IndexError(index)
        return row[0]


class _SQLiteRowSource:
    """Ordered row-range reads (x/y/coords/patch_id + geometry) for one slide."""

    def __init__(self, db_path: Path, slide_id: str, n_rows: int, row_geometry: frozenset[str]) -> None:
        self.n_rows = n_rows
        self._slide_id = slide_id
        self._row_geometry = row_geometry
        self._conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
        self._conn.execute("PRAGMA query_only=ON")
        self._conn.execute("PRAGMA cache_size=-1024")
        self._conn.execute("PRAGMA temp_store=FILE")

    def fetch(self, start: int, stop: int) -> dict[str, np.ndarray]:
        rows = self._conn.execute(
            "SELECT x, y, pid, level, size, page FROM rows WHERE slide_id=? AND ord >= ? AND ord < ? ORDER BY ord",
            (self._slide_id, start, stop),
        ).fetchall()
        if len(rows) != stop - start:
            raise SlideContractError(
                f"row-source gap in [{start}, {stop}): got {len(rows)} rows; slide={_pseudonym(self._slide_id)}"
            )
        xs = np.empty(len(rows), dtype=np.float32)
        ys = np.empty(len(rows), dtype=np.float32)
        coords = np.empty((len(rows), 2), dtype=np.int64)
        ids: list[bytes] = []
        for i, (x, y, pid, _lvl, _size, _page) in enumerate(rows):
            xs[i] = np.float32(x)  # exactness đã kiểm lúc build index
            ys[i] = np.float32(y)
            coords[i, 0] = x  # int64 dựng từ INTEGER GỐC, không qua float32
            coords[i, 1] = y
            ids.append(pid if pid is not None else f"{self._slide_id}_{start + i:06d}".encode("utf-8"))
        out: dict[str, np.ndarray] = {
            "x": xs,
            "y": ys,
            "coords": coords,
            "patch_id": np.asarray(ids, dtype="S100"),
        }
        if "level" in self._row_geometry:
            out["row_level"] = np.array([r[3] for r in rows], dtype=np.int64)
        if "size" in self._row_geometry:
            sizes = np.array([r[4] for r in rows], dtype=np.int64)
            out["row_size"] = np.stack([sizes, sizes], axis=1)  # square patches: (w, h) = (size, size)
        if "page" in self._row_geometry:
            out["row_page"] = np.array([r[5] for r in rows], dtype=np.int64)
        return out


class _ArrayRowSource:
    """In-memory row source for the legacy array/list callers
    (``encode_patches_streaming`` direct use, P10/tests, small in-memory flows).

    Callers validate coordinates and IDs before passing their bounded arrays.
    The production manifest route instead fetches row ranges from SQLite.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        patch_ids: np.ndarray,
        coords: np.ndarray,
        row_geometry: dict[str, np.ndarray] | None = None,
    ) -> None:
        self._x = x
        self._y = y
        self._patch_ids = patch_ids
        self._coords = coords
        self._row_geometry = row_geometry or {}
        self.n_rows = len(x)

    def fetch(self, start: int, stop: int) -> dict[str, np.ndarray]:
        out = {
            "x": self._x[start:stop],
            "y": self._y[start:stop],
            "coords": self._coords[start:stop],
            "patch_id": self._patch_ids[start:stop],
        }
        for name, values in self._row_geometry.items():
            out[name] = values[start:stop]
        return out


def _validated_ids_to_s100(patch_ids: Any, *, n_rows: int) -> np.ndarray:
    """Compat-path ID validation: same rules as the index build (P11 FIX-C2)."""
    if len(patch_ids) != n_rows:
        raise ValueError(f"Row count mismatch: patch_ids={len(patch_ids)} vs n={n_rows}")
    encoded: list[bytes] = []
    seen: set[bytes] = set()
    for i, value in enumerate(patch_ids):
        raw = _encode_patch_id(value, slide="<array-input>", seq=i)
        if raw is None:
            raw = f"row_{i:06d}".encode("utf-8")
        if raw in seen:
            raise ValueError(f"Duplicate patch_id at row {i} after UTF-8 encoding")
        seen.add(raw)
        encoded.append(raw)
    return np.asarray(encoded, dtype="S100")


class ResNetFeatureExtractor(nn.Module):
    """ResNet50 feature extractor with the classification head removed."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone.fc = nn.Identity()
        self.backbone.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_feature_extractor(device: torch.device, fp16: bool = True) -> ResNetFeatureExtractor:
    """Create the pretrained ResNet50 feature extractor on the selected device."""
    model = ResNetFeatureExtractor().to(device)
    model.eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
        LOGGER.info("ResNet50 on %s (channels_last, autocast fp16=%s)", device, fp16)
    return model


def build_transform() -> Any:
    """Create the ImageNet-style preprocessing pipeline."""
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def save_hdf5(
    output_path: str | Path,
    features: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    patch_ids: np.ndarray,
    slide_id: str | None = None,
    encoder: str | None = None,
) -> None:
    """Save extracted features and metadata to an HDF5 file.

    Also writes ``coords`` and the ``slide_id`` / ``encoder`` / ``feat_dim``
    attributes so 07c and 08b can identify the slide and the feature space
    without guessing from the filename.
    """
    output_file = Path(output_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_file, "w") as handle:
        handle.create_dataset("features", data=features)
        handle.create_dataset("x", data=x_coords)
        handle.create_dataset("y", data=y_coords)
        handle.create_dataset("coords", data=np.stack([x_coords, y_coords], axis=1).astype(np.int64))
        handle.create_dataset("patch_id", data=patch_ids.astype("S100"))
        if slide_id:
            handle.attrs["slide_id"] = slide_id
        if encoder:
            handle.attrs["encoder"] = encoder
        handle.attrs["feat_dim"] = np.int64(features.shape[1])
        handle.attrs["n_patches"] = np.int64(features.shape[0])


def encode_patches(
    patch_paths: list[str],
    model: nn.Module,
    device: torch.device,
    transform: Any,
    batch_size: int = 128,
    num_workers: int = 6,
    fp16: bool = True,
) -> np.ndarray:
    """Run the backbone over every patch, with OOM backoff. Returns (N, D) float32."""

    is_vlm = isinstance(model, vlm.VLMEncoder)

    def _run(current_batch: int) -> np.ndarray:
        loader = DataLoader(
            PatchDataset(patch_paths, transform),
            batch_size=current_batch,
            shuffle=False,
            num_workers=max(0, int(num_workers)),
            pin_memory=device.type == "cuda",
            persistent_workers=num_workers > 0,
        )
        chunks: list[np.ndarray] = []
        autocast_enabled = fp16 and device.type == "cuda"
        iterator = None
        try:
            iterator = iter(loader)
            with torch.inference_mode():
                for batch in iterator:
                    if is_vlm:
                        # the VLM wrapper handles device transfer, fp16 and normalization
                        chunks.append(model.encode_image_batch(batch))
                        continue
                    batch = batch.to(device, non_blocking=True)
                    if device.type == "cuda":
                        batch = batch.to(memory_format=torch.channels_last)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=autocast_enabled):
                        embeddings = model(batch)
                    chunks.append(embeddings.float().cpu().numpy())
        finally:
            if iterator is not None and hasattr(iterator, "_shutdown_workers"):
                iterator._shutdown_workers()
            del loader
            empty_cache()
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float32)

    if device.type == "cuda":
        return run_with_oom_backoff(_run, batch_size, label="--batch-size")
    return _run(batch_size)


_CHUNK_BYTE_BUDGET = 1 << 20  # 1 MiB mặc định: chunk đủ lớn cho I/O, nhỏ hơn buffer validator


def _row_chunk(n_rows: int, row_bytes: int) -> int:
    """Rows-per-chunk under a byte budget; at least 1, never more than n_rows."""
    return max(1, min(n_rows, _CHUNK_BYTE_BUDGET // max(1, row_bytes)))


def _numeric_policy(model: Any, device: torch.device, *, fp16: bool, is_vlm: bool,
                    tf32_matmul: bool | None = None, tf32_cudnn: bool | None = None) -> dict[str, Any]:
    """MỚI (P11 Draft_v3, critic RB/RC): describe the precision that actually ran.

    Pure description -- it never changes dtype, autocast or TF32. ``dtype_policy``
    uses the P22/04b vocabulary {fp32, fp16_cuda}; ``precision_mode`` separates
    VLM ``model.half()`` from ResNet autocast, and the TF32 flags are recorded
    because CUDA "fp32" runs with TF32 matmul/cuDNN enabled by ``tune_backend``.
    """
    cuda = device.type == "cuda"
    if is_vlm:
        precision = "fp16_half" if cuda and bool(getattr(model, "fp16", False)) else "fp32"
    else:
        precision = "fp16_autocast" if cuda and fp16 else "fp32"
    matmul = torch.backends.cuda.matmul.allow_tf32 if tf32_matmul is None else tf32_matmul
    cudnn = torch.backends.cudnn.allow_tf32 if tf32_cudnn is None else tf32_cudnn
    return dict(dtype_policy="fp32" if precision == "fp32" else "fp16_cuda", precision_mode=precision,
                compute_device=device.type, tf32_matmul=int(cuda and bool(matmul)), tf32_cudnn=int(cuda and bool(cudnn)))


def _encoder_provenance(model: Any, transform: Any, preprocess_sha256: str) -> dict[str, Any]:
    """MỚI (P11 Draft_v3, critic C4/P10-I4): export verified identity under P02/P22 names.

    Same rules as 04b ``_encoder_metadata``: ``checkpoint_sha256`` only for a
    local checkpoint file actually named by ``model.model_id``; a hub ID stays
    disclosed as unresolved. ``preprocess_sha256`` only when the P16 identity is
    certified (an unresolved transform carries a random component).
    """
    from src.utils.encoder_inventory import canonical_preprocess_identity
    result: dict[str, Any] = {}
    preprocess = canonical_preprocess_identity(transform)
    if preprocess["certified"] and preprocess["sha256"] == preprocess_sha256:
        result["preprocess_sha256"] = preprocess_sha256
    else:
        result["preprocess_identity_status"] = "unresolved"
    model_id = getattr(model, "model_id", None)
    try:
        checkpoint = Path(model_id).expanduser() if isinstance(model_id, str) and model_id else None
        local = checkpoint is not None and checkpoint.is_file()
    except OSError:
        local = False
    if local:
        result.update(checkpoint_sha256=file_sha256(checkpoint), encoder_provenance_status="local-checkpoint")
    else:
        result["encoder_provenance_status"] = "checkpoint-unresolved"
    return result


# SỬA (P11): streaming core dùng chung cho cả hai entry point (compat arrays
# và ManifestIndex-backed plan). Không đổi công thức: cùng backbone forward,
# cùng autocast fp16, cùng normalize_l2. Parity is measured on fixtures;
# no general byte-identity claim is made across device/batch policies.
# * features/x/y/coords/patch_id (và row_page/row_level/row_size khi mixed
#   geometry) được stream theo CÙNG row offsets mỗi batch -- không vật liệu
#   hoá (n_patches, feat_dim) hay toàn bộ metadata trong RAM.
# * datasets chunked theo byte budget; atomic tmp -> os.replace sau khi đã
#   ghi đủ n_rows hàng (bất biến #5); finally cleanup loader + tmp.
def _stream_encode(
    row_source: "_SQLiteRowSource | _ArrayRowSource",
    path_view: Any,
    output_path: str | Path,
    model: nn.Module,
    device: torch.device,
    transform: Any,
    batch_size: int = 128,
    num_workers: int = 6,
    fp16: bool = True,
    normalize: bool = True,
    prefetch_factor: int | None = 4,
    slide_id: str | None = None,
    encoder: str | None = None,
    scalar_attrs: dict[str, Any] | None = None,
    pin_memory: bool | None = None,
    persistent_workers: bool = True,
    overwrite: bool = True,
    provenance_attrs: dict[str, Any] | None = None,
) -> Path:
    """Encode patches và ghi streaming vào HDF5, O(batch) RAM.

    ``row_source.fetch(start, stop)`` phải trả về dict với x/y/coords/patch_id
    (và row_* khi có) khớp đúng các row mà ``path_view`` cung cấp trong cùng
    khoảng [start, stop) -- row alignment là bất biến của hàm này.
    MỚI (P11 Draft_v3): ``scalar_attrs`` enter the checkpoint identity;
    ``provenance_attrs`` (run provenance, e.g. manifest_sha256) are written as
    additive attrs only and never decide reuse.
    """
    n_rows = row_source.n_rows
    if n_rows == 0:
        raise ValueError("No patches to encode")
    if len(path_view) != n_rows or batch_size < 1 or num_workers < 0:
        raise ValueError("Invalid row count or loader limits")
    if num_workers and (prefetch_factor is None or prefetch_factor < 1):
        raise ValueError("Workers require a positive bounded prefetch_factor")

    # SỬA (P16): immutable range shards replace the single mutable candidate.
    is_vlm = isinstance(model, vlm.VLMEncoder)
    output_file = Path(output_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    autocast_enabled = fp16 and device.type == "cuda"

    def source_identity() -> str:
        digest = hashlib.sha256()
        for start in range(0, n_rows, 1024):
            stop = min(n_rows, start+1024)
            update_arrays(digest, row_source.fetch(start, stop))
            for row in range(start, stop):
                path = Path(path_view[row]).expanduser().resolve()
                try:
                    image_hash = file_sha256(path)
                except OSError as exc:
                    raise RuntimeError(f"Patch source failed at row {row}: {type(exc).__name__}") from None
                digest.update(fingerprint([str(path), image_hash]).encode())
        return digest.hexdigest()

    source_hash = source_identity()
    identity = dict(source_sha256=source_hash, geometry_sha256=fingerprint(scalar_attrs or {}),
        **encoder_identity(model, transform, dict(stage="04", encoder=encoder, normalize=normalize,
            fp16=fp16, device=str(device), implementation=file_sha256(__file__))))
    attrs = dict(scalar_attrs or {})
    attrs.update(provenance_attrs or {})
    if slide_id:
        attrs["slide_id"] = slide_id
    if encoder:
        attrs["encoder"] = encoder
    # SỬA (P11 Draft_v3, RB/RC/C4): effective numeric policy + verified identity names.
    attrs.update(writer_pid=os.getpid(), normalization="l2" if normalize else "none",
                 pixel_rows_sha256=source_hash,
                 **_numeric_policy(model, device, fp16=fp16, is_vlm=is_vlm),
                 **_encoder_provenance(model, transform, identity["preprocess_sha256"]))

    with FeatureCheckpoint(output_file, identity, n_rows, overwrite=overwrite) as progress:
        def _run(current_batch: int) -> int:
            loader_kwargs: dict[str, Any] = dict(batch_size=current_batch, shuffle=False,
                num_workers=num_workers, pin_memory=device.type == "cuda" if pin_memory is None else pin_memory,
                persistent_workers=bool(num_workers and persistent_workers))
            if num_workers:
                loader_kwargs["prefetch_factor"] = int(prefetch_factor)
            # range is lazy; no prefix decode/forward after recovery or OOM.
            dataset = Subset(PatchDataset(path_view, transform), range(progress.committed_rows, n_rows))
            loader = DataLoader(dataset, **loader_kwargs)
            iterator = batch = raw = embeddings = meta = None
            try:
                iterator = iter(loader)
                with torch.inference_mode():
                    for batch in iterator:
                        if is_vlm:
                            embeddings = model.encode_image_batch(batch)
                        else:
                            batch = batch.to(device, non_blocking=True)
                            if device.type == "cuda":
                                batch = batch.to(memory_format=torch.channels_last)
                            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=autocast_enabled):
                                raw = model(batch)
                            embeddings = raw.float().cpu().numpy()
                        embeddings = embeddings.astype(np.float32)
                        if embeddings.ndim != 2 or embeddings.shape[0] != len(batch) or embeddings.shape[1] < 1:
                            raise ValueError("Encoder batch shape violates row alignment")
                        if not np.isfinite(embeddings).all():
                            raise ValueError("Features contain NaN/Inf")
                        if normalize:
                            embeddings = normalize_l2(embeddings)
                        start = progress.committed_rows
                        meta = row_source.fetch(start, start+len(embeddings))
                        progress.commit(start, {"features": embeddings, **meta})
                        batch = raw = embeddings = meta = None
            finally:
                if iterator is not None and hasattr(iterator, "_shutdown_workers"):
                    iterator._shutdown_workers()
                if hasattr(path_view, "close"):
                    path_view.close()
                iterator = batch = raw = embeddings = meta = loader = dataset = None
            return progress.committed_rows

        def verify_source() -> None:
            try:
                if source_identity() != source_hash:
                    raise ValueError("Patch source or ordered metadata changed during encoding")
            finally:
                if hasattr(path_view, "close"):
                    path_view.close()

        run_with_oom_backoff(_run, batch_size, label="--batch-size", on_retry=progress.retry)
        progress.publish(attrs, validate_h5, verify_source=verify_source)
    return output_file


def encode_patches_streaming(
    patch_paths: list[str],
    output_path: str | Path,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    patch_ids: np.ndarray,
    model: nn.Module,
    device: torch.device,
    transform: Any,
    batch_size: int = 128,
    num_workers: int = 6,
    fp16: bool = True,
    normalize: bool = True,
    prefetch_factor: int | None = 4,
    slide_id: str | None = None,
    encoder: str | None = None,
) -> Path:
    """SỬA: preserve the array API with exact pre-conversion validation.

    Caller-supplied integer values are preserved in coords. An already
    rounded float32 input cannot recover a lost original integer; manifest
    callers must use ManifestIndex. No ID truncation or non-finite rows.
    """
    n_rows = len(patch_paths)
    if n_rows == 0:
        raise ValueError("No patches to encode")
    if not (len(x_coords) == len(y_coords) == len(patch_ids) == n_rows):
        raise ValueError(
            f"Row count mismatch going into streaming write: paths={n_rows} "
            f"x={len(x_coords)} y={len(y_coords)} patch_ids={len(patch_ids)}"
        )

    # SỬA: validate original values before float conversion also in the array API.
    coords = np.empty((n_rows, 2), dtype=np.int64)
    for axis, values in enumerate((x_coords, y_coords)):
        for row, value in enumerate(values):
            integer = _parse_coord(value, field="xy"[axis], slide="array", seq=row)
            if not _float32_exact(integer):
                raise SlideContractError("Coordinate not exactly representable as float32")
            coords[row, axis] = integer
    x_arr, y_arr = coords[:, 0].astype(np.float32), coords[:, 1].astype(np.float32)
    pid_s100 = _validated_ids_to_s100(patch_ids, n_rows=n_rows)
    row_source = _ArrayRowSource(x_arr, y_arr, pid_s100, coords)
    return _stream_encode(
        row_source,
        patch_paths,
        output_path,
        model,
        device,
        transform,
        batch_size=batch_size,
        num_workers=num_workers,
        fp16=fp16,
        normalize=normalize,
        prefetch_factor=prefetch_factor,
        slide_id=slide_id,
        encoder=encoder,
        scalar_attrs=None,
    )


def extract_features_for_slide(
    slide_id: str,
    patch_rows: list[dict[str, Any]] | None,
    output_path: str | Path,
    model: ResNetFeatureExtractor,
    device: torch.device,
    transform: Any,
    batch_size: int = 128,
    overwrite: bool = False,
    num_workers: int = 6,
    fp16: bool = True,
    normalize: bool = True,
    encoder_id: str = "resnet50",
    prefetch_factor: int | None = 4,
    *,
    plan: "SlidePlan | None" = None,  # MỚI (P11): disk-backed per-slide plan
    pin_memory: bool | None = None,
    persistent_workers: bool = True,
) -> None:
    """Extract features for all patches belonging to one slide.

    SỬA (P11): hai đường vào cùng chung ``_stream_encode`` core.
    * ``plan`` (đường production mới): rows đọc lazy từ ManifestIndex
      (disk-backed), metadata đã validate + phân loại lúc index/plan.
    * ``patch_rows`` (legacy list API, giữ nguyên cho tests/callers cũ):
      giờ đi qua CÙNG luật validate (FIX-C1 coords int gốc, FIX-C2 ids).
    """
    output_file = Path(output_path).expanduser().resolve()
    if output_file.exists() and not overwrite and not has_checkpoint(output_file):
        raise ValueError("Existing output requires explicit overwrite; no verified checkpoint")

    if plan is not None:
        # SỬA (P11 Draft_v3, C3/C3b): the production route reports filtered rows like the list route.
        if plan.dropped_rows:
            LOGGER.warning("Slide %s: dropped %d manifest rows without a path",
                           _pseudonym(slide_id), plan.dropped_rows)
        if "GENERATION_FP_NOT_UNIFORM" in plan.notes:
            LOGGER.warning("Slide %s: generation_fp is not uniform; patch_generation_fp attr omitted",
                           _pseudonym(slide_id))
        if plan.n_rows == 0:
            LOGGER.warning("No patches found for slide %s", _pseudonym(slide_id))
            return
        row_source = plan.row_source()
        try:
            _stream_encode(
                row_source,
                plan.path_view(),
                output_file,
                model,
                device,
                transform,
                batch_size=batch_size,
                num_workers=num_workers,
                fp16=fp16,
                normalize=normalize,
                prefetch_factor=prefetch_factor,
                slide_id=slide_id,
                encoder=encoder_id,
                scalar_attrs=plan.scalar_attrs,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers,
                overwrite=overwrite,
                provenance_attrs=plan.provenance_attrs,
            )
        finally:
            row_source._conn.close()
        LOGGER.info("Saved %d features for slide %s", plan.n_rows, _pseudonym(slide_id))
        return

    # Legacy list path -- filter once so features and coordinates cannot drift.
    assert patch_rows is not None
    valid_rows = [row for row in patch_rows if row.get("path")]
    if not valid_rows:
        LOGGER.warning("No patches found for slide %s", _pseudonym(slide_id))
        return
    if len(valid_rows) != len(patch_rows):
        LOGGER.warning(
            "Slide %s: dropped %d manifest rows without a path",
            _pseudonym(slide_id),
            len(patch_rows) - len(valid_rows),
        )

    n_rows = len(valid_rows)
    x_coords = np.empty(n_rows, dtype=np.float32)
    y_coords = np.empty(n_rows, dtype=np.float32)
    coords = np.empty((n_rows, 2), dtype=np.int64)
    pid_bytes: list[bytes] = []
    for i, row in enumerate(valid_rows):
        raw_x, raw_y = row.get("x"), row.get("y")
        # Legacy default: missing x/y were treated as 0.0.
        x = _parse_coord(0 if raw_x is None or raw_x == "" else raw_x, field="x", slide=slide_id, seq=i)
        y = _parse_coord(0 if raw_y is None or raw_y == "" else raw_y, field="y", slide=slide_id, seq=i)
        if not (_float32_exact(x) and _float32_exact(y)):
            raise SlideContractError(
                f"row {i}: coordinate not exactly representable as float32 (x={x}, y={y}); "
                f"refusing to round; slide={_pseudonym(slide_id)}"
            )
        coords[i, 0], coords[i, 1] = x, y
        x_coords[i], y_coords[i] = np.float32(x), np.float32(y)
        pid = _encode_patch_id(row.get("patch_id"), slide=slide_id, seq=i)
        pid_bytes.append(pid if pid is not None else _encode_patch_id(f"{slide_id}_{i:06d}", slide=slide_id, seq=i))
    seen: set[bytes] = set()
    for i, pid in enumerate(pid_bytes):
        if pid in seen:
            raise SlideContractError(f"duplicate patch_id at row {i}; slide={_pseudonym(slide_id)}")
        seen.add(pid)

    # Additive geometry metadata: scalar attr khi uniform, row dataset khi mixed.
    scalar_attrs: dict[str, Any] = {}
    row_geometry: dict[str, np.ndarray] = {}
    for column, attr, row_key in (
        ("level", "level", "row_level"),
        ("size", "patch_size", "row_size"),
        ("page", "page", "row_page"),
    ):
        values = [None if row.get(column) is None or row.get(column) == "" else
                  _parse_coord(row[column], field=column, slide=slide_id, seq=i)
                  for i, row in enumerate(valid_rows)]
        present = [v for v in values if v is not None]
        if (present and len(present) != n_rows) or (column == "size" and 0 in present):
            raise SlideContractError("Incomplete or invalid geometry")
        if len(present) == n_rows:
            if all(v == present[0] for v in present):
                scalar_attrs[attr] = int(present[0])
            else:
                arr = np.array(values, dtype=np.int64)
                row_geometry[row_key] = np.stack([arr, arr], axis=1) if column == "size" else arr
    roles = [row.get("source_role") for row in valid_rows]
    if any(roles) and (not all(roles) or any(role != roles[0] for role in roles)):
        raise SlideContractError("Incomplete or mixed source_role")
    if all(r is not None and r != "" for r in roles):
        if all(r == roles[0] for r in roles):
            scalar_attrs["source_role"] = str(roles[0])
    # MỚI (P11 Draft_v3, C4): same 03b provenance rules as ManifestIndex.plan_slide.
    for column in ("coord_space", "generation_fp"):
        values = [_text_cell(row.get(column), field=column, seq=i) for i, row in enumerate(valid_rows)]
        present = [value for value in values if value is not None]
        if len(present) == n_rows and len(set(present)) == 1:
            if column == "generation_fp":
                scalar_attrs["patch_generation_fp"] = present[0]
            elif present[0] in _P02_COORDINATE_SPACES:
                scalar_attrs["coordinate_space"] = present[0]
            else:
                scalar_attrs["manifest_coord_space"] = present[0]
        elif present and column == "coord_space":
            raise SlideContractError("Incomplete or mixed coord_space")
        elif present:
            LOGGER.warning("Slide %s: generation_fp is not uniform; patch_generation_fp attr omitted",
                           _pseudonym(slide_id))

    row_source = _ArrayRowSource(
        x_coords, y_coords, np.asarray(pid_bytes, dtype="S100"), coords, row_geometry
    )
    _stream_encode(
        row_source,
        [str(row["path"]) for row in valid_rows],
        output_file,
        model,
        device,
        transform,
        batch_size=batch_size,
        num_workers=num_workers,
        fp16=fp16,
        normalize=normalize,
        prefetch_factor=prefetch_factor,
        slide_id=slide_id,
        encoder=encoder_id,
        scalar_attrs=scalar_attrs,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        overwrite=overwrite,
        provenance_attrs={"dropped_rows": len(patch_rows) - n_rows},
    )
    LOGGER.info("Saved %d features for slide %s", n_rows, _pseudonym(slide_id))


# MỚI (P15): one common registry selector; legacy defaults remain available.
from src.kernel.job_selector import parse_stage_args, selected_job, selected_manifest_row, SelectorError

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Extract ResNet50 features for patches on the GPU")
    parser.add_argument("--manifest", default="data/manifests/patches.csv", help="Path to patch manifest")
    parser.add_argument("--feature-dir", default="data/features", help="Directory to save feature files")
    parser.add_argument("--backbone", choices=["resnet50", "auto", "conch", "plip", "biomedclip"], default="resnet50",
                        help="auto = CONCH, else PLIP, else BiomedCLIP; conch/plip/biomedclip give 512-d features in "
                             "the same space as that model's text tower (-> 07c zero-shot)")
    parser.add_argument("--model-id", default=None,
                        help="Checkpoint override: hf_hub:MahmoodLab/conch, a local checkpoints/conch/pytorch_model.bin, or vinid/plip")
    parser.add_argument("--embedding-space", choices=["contrastive", "mil"], default="contrastive",
                        help="CONCH only: contrastive = comparable with text prompts; mil = pre-projection features")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Compute device")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (halved automatically on CUDA OOM)")
    parser.add_argument("--num-workers", type=int, default=6, help="DataLoader workers for JPEG decode")
    parser.add_argument("--prefetch-factor", type=int, default=4,
                        help="DataLoader prefetch_factor per worker, only applied when --num-workers > 0 "
                             "(reduces GPU starvation when CPU JPEG decode is the bottleneck; default: %(default)s)")
    parser.add_argument("--no-fp16", dest="fp16", action="store_false", help="Disable fp16 autocast on CUDA")
    parser.add_argument("--slide-limit", type=int, default=None, help="Process only the first N slides (default: all)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing feature files if present")
    # MỚI (P11): vị trí SQLite index; mặc định <feature-dir>/.manifest_index.
    parser.add_argument("--manifest-index-dir", default=None,
                        help="Directory for the disk-backed manifest index "
                             "(default: <feature-dir>/.manifest_index)")
    # MỚI: bounded one-job process lifecycle; no reusable cohort model worker.
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ram-budget-gb", type=float, default=8.0)
    # MỚI (P11 Draft_v3, critic RD): the Windows job commit cap is not the sampled RSS budget.
    parser.add_argument("--job-commit-gb", type=float, default=None,
                        help="Windows job commit cap per slide job (default: --ram-budget-gb + "
                             "(1 + --num-workers) x 2 GB measured allowance per torch process)")
    parser.add_argument("--vram-budget-gb", type=float, default=None)
    parser.add_argument("--job-timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--child-index", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--child-seq", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--child-report", default=None, help=argparse.SUPPRESS)
    parser.set_defaults(fp16=True)
    return parse_stage_args(parser, '04')



# MỚI (P11 Draft_v3, critic RD): measured planning allowance for commit that a spawned
# Python+torch process holds beyond its resident set on Windows: import-only private
# bytes 1.28 GB (this remediation), loader worker 1.15-1.99 GB and main-process
# commit-RSS gap 1.63 GB (critic RD2/CP runs). Overridable by --job-commit-gb; it never
# changes model, batch, precision or rows.
_PROCESS_COMMIT_ALLOWANCE_GB = 2.0
_COMMIT_LIMIT_MARGIN = 64 * 1024**2
_EXCEPTION_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)(?::|\r?$)", re.MULTILINE)
_WINERROR = re.compile(r"\[WinError (\d{1,10})\]")
_ERRNO = re.compile(r"\[Errno (\d{1,10})\]")
_EXCEPTION_MODULES = ("torch", "h5py", "PIL", "sqlite3", "pickle", "_pickle", "numpy")


def _planned_commit_bytes(ram_budget_gb: float, num_workers: int) -> int:
    """Sampled RSS budget plus the allowance for the main process and each loader worker."""
    return int((ram_budget_gb + (1 + max(0, int(num_workers))) * _PROCESS_COMMIT_ALLOWANCE_GB) * 1024**3)


def _job_commit_limit(args: argparse.Namespace) -> int:
    """Job commit cap (bytes): explicit --job-commit-gb, else the planned allowance."""
    explicit = getattr(args, "job_commit_gb", None)
    if explicit is not None:
        return int(explicit * 1024**3)
    return _planned_commit_bytes(args.ram_budget_gb, args.num_workers)


def _known_exception(name: str) -> bool:
    """Allowlist: builtin exception classes or qualified names from known libraries."""
    import builtins
    if "." not in name:
        value = getattr(builtins, name, None)
        return isinstance(value, type) and issubclass(value, BaseException)
    return name.split(".", 1)[0] in _EXCEPTION_MODULES and name.rsplit(".", 1)[-1].endswith(("Error", "Exception"))


def _failure_signals(text: str) -> dict[str, list[Any]]:
    """MỚI (P11 Draft_v3, critic CP/DIAG): bounded, allowlisted tokens of a child stderr tail.

    Only known exception class names and numeric WinError/Errno codes survive;
    paths, messages and identifiers are discarded (project privacy rule).
    """
    names: list[str] = []
    for match in _EXCEPTION_LINE.finditer(text or ""):
        name = match.group(1)
        if len(name) <= 64 and name not in names and _known_exception(name):
            names.append(name)
        if len(names) >= 4:
            break

    def codes(pattern: re.Pattern[str]) -> list[int]:
        found: list[int] = []
        for match in pattern.finditer(text or ""):
            value = int(match.group(1))
            if value not in found:
                found.append(value)
            if len(found) >= 4:
                break
        return found

    return {"exceptions": names, "winerror": codes(_WINERROR), "errno": codes(_ERRNO)}


def _write_child_report(path: str | None, exc: BaseException) -> None:
    """MỚI (P11 Draft_v3): bounded failure class for the parent ledger; never message text."""
    if not path:
        return
    chain: list[str] = []
    current: BaseException | None = exc
    while current is not None and len(chain) < 4:
        chain.append(type(current).__name__[:64])
        current = current.__cause__ if current.__cause__ is not None else (
            None if current.__suppress_context__ else current.__context__)
    report = {"version": 1, "failure_class": chain[0], "failure_chain": chain[1:],
              "winerror": getattr(exc, "winerror", None) if isinstance(exc, OSError) else None,
              "errno": getattr(exc, "errno", None) if isinstance(exc, OSError) else None}
    target = Path(path)
    temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(report), encoding="utf-8")
        os.replace(temporary, target)
    except OSError:
        temporary.unlink(missing_ok=True)  # diagnostic only; the exit code still fails the job


def _read_child_report(path: Path) -> dict[str, Any]:
    """Parent side: accept only a small, well-typed report of this run's child."""
    try:
        if not path.is_file() or path.stat().st_size > 4096:
            return {}
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(report, dict) or report.get("version") != 1:
        return {}
    names = [report.get("failure_class"), *(report.get("failure_chain") or [])]
    if not all(isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name) for name in names):
        return {}
    result: dict[str, Any] = {"failure_class": names[0], "failure_chain": names[1:4]}
    for key in ("winerror", "errno"):
        if type(report.get(key)) is int:
            result[key] = report[key]
    return result


def _supervise(command: list[str], *, rss_limit: int, timeout: float,
               commit_limit: int | None = None) -> dict[str, Any]:
    """# SỬA (P15): common atomic Windows job-tree supervisor.

    SỬA (P11 Draft_v3): separate job commit cap; tails are still dropped, but a
    failure keeps allowlisted stderr signals and a commit-cap classification so
    a ledger FAILED record is diagnosable without raw text.
    """
    from src.kernel.process_supervisor import supervise
    result = supervise(command, rss_limit=rss_limit, timeout=timeout, commit_limit=commit_limit)
    result.pop("stdout_tail", None)
    stderr = result.pop("stderr_tail", "")
    limit = rss_limit if commit_limit is None else commit_limit
    result["commit_limit_bytes"] = limit
    if result["error"]:
        result["failure_signals"] = _failure_signals(stderr)
        result["commit_limit_reached"] = bool(result["error"] == "CHILD_FAILED"
                                              and result.get("peak_job_commit_bytes", 0) >= limit - _COMMIT_LIMIT_MARGIN)
        code = result.get("exitcode")
        if type(code) is int and code > 255:
            result["exitcode_hex"] = f"0x{code & 0xFFFFFFFF:08X}"
    return result


def _slide_command(args: argparse.Namespace, index: Path, seq: int) -> list[str]:
    """MỚI: child receives an index locator, never materialized metadata/model."""
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--child-index", str(index),
               "--child-seq", str(seq), "--feature-dir", str(Path(args.feature_dir).resolve()),
               "--backbone", args.backbone, "--device", args.device,
               "--embedding-space", args.embedding_space, "--batch-size", str(args.batch_size),
               "--num-workers", str(args.num_workers), "--prefetch-factor", str(args.prefetch_factor)]
    if args.model_id:
        command += ["--model-id", args.model_id]
    if not args.fp16:
        command.append("--no-fp16")
    if args.overwrite:
        command.append("--overwrite")
    if not args.persistent_workers:
        command.append("--no-persistent-workers")
    if args.pin_memory is not None:
        command.append("--pin-memory" if args.pin_memory else "--no-pin-memory")
    if args.vram_budget_gb is not None:
        command += ["--vram-budget-gb", str(args.vram_budget_gb)]
    return command


def run_cohort(args: argparse.Namespace) -> tuple[int, int]:
    """SỬA: sequential admission, fresh OS process per slide, bounded summaries.

    Only this parent appends to this run's TaskLedger. No process/model is
    reused between slides; no unbounded queue or failure list exists.
    """
    feature_dir = Path(args.feature_dir).resolve()
    feature_dir.mkdir(parents=True, exist_ok=True)
    index_dir = args.manifest_index_dir or feature_dir / ".manifest_index"
    index = ManifestIndex.open_or_build(args.manifest, index_dir)
    # MỚI (P11 Draft_v3, C9/C3): an empty cohort is a configuration failure, never a
    # silent success; rows without a slide are reported as a count (no identifiers).
    if not index.slide_count():
        index.close()
        raise ValueError("Manifest has no attributable slide rows")
    if index.unattributed_rows:
        LOGGER.warning("Manifest: %d rows with a missing or invalid slide_id were not attributed to any slide",
                       index.unattributed_rows)
    # MỚI (P11 Draft_v3, critic RD): commit cap and sampled RSS budget are separate limits.
    rss_limit = int(args.ram_budget_gb * 1024**3)
    commit_limit = _job_commit_limit(args)
    estimate = _planned_commit_bytes(args.ram_budget_gb, args.num_workers)
    if commit_limit < estimate:
        LOGGER.warning("Job commit cap %.1f GB is below the %.1f GB planning estimate for %d loader workers",
                       commit_limit / 1024**3, estimate / 1024**3, max(0, int(args.num_workers)))
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=index_dir))
    ledger = run_dir / "task_ledger.jsonl"
    succeeded = failed = attempted = 0
    try:
        for number, slide in enumerate(index.iter_slide_ids()):
            if args.slide_limit is not None and number >= args.slide_limit:
                break
            attempted += 1
            alias = _pseudonym(slide)
            task_ledger.record(alias, "PENDING", ledger, stage="04")
            try:
                plan = index.plan_slide(slide)
                if not plan.n_rows:
                    # SỬA (P15): P13 requires a RUNNING transition before DONE.
                    task_ledger.record(alias, "RUNNING", ledger, stage="04")
                    task_ledger.record(alias, "DONE", ledger, stage="04", outcome="NO_PATCHES",
                                       dropped_rows=plan.dropped_rows)
                    continue
                seq = index._conn.execute("SELECT first_seq FROM slides WHERE slide_id=?", (slide,)).fetchone()[0]
                task_ledger.record(alias, "RUNNING", ledger, stage="04", dropped_rows=plan.dropped_rows)
                report = run_dir / f"child-{seq}.json"
                result = _supervise(_slide_command(args, index.db_path, seq) + ["--child-report", str(report)],
                                    rss_limit=rss_limit, commit_limit=commit_limit, timeout=args.job_timeout_seconds)
                if result["error"]:
                    result.update(_read_child_report(report))
                    failed += 1
                    task_ledger.record(alias, "FAILED", ledger, stage="04", dropped_rows=plan.dropped_rows, **result)
                else:
                    succeeded += 1
                    task_ledger.record(alias, "DONE", ledger, stage="04", dropped_rows=plan.dropped_rows, **result)
            except Exception as exc:
                failed += 1
                task_ledger.record(alias, "FAILED", ledger, stage="04", error=type(exc).__name__)
                LOGGER.error("Slide %s failed: %s", alias, type(exc).__name__)
        summary = dict(version=1, slides_in_manifest=index.slide_count(), attempted=attempted, succeeded=succeeded,
                       failed=failed, unattributed_rows=index.unattributed_rows, rss_limit_bytes=rss_limit,
                       commit_limit_bytes=commit_limit)
        temporary = run_dir / "run_summary.json.tmp"
        temporary.write_text(json.dumps(summary, sort_keys=True), encoding="utf-8")
        os.replace(temporary, run_dir / "run_summary.json")
    finally:
        index.close()
    return succeeded, failed


def _run_slide(args: argparse.Namespace) -> None:
    """MỚI: exactly one slide owns this model, loader and output generation."""
    index = ManifestIndex(Path(args.child_index))
    try:
        row = index._conn.execute("SELECT slide_id FROM slides WHERE first_seq=?", (args.child_seq,)).fetchone()
        if row is None:
            raise ValueError("Unknown slide index key")
        slide = row[0]
        plan = index.plan_slide(slide)
    finally:
        index.close()
    output = Path(args.feature_dir).resolve() / _safe_slide_filename(slide)
    # Existing files require an explicit revision until P16 validates full
    # checkpoint + source-image lineage. File existence is not a resume proof.
    if output.exists() and not args.overwrite and not has_checkpoint(output):
        raise ValueError("Existing output requires --overwrite; lineage resume is not certified")
    if not plan.n_rows:
        if getattr(args, 'job_record', None):
            raise SelectorError('NO_PATCHES')
        return
    tune_backend()
    device = resolve_device(args.device)
    if device.type == "cuda" and args.vram_budget_gb is not None:
        total = torch.cuda.get_device_properties(device).total_memory
        # SỬA (P15): allocator API requires an explicit CUDA ordinal.
        ordinal = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_budget_gb * 1024**3 / total), ordinal)

    if args.backbone == "resnet50":
        model: Any = build_feature_extractor(device, fp16=args.fp16)
        transform = build_transform()
        encoder_id = "resnet50-imagenet"
        normalize = True
    else:
        kwargs = {"embedding_space": args.embedding_space} if args.backbone in {"conch", "auto"} else {}
        model = vlm.load_vlm(args.backbone, model_id=args.model_id, device=device, fp16=args.fp16, **kwargs)
        transform = model.preprocess          # each VLM ships its own normalization
        encoder_id = f"{model.provenance}:{args.embedding_space if model.name == 'conch' else 'contrastive'}"
        # contrastive embeddings are already unit-norm; CONCH MIL features must stay raw
        normalize = model.name != "conch" or args.embedding_space == "contrastive"
        if model.fallback_from:
            LOGGER.warning("Backbone fallback in effect -> %s (requested %s)", model.provenance, args.backbone)
        LOGGER.info("Backbone %s -> %d-d features", model.provenance, model.embedding_dim)

    extract_features_for_slide(slide, None, output, model, device, transform,
                               batch_size=args.batch_size, overwrite=args.overwrite,
                               num_workers=args.num_workers, fp16=args.fp16, normalize=normalize,
                               encoder_id=encoder_id, prefetch_factor=args.prefetch_factor, plan=plan,
                               pin_memory=args.pin_memory, persistent_workers=args.persistent_workers)


def _selected_manifest_index(args: argparse.Namespace) -> ManifestIndex:
    """# MỚI (P15): one content-index build per unchanged local manifest snapshot.

    This locator cache is selection metadata, never artifact completion proof.
    Atomic CSV generations and stat changes invalidate it; rows/formulas retain
    the P11 ManifestIndex contract. Children do not rehash N rows S times.
    """
    import json
    from src.kernel.ledger_store import _FileLock
    source = Path(args.manifest).resolve()
    def stamp(path: Path) -> list[int]:
        value = path.stat()
        return [value.st_size, value.st_mtime_ns, value.st_ctime_ns]
    before = stamp(source)
    index_dir = Path(args.manifest_index_dir or Path(args.feature_dir)/'.manifest_index').resolve()
    index_dir.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(json.dumps([str(source), before]).encode()).hexdigest()
    pointer = index_dir/f'p15-{cache_key}.json'
    with _FileLock(index_dir/'p15-build.lock', timeout_s=60):
        index = None
        if pointer.exists() and pointer.stat().st_size <= 4096:
            meta = json.loads(pointer.read_text(encoding='utf-8'))
            path = index_dir/meta['index']
            if path.parent == index_dir and path.exists() and stamp(path) == meta['stat']:
                try:
                    index = ManifestIndex(path)
                except ValueError:
                    index = None  # SỬA (P11 Draft_v3): an older index format is rebuilt, never reused
        if index is None:
            index = ManifestIndex.open_or_build(source, index_dir)
            if stamp(source) != before:
                index.close()
                raise SelectorError('Manifest changed during selection')
            from src.utils.artifact_transactions import atomic_write_json
            atomic_write_json(pointer, dict(index=index.db_path.name, stat=stamp(index.db_path)),
                              expected_sha256=file_sha256(pointer) if pointer.exists() else None)
        if stamp(source) != before:
            index.close()
            raise SelectorError('Manifest changed during selection')
        return index


def _main(args: argparse.Namespace) -> None:
    """SỬA: parent schedules jobs; only a single-slide child loads the encoder."""
    if (args.batch_size < 1 or args.num_workers < 0 or args.prefetch_factor < 1
            or not np.isfinite(args.ram_budget_gb) or args.ram_budget_gb <= 0
            or not np.isfinite(args.job_timeout_seconds) or args.job_timeout_seconds <= 0
            or (args.slide_limit is not None and args.slide_limit < 0)
            or (args.vram_budget_gb is not None and (not np.isfinite(args.vram_budget_gb) or args.vram_budget_gb <= 0))
            or (getattr(args, "job_commit_gb", None) is not None
                and (not np.isfinite(args.job_commit_gb) or args.job_commit_gb <= 0))):
        raise ValueError("Invalid resource/loader limits")
    selected = getattr(args, "job_record", None)
    if selected:
        if Path(selected["source"]).resolve() != Path(args.manifest).resolve():
            raise SelectorError("Selected manifest source mismatch")
        index = _selected_manifest_index(args)
        try:
            rows = index._conn.execute("SELECT first_seq FROM slides WHERE slide_id=? LIMIT 2", (selected["slide_id"],)).fetchall()
            if len(rows) != 1:
                raise SelectorError("Selector must match exactly one feature slide")
            args.child_index, args.child_seq = str(index.db_path), rows[0][0]
        finally:
            index.close()
        _run_slide(args)
        return
    if args.child_index is not None:
        try:
            _run_slide(args)
        except Exception as exc:
            LOGGER.error("Slide job failed: %s", type(exc).__name__)
            _write_child_report(getattr(args, "child_report", None), exc)  # MỚI (P11 Draft_v3)
            raise SystemExit(1) from None
    else:
        succeeded, failed = run_cohort(args)
        LOGGER.info("Feature files created: %d; slides failed: %d", succeeded, failed)
        if failed:
            raise SystemExit(1)



def main() -> None:
    """# MỚI: selected child owns exactly one job, including loader lifetime."""
    args = parse_args()
    with selected_job(args):
        _main(args)

if __name__ == "__main__":
    main()
