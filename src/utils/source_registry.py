"""# MỚI: Disk-backed input registry, immutable exports and source-bound jobs.

Discovery order is recorded; export order follows the legacy pathlib sort key.
No clinical identity is inferred. Generated metadata admission does not authorize
image computation. Consumers must validate a source generation before execution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Iterator, TextIO
import unicodedata

from .artifact_transactions import (
    ArtifactConflict, GenerationSnapshot, GenerationWriter, OutputOwner,
    atomic_write_csv, file_sha256, resolve_generation,
)
from .privacy import get_salt, pseudonymize
from .registry_probe import (SourceRejected, canonical_path, declared_companions, identity, local_path,
                             safe_stat, stable_digest, stat_record)

# SỬA (QC-02, 2026-11-10): + ".btf", the conventional BigTIFF extension (e.g. 10x microscope images);
# the probe/reader already classify TIFF by magic bytes. The policy fingerprint ("admission": 2) is NOT
# bumped: an extension only admits additional files, so a source set without any .btf keeps its
# verdicts and generations, and a set with one differs through its content set.
SUPPORTED_EXTENSIONS = frozenset({".tif", ".tiff", ".btf", ".svs", ".ndpi", ".mrxs", ".qptiff",
                                  ".bif", ".vms", ".vmu", ".png", ".jpg", ".jpeg"})
COMPANION_FORMATS = frozenset({".mrxs", ".vms", ".vmu"})
# MỚI (P04-F8, review LP-1): supported extensions a Hamamatsu VMS/VMU index can name.
VMS_IMAGE_COMPANION_EXTENSIONS = frozenset({".jpg", ".jpeg"})
REQUIRED_COLUMNS = ["slide_id", "wsi_path", "cohort", "stage", "grade", "os_time", "os_event"]
ALIAS_COLUMNS = ["source_id", "slide_id", "export_basename", "source_locator", "generation",
                 "patient_id", "patient_join_status"]


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


class RegistryDependencyMissing(RuntimeError):
    """# MỚI (P04-F9): fixed configuration error raised before a scan mutates state."""


def _require_psutil() -> Any:
    """# MỚI (P04-F9): the probe RSS guard needs psutil; fail as configuration, not per input."""
    try:
        import psutil
    except ImportError as exc:
        raise RegistryDependencyMissing("psutil is required by the registry probe RSS guard") from exc
    return psutil


def bounded_csv(path: Path, limit: int, required_any: set[str] | None = None, *,
                skip_blank: bool = False) -> Iterator[dict[str, str]]:
    """Limit the entire CSV logical record, including quoted multiline fields.

    # SỬA (P04-F7): ``skip_blank`` skips empty records as csv.DictReader does; the
    default keeps the strict shape check relied on by feature_source/04b callers.
    """
    with path.open(encoding="utf-8-sig", newline="") as handle:
        consumed = 0
        def lines() -> Iterator[str]:
            nonlocal consumed
            while True:
                line = handle.readline(limit + 1)
                if not line:
                    return
                consumed += len(line.encode("utf-8"))
                if consumed > limit:
                    raise SourceRejected("CSV_RECORD_LIMIT")
                yield line
        reader = csv.reader(lines(), strict=True)
        fields = next(reader, None)
        if not fields or len(fields) > 64 or len(set(fields)) != len(fields):
            raise SourceRejected("CSV_HEADER")
        if required_any and not required_any.intersection(fields):
            raise SourceRejected("CSV_HEADER")
        while True:
            consumed = 0
            values = next(reader, None)
            if values is None:
                return
            if skip_blank and not values:
                continue
            if len(values) != len(fields):
                raise SourceRejected("CSV_ROW_SHAPE")
            yield dict(zip(fields, values))


def legacy_dict_rows(handle: TextIO, limit: int) -> tuple[list[str], Iterator[tuple[dict[str, str | None], bool]]]:
    """# MỚI (P04-F4): legacy stage 01 clinical reader semantics plus a record byte bound.

    Mirrors ``csv.DictReader(open(path, encoding="utf-8", newline=""))`` of the
    legacy builder: the caller opens without BOM stripping; the dialect is
    non-strict; blank records are skipped; short rows are padded with ``None``;
    extra fields are dropped (DictReader ``restkey``); a repeated header name keeps
    the last value. Returns the header and ``(row, shape_matches_header)`` items.
    """
    consumed = 0

    def lines() -> Iterator[str]:
        nonlocal consumed
        while True:
            line = handle.readline(limit + 1)
            if not line:
                return
            consumed += len(line.encode("utf-8"))
            if consumed > limit:
                raise SourceRejected("CSV_RECORD_LIMIT")
            yield line

    reader = csv.reader(lines())
    fields = next(reader, None) or []

    def rows() -> Iterator[tuple[dict[str, str | None], bool]]:
        nonlocal consumed
        while True:
            consumed = 0
            values = next(reader, None)
            if values is None:
                return
            if not values:
                continue
            row: dict[str, str | None] = dict(zip(fields, values))
            for key in fields[len(values):]:
                row[key] = None
            yield row, len(values) == len(fields)

    return fields, rows()


def legacy_sort_key(path: Path) -> bytes:
    """SQLite BLOB ordering matches pathlib components (lower, not casefold, on Windows)."""
    parts = (part.lower() if os.name == "nt" else part for part in path.parts)
    return b"\0".join(part.encode("utf-8") for part in parts)


def slide_key(value: str) -> str:
    """Conservative portable filename collision key; the legacy ID stays unchanged."""
    return unicodedata.normalize("NFC", value).casefold()


def _valid_id(value: str) -> bool:
    reserved = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
    return bool(value and value not in {".", ".."} and value[-1] not in " ."
                and len(value.encode("utf-8")) <= 240 and not any(ord(c) < 32 or c in '<>:"/\\|?*' for c in value)
                and value.split(".")[0].casefold() not in reserved)


@dataclass(frozen=True)
class RegistryPolicy:
    """Explicit execution budgets; configuration can be supplied by load_config()."""
    batch_size: int = 512
    sqlite_cache_kib: int = 4096
    database_max_bytes: int = 16 * 1024**3
    hash_block_bytes: int = 1024 * 1024
    metadata_max_bytes: int = 1024 * 1024
    max_pages: int = 4096
    stable_seconds: float = 0.05
    probe_timeout_s: float = 300.0
    probe_rss_mb: int = 512
    recursive: bool = False

    def __post_init__(self) -> None:
        for name in ("batch_size", "sqlite_cache_kib", "database_max_bytes", "hash_block_bytes",
                     "metadata_max_bytes", "max_pages", "probe_rss_mb"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError("Positive integral registry budget required")
        if self.batch_size > 8192 or self.metadata_max_bytes > 16 * 1024**2 or self.hash_block_bytes > 16 * 1024**2:
            raise ValueError("Registry buffer budget exceeds policy cap")
        if self.database_max_bytes < 256 * 1024 or type(self.recursive) is not bool:
            raise ValueError("Registry database minimum is 256 KiB; recursive must be bool")
        for name in ("stable_seconds", "probe_timeout_s"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError("Positive finite registry time budget required")

    @property
    def fingerprint(self) -> str:
        return _hash({"version": 1, "policy": asdict(self), "sort_platform": os.name,
                      "identity": "physical+full-sha256", "links": "deny-all-ancestors",
                      "collision": "NFC-casefold-fail", "probe": "header-only-v2",
                      # SỬA (P04 Draft_v3): admission rules changed (F1/F5/F7/F8, review LP-4/SP-1).
                      "admission": 2})


_SCHEMA = """
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, state TEXT NOT NULL, policy TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sources(
 seq INTEGER PRIMARY KEY, source_id TEXT NOT NULL UNIQUE, identity TEXT NOT NULL UNIQUE,
 locator TEXT NOT NULL, sort_key BLOB NOT NULL, slide_id TEXT NOT NULL, slide_key TEXT NOT NULL,
 explicit_id INTEGER NOT NULL, patient_id TEXT, mapping_conflict INTEGER NOT NULL DEFAULT 0,
 seen_run INTEGER NOT NULL, discovery_seq INTEGER NOT NULL, state TEXT NOT NULL,
 metadata TEXT NOT NULL, generation TEXT, verification TEXT NOT NULL, policy TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS source_order ON sources(seen_run,state,sort_key,source_id);
CREATE INDEX IF NOT EXISTS source_scan_seq ON sources(seen_run,seq);
CREATE INDEX IF NOT EXISTS source_state_seq ON sources(seen_run,state,seq);
CREATE INDEX IF NOT EXISTS source_slide ON sources(slide_key);
CREATE INDEX IF NOT EXISTS source_locator ON sources(locator);
CREATE TABLE IF NOT EXISTS aliases(locator TEXT PRIMARY KEY, source_id TEXT NOT NULL, seen_run INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS dependencies(source_id TEXT NOT NULL, locator TEXT NOT NULL,
 identity TEXT, proof TEXT, PRIMARY KEY(source_id,locator));
CREATE INDEX IF NOT EXISTS dependency_locator ON dependencies(locator);
CREATE INDEX IF NOT EXISTS dependency_identity ON dependencies(identity);
CREATE TABLE IF NOT EXISTS context_owners(source_id TEXT PRIMARY KEY,locator TEXT NOT NULL,seen_run INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS context_parents(id INTEGER PRIMARY KEY,locator TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS frontier(id INTEGER PRIMARY KEY, locator TEXT NOT NULL, owner TEXT NOT NULL,
 recursive INTEGER NOT NULL, done INTEGER NOT NULL DEFAULT 0, UNIQUE(locator,owner));
CREATE INDEX IF NOT EXISTS frontier_pending ON frontier(done,id);
CREATE TABLE IF NOT EXISTS visited(identity TEXT NOT NULL, owner TEXT NOT NULL, PRIMARY KEY(identity,owner));
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL, source_id TEXT NOT NULL,
 code TEXT NOT NULL, kind TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS event_run ON events(run_id,kind,id);
CREATE TABLE IF NOT EXISTS clinical(slide_id TEXT PRIMARY KEY, payload TEXT NOT NULL, patient_id TEXT,
 patient_conflict INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS jobs(job_id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(source_id),
 generation TEXT NOT NULL, profile TEXT NOT NULL, state TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS job_source ON jobs(source_id);
CREATE TABLE IF NOT EXISTS features(source_id TEXT NOT NULL REFERENCES sources(source_id), profile TEXT NOT NULL,
 job_id TEXT NOT NULL REFERENCES jobs(job_id), generation TEXT NOT NULL, locator TEXT NOT NULL,
 sha256 TEXT NOT NULL, PRIMARY KEY(source_id,profile));
"""


class SourceRegistry:
    """Single mutation owner; partial scans are resumable by full idempotent rescan."""

    def __init__(self, path: str | Path, policy: RegistryPolicy | None = None, *, salt: bytes | None = None) -> None:
        self.path = local_path(path)
        self.policy = policy or RegistryPolicy()
        self.policy_hash = self.policy.fingerprint
        self.salt = salt if salt is not None else get_salt(Path(__file__).resolve().parents[2])
        self.db: sqlite3.Connection
        self.run_id = 0
        self._pending = 0
        self._discovery_seq = 0
        self.owner = OutputOwner(self.path.with_name(self.path.name + ".owner.lock"))

    def __enter__(self) -> SourceRegistry:
        self.owner.__enter__()
        try:
            self.db = sqlite3.connect(self.path)
            self.db.row_factory = sqlite3.Row
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.execute("PRAGMA journal_mode=DELETE")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA temp_store=FILE")
            self.db.execute("PRAGMA mmap_size=0")
            self.db.execute(f"PRAGMA cache_size=-{self.policy.sqlite_cache_kib}")
            self.db.execute(f"PRAGMA max_page_count={self.policy.database_max_bytes // 4096}")
            self.db.executescript(_SCHEMA)
            key_check = self._alias("registry-key-check-v1")
            saved_key = self.db.execute("SELECT value FROM settings WHERE key='privacy_key_check'").fetchone()
            if saved_key and saved_key[0] != key_check:
                raise ValueError("REGISTRY_KEY_MISMATCH")
            if not saved_key:
                # Also check populated pre-key-check draft indexes before migration.
                existing = self.db.execute("SELECT identity,source_id FROM sources LIMIT 1").fetchone()
                if existing and self._alias(existing[0]) != existing[1]:
                    raise ValueError("REGISTRY_KEY_MISMATCH")
                self.db.execute("INSERT INTO settings VALUES('privacy_key_check',?)", (key_check,))
                self.db.commit()
            version = self.db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise ValueError("Unsupported registry schema")
            self.db.execute("PRAGMA user_version=1")
            latest = self.db.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1").fetchone()
            self.run_id = latest[0] if latest else 0
            return self
        except BaseException:
            if hasattr(self, "db"):
                self.db.close()
            self.owner.__exit__()
            raise

    def __exit__(self, *args: Any) -> None:
        self.db.close()  # an uncommitted batch rolls back; committed batches survive
        self.owner.__exit__()

    def begin_scan(self) -> int:
        """Mark previous unfinished scan interrupted; exports remain pinned separately."""
        self.db.execute("UPDATE runs SET state='INTERRUPTED' WHERE state='SCANNING'")
        cur = self.db.execute("INSERT INTO runs(state,policy) VALUES('SCANNING',?)", (self.policy_hash,))
        self.run_id = int(cur.lastrowid)
        for table in ("frontier", "visited", "clinical", "context_parents"):
            self.db.execute(f"DELETE FROM {table}")
        self.db.commit()
        self._discovery_seq = self._pending = 0
        return self.run_id

    def _tick(self) -> None:
        self._pending += 1
        if self._pending >= self.policy.batch_size:
            self.db.commit()
            self._pending = 0

    def event(self, source_id: str, code: str, kind: str = "rejected") -> None:
        """Store fixed codes/pseudonyms, never exception strings with input identifiers."""
        self.db.execute("INSERT INTO events(run_id,source_id,code,kind) VALUES(?,?,?,?)",
                        (self.run_id, source_id, code, kind))
        self._tick()

    def _alias(self, value: Any) -> str:
        return pseudonymize(value, salt=self.salt, prefix="SRC", length=64)

    def upsert_records(self, records: Iterable[dict[str, Any]]) -> int:
        """Production admission API for bounded metadata streams; no hidden list.

        External metadata rows stay unverified for computation. Only filesystem
        inspection below promotes verification to content_sha256.
        """
        if not self.run_id or self.db.execute("SELECT state FROM runs WHERE id=?", (self.run_id,)).fetchone()[0] != "SCANNING":
            raise ValueError("Begin a scan before admission")
        count = 0
        for record in records:
            self._upsert(record)
            count += 1
        self.db.commit()
        self._pending = 0
        return count

    def _upsert(self, record: dict[str, Any]) -> str:
        locator = local_path(record["source_locator"])
        source_identity = str(record["identity"])
        source_id = self._alias(source_identity)
        slide_id = str(record.get("slide_id") or locator.stem)
        patient = record.get("patient_id") or None
        if any(len(str(value).encode("utf-8")) > 32768 for value in (locator, source_identity, slide_id, patient)):
            raise SourceRejected("RECORD_FIELD_LIMIT")
        explicit = bool(record.get("explicit_id", False))
        metadata = _json(record.get("metadata", {}))
        if len(metadata.encode("utf-8")) > self.policy.metadata_max_bytes:
            raise SourceRejected("METADATA_LIMIT")
        self._discovery_seq += 1
        key = legacy_sort_key(locator)
        old = self.db.execute("SELECT * FROM sources WHERE identity=?", (source_identity,)).fetchone()
        conflict = 0
        if old and old["seen_run"] == self.run_id:
            conflict = old["mapping_conflict"] or bool(patient and old["patient_id"] and patient != old["patient_id"])
            conflict |= bool(explicit and old["explicit_id"] and slide_id != old["slide_id"])
            if old["explicit_id"] and not explicit:
                slide_id, explicit = old["slide_id"], True
            patient = patient or old["patient_id"]
            if (old["sort_key"], old["locator"]) < (key, str(locator)):
                if not explicit:
                    slide_id = old["slide_id"]
                key, locator = old["sort_key"], Path(old["locator"])
        state = record.get("state", "READY")
        if not _valid_id(slide_id):
            state = "INVALID_ID"
        sequence = old["discovery_seq"] if old and old["seen_run"] == self.run_id else self._discovery_seq
        values = (source_id, source_identity, str(locator), key, slide_id, slide_key(slide_id), int(explicit),
                  patient, int(conflict), self.run_id, sequence, state, metadata,
                  record.get("generation"), "unverified_metadata", self.policy_hash)
        self.db.execute("""INSERT INTO sources(source_id,identity,locator,sort_key,slide_id,slide_key,explicit_id,
            patient_id,mapping_conflict,seen_run,discovery_seq,state,metadata,generation,verification,policy)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(identity) DO UPDATE SET
            locator=excluded.locator,sort_key=excluded.sort_key,slide_id=excluded.slide_id,slide_key=excluded.slide_key,
            explicit_id=excluded.explicit_id,patient_id=excluded.patient_id,mapping_conflict=excluded.mapping_conflict,
            seen_run=excluded.seen_run,discovery_seq=excluded.discovery_seq,state=excluded.state,
            metadata=excluded.metadata,generation=excluded.generation,verification=excluded.verification,policy=excluded.policy""", values)
        self.db.execute("INSERT INTO aliases VALUES(?,?,?) ON CONFLICT(locator) DO UPDATE SET source_id=excluded.source_id,seen_run=excluded.seen_run",
                        (str(local_path(record["source_locator"])), source_id, self.run_id))
        self._tick()
        return source_id

    def _reject(self, source_id: str, reason: str) -> None:
        changed = self.db.execute("UPDATE sources SET state=? WHERE source_id=? AND seen_run=?", (reason, source_id, self.run_id)).rowcount
        self.db.execute("UPDATE jobs SET state='INVALIDATED' WHERE source_id=?", (source_id,))
        self.event(source_id, reason, "rejected" if changed else "audit")

    def _dependency(self, owner: str, path: Path) -> None:
        try:
            physical = identity(path)
        except (OSError, SourceRejected):
            physical = None  # preserve missing locator so hashing rejects the entrypoint
        self.db.execute("INSERT INTO dependencies VALUES(?,?,?,NULL) ON CONFLICT(source_id,locator) DO UPDATE SET identity=excluded.identity,proof=NULL",
                        (owner, str(path), physical))
        self._tick()

    def _enqueue(self, path: Path, owner: str = "", recursive: bool | None = None) -> None:
        self.db.execute("INSERT OR IGNORE INTO frontier(locator,owner,recursive) VALUES(?,?,?)",
                        (str(path), owner, int(self.policy.recursive if recursive is None else recursive)))
        self._tick()

    def _candidate(self, path: Path, mapping: dict[str, Any] | None = None, *, canonical: bool = False) -> None:
        try:
            info = safe_stat(path)
            if canonical:
                path = canonical_path(path, info)  # MỚI (P04-F5): manifest-supplied spelling
            if not stat.S_ISREG(info.st_mode):
                raise SourceRejected("NOT_REGULAR_FILE")
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise SourceRejected("UNSUPPORTED_EXTENSION")
            self._upsert({"source_locator": str(path), "identity": identity(path, info), "state": "DISCOVERED", **(mapping or {})})
        except (OSError, SourceRejected, ValueError) as exc:  # SỬA (review SP-2): NUL path = one input
            self.event(self._alias(str(path)), str(exc) if isinstance(exc, SourceRejected) else type(exc).__name__)

    def _walk(self) -> None:
        """One scandir handle at a time; directory frontier and cycles live on disk."""
        while True:
            row = self.db.execute("SELECT * FROM frontier WHERE done=0 ORDER BY id LIMIT 1").fetchone()
            if row is None:
                break
            path, owner = Path(row["locator"]), row["owner"]
            try:
                info = safe_stat(path)
                if not stat.S_ISDIR(info.st_mode):
                    raise SourceRejected("MISSING_COMPANION_DIRECTORY" if owner else "NOT_DIRECTORY")
                inserted = self.db.execute("INSERT OR IGNORE INTO visited VALUES(?,?)", (identity(path, info), owner)).rowcount
                if inserted:
                    with os.scandir(path) as entries:
                        for entry in entries:
                            target = Path(entry.path)
                            try:
                                item = entry.stat(follow_symlinks=False)
                                if stat.S_ISLNK(item.st_mode) or getattr(item, "st_file_attributes", 0) & 0x400:
                                    # SỬA (P04 review LP-4): a link that can never be walked or admitted
                                    # (non-recursive directory, unsupported suffix) is denied as audit only.
                                    if not owner and not row["recursive"] and (
                                            stat.S_ISDIR(item.st_mode) or target.suffix.lower() not in SUPPORTED_EXTENSIONS):
                                        self.event(self._alias(str(target)), "LINK_OR_REPARSE_SKIPPED", "audit")
                                        continue
                                    raise SourceRejected("LINK_OR_REPARSE")
                                if stat.S_ISDIR(item.st_mode):
                                    if row["recursive"]:
                                        self._enqueue(target, owner, True)
                                elif owner:
                                    self._dependency(owner, target)
                                elif target.suffix.lower() in SUPPORTED_EXTENSIONS:
                                    self._candidate(target)
                            except (OSError, SourceRejected) as exc:
                                code = str(exc) if isinstance(exc, SourceRejected) else type(exc).__name__
                                if owner:
                                    self._reject(owner, code)
                                else:
                                    self.event(self._alias(str(target)), code)
            except (OSError, SourceRejected) as exc:
                code = str(exc) if isinstance(exc, SourceRejected) else type(exc).__name__
                if owner:
                    self._reject(owner, code)
                else:
                    self.event(self._alias(str(path)), code)
            self.db.execute("UPDATE frontier SET done=1 WHERE id=?", (row["id"],))
            self._tick()

    def _manifest(self, path: Path) -> None:
        safe_stat(path)
        before = stable_digest(path, self.policy.stable_seconds, self.policy.hash_block_bytes)
        required = {"wsi_path", "source_locator"}
        # MỚI (P04-F7): validate the whole manifest structure before admitting any row,
        # so a malformed manifest is one rejected input, never a published row prefix.
        # Blank records are skipped as csv.DictReader does.
        for _ in bounded_csv(path, self.policy.metadata_max_bytes, required, skip_blank=True):
            pass
        try:
            for row in bounded_csv(path, self.policy.metadata_max_bytes, required, skip_blank=True):
                if not (required & set(row)):
                    raise SourceRejected("MANIFEST_HEADER")
                locator = row.get("wsi_path") or row.get("source_locator")
                if not locator or "\x00" in locator:  # SỬA (review SP-2): NUL row = row-level event
                    self.event(self._alias(str(path)), "MANIFEST_ROW")
                    continue
                self._candidate(local_path(locator, path.parent), {
                    "slide_id": row.get("slide_id"), "explicit_id": bool(row.get("slide_id")),
                    "patient_id": row.get("patient_id")}, canonical=True)
            after = stable_digest(path, self.policy.stable_seconds, self.policy.hash_block_bytes)
        except (OSError, ValueError, csv.Error) as exc:
            # SỬA (review AP-2): once rows are admitted, any read/parse/verify failure of the
            # validated manifest aborts like a change; a row prefix is never published.
            raise SourceRejected("MANIFEST_CHANGED") from exc
        if after != before:
            # Cannot safely attribute partial manifest membership: abort scan, keep old export.
            raise SourceRejected("MANIFEST_CHANGED")

    def scan(self, inputs: Iterable[str | Path]) -> None:
        """Discover all aliases/companions before any slide is admitted."""
        _require_psutil()  # MỚI (P04-F9): configuration error before begin_scan() mutates scan state
        self.begin_scan()
        # MỚI (P04-F8): parent directories whose VMS/VMU index could not be read.
        self.db.execute("DROP TABLE IF EXISTS temp.fail_closed_parents")
        self.db.execute("CREATE TEMP TABLE fail_closed_parents(locator TEXT PRIMARY KEY)")
        for value in inputs:
            path = local_path(value)
            try:
                info = safe_stat(path)
                path = canonical_path(path, info)  # MỚI (P04-F5): legacy resolve() spelling
                if stat.S_ISDIR(info.st_mode):
                    self._enqueue(path)
                elif path.suffix.lower() == ".csv":
                    self._manifest(path)
                else:
                    self._candidate(path)
            except (OSError, SourceRejected, csv.Error, UnicodeError) as exc:
                if isinstance(exc, SourceRejected) and str(exc) == "MANIFEST_CHANGED":
                    raise
                self.event(self._alias(str(path)), str(exc) if isinstance(exc, SourceRejected) else type(exc).__name__)
        self._walk()
        # Stale dependency sets are replaced only for members of this scan.
        self.db.execute("DELETE FROM dependencies WHERE source_id IN (SELECT source_id FROM sources WHERE seen_run=?)", (self.run_id,))
        for source in self._source_pages(state=None):
            path = Path(source["locator"])
            self._dependency(source["source_id"], path)
            if path.suffix.lower() in COMPANION_FORMATS:
                if path.suffix.lower() == ".mrxs":
                    self._enqueue(path.with_suffix(""), source["source_id"], True)
                try:
                    for companion in declared_companions(path, self.policy.metadata_max_bytes):
                        self._dependency(source["source_id"], companion)
                except (OSError, SourceRejected) as exc:
                    self._reject(source["source_id"], str(exc) if isinstance(exc, SourceRejected) else type(exc).__name__)
                    self._fail_closed(path)  # MỚI (P04-F8)
        self._discover_companion_context()
        self._walk()
        # File/folder/manifest modes share the same physical-dependency exclusion.
        self.db.execute("""UPDATE sources SET state='COMPANION' WHERE seen_run=? AND EXISTS(
            SELECT 1 FROM dependencies d JOIN sources owner ON owner.source_id=d.source_id
            WHERE owner.seen_run=? AND d.source_id!=sources.source_id AND
            (d.locator=sources.locator OR d.identity=sources.identity))""", (self.run_id, self.run_id))
        for source in self._source_pages(state=None):
            implicit = self.db.execute("""SELECT 1 FROM dependencies d JOIN context_owners c ON c.source_id=d.source_id
                WHERE c.seen_run=? AND (d.locator=? OR d.identity=?) LIMIT 1""",
                (self.run_id, source["locator"], source["identity"])).fetchone()
            if implicit and source["state"] != "COMPANION":
                self._reject(source["source_id"], "COMPANION_ENTRYPOINT_REQUIRED")
        # MỚI (P04-F8): JPEG members beside an unusable VMS/VMU index fail closed.
        if self.db.execute("SELECT 1 FROM temp.fail_closed_parents LIMIT 1").fetchone():
            for source in self._source_pages(state="DISCOVERED"):
                locator = Path(source["locator"])
                if locator.suffix.lower() in VMS_IMAGE_COMPANION_EXTENSIONS and self.db.execute(
                        "SELECT 1 FROM temp.fail_closed_parents WHERE locator=?", (str(locator.parent),)).fetchone():
                    self._reject(source["source_id"], "COMPANION_INDEX_UNREADABLE")
        # MỚI: probe only after every dependency set is final; later _dependency
        # calls reset proofs to NULL and would invalidate the job checks.
        for source in self._source_pages(state="DISCOVERED"):
            self.inspect_source(source["source_id"])
        self.db.commit()

    def _fail_closed(self, entrypoint: Path) -> None:
        """# MỚI (P04-F8): an unusable VMS/VMU index hides which siblings are companions.

        Hamamatsu VMS/VMU image, map and macro companions are JPEG files of any stem
        in the same directory (openslide.org/formats/hamamatsu), so only same-directory
        JPEG members fail closed. SỬA (review LP-1): legacy formats (.svs/.tif/.png...)
        are never companions of a VMS/VMU index and stay admitted. MRXS companions stay
        inside the same-stem tree, which is walked even when Slidedat.ini fails.
        """
        if entrypoint.suffix.lower() in {".vms", ".vmu"}:
            self.db.execute("INSERT OR IGNORE INTO temp.fail_closed_parents VALUES(?)", (str(entrypoint.parent),))

    def _discover_companion_context(self) -> None:
        """Recognize unselected entrypoints without adding them to slide membership.

        VMS/VMU sibling indexes are read once per parent directory. MRXS ancestor
        trees are recognized by Slidedat.ini plus the matching sibling entrypoint.
        Context indexes do not authorize decoding or silently select more slides.
        """
        def add(path: Path) -> None:
            try:
                source_id = self._alias(identity(path))
                if self.db.execute("SELECT 1 FROM sources WHERE source_id=? AND seen_run=?", (source_id, self.run_id)).fetchone():
                    return
                old = self.db.execute("SELECT seen_run FROM context_owners WHERE source_id=?", (source_id,)).fetchone()
                if old and old[0] == self.run_id:
                    return
                self.db.execute("INSERT INTO context_owners VALUES(?,?,?) ON CONFLICT(source_id) DO UPDATE SET locator=excluded.locator,seen_run=excluded.seen_run",
                                (source_id, str(path), self.run_id))
                self.db.execute("DELETE FROM dependencies WHERE source_id=?", (source_id,))
                if path.suffix.lower() == ".mrxs":
                    self._enqueue(path.with_suffix(""), source_id, True)
                for companion in declared_companions(path, self.policy.metadata_max_bytes):
                    self._dependency(source_id, companion)
            except (OSError, SourceRejected):
                self.event(self._alias(str(path)), "COMPANION_CONTEXT_INCOMPLETE", "audit")
                self._fail_closed(path)  # MỚI (P04-F8)
        for source in self._source_pages(state=None):
            path = Path(source["locator"])
            self.db.execute("INSERT OR IGNORE INTO context_parents(locator) VALUES(?)", (str(path.parent),))
            for parent in path.parents:
                if (parent / "Slidedat.ini").is_file():
                    entry = parent.with_name(parent.name + ".mrxs")
                    if entry.is_file():
                        add(entry)
            self._tick()
        last = 0
        while True:
            row = self.db.execute("SELECT id,locator FROM context_parents WHERE id>? ORDER BY id LIMIT 1", (last,)).fetchone()
            if row is None:
                break
            last = row[0]
            try:
                safe_stat(Path(row[1]))
                with os.scandir(row[1]) as entries:
                    for entry in entries:
                        # SỬA (review AP-4): a directory named *.vms/*.mrxs is not an index.
                        if Path(entry.path).suffix.lower() in COMPANION_FORMATS and not entry.is_dir(follow_symlinks=False):
                            add(Path(entry.path))
            except (OSError, SourceRejected):
                # Cannot establish whether sibling images are companions: fail closed for this parent.
                self.db.execute("UPDATE sources SET state='COMPANION_CONTEXT_UNREADABLE' WHERE seen_run=? AND locator IN (SELECT locator FROM aliases WHERE seen_run=?) AND source_id IN (SELECT source_id FROM sources WHERE seen_run=?)",
                                (-1, -1, -1))  # no broad mutation; reject exact parent members below
                for source in self._source_pages(state=None):
                    if Path(source["locator"]).parent == Path(row[1]):
                        self._reject(source["source_id"], "COMPANION_CONTEXT_UNREADABLE")

    def _source_pages(self, state: str | None = "READY") -> Iterator[dict[str, Any]]:
        last = 0
        while True:
            where, params = "seen_run=? AND seq>?", [self.run_id, last]
            if state is not None:
                where += " AND state=?"
                params.append(state)
            rows = self.db.execute(f"SELECT * FROM sources WHERE {where} ORDER BY seq LIMIT ?", (*params, self.policy.batch_size)).fetchall()
            if not rows:
                return
            for row in rows:
                last = row["seq"]
                yield dict(row)

    def inspect_source(self, source_id: str) -> bool:
        """Sequential subprocess per source; bounded output files and sampled RSS guard."""
        psutil = _require_psutil()  # SỬA (P04-F9)
        from src.kernel.task_ledger import record as ledger_record
        source = self.lookup_source(source_id, ready=False)
        if source is None:
            raise KeyError(source_id)
        self.db.commit()  # worker opens a committed read-only dependency index
        ledger = self.path.with_suffix(".task_ledger.jsonl")
        job_id = self._alias("probe:" + source_id + ":" + str(self.run_id))
        ledger_record(job_id, "RUNNING", ledger_path=ledger)
        work = Path(tempfile.mkdtemp(prefix=".probe-", dir=self.path.parent))
        child: subprocess.Popen[bytes] | None = None
        try:
            request = {"database": str(self.path), "source_id": source_id,
                       "locator": source["locator"], "policy": asdict(self.policy)}
            (work / "request.json").write_text(_json(request), encoding="utf-8")
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            child = subprocess.Popen([sys.executable, "-B", "-m", "src.utils.registry_probe", str(work / "request.json")],
                                     cwd=Path(__file__).resolve().parents[2], env=env,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            started = time.monotonic()
            proc = psutil.Process(child.pid)
            peak = 0
            reason = None
            while child.poll() is None:
                try:
                    peak = max(peak, sum(p.memory_info().rss for p in [proc, *proc.children(recursive=True)] if p.is_running()))
                except psutil.Error:
                    pass
                if peak > self.policy.probe_rss_mb * 1024**2:
                    reason = "PROBE_RSS_LIMIT"
                elif time.monotonic() - started > self.policy.probe_timeout_s:
                    reason = "PROBE_TIMEOUT"
                if reason:
                    child.kill()
                    child.wait(timeout=10)
                    break
                time.sleep(0.02)
            result_path = work / "result.json"
            if reason or child.returncode != 0 or not result_path.exists():
                raise SourceRejected(reason or "PROBE_CRASH")
            if result_path.stat().st_size > self.policy.metadata_max_bytes:
                raise SourceRejected("METADATA_LIMIT")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result["status"] != "OK":
                raise SourceRejected(result["reason"])
            with (work / "fingerprints.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    proof = json.loads(line)
                    # MỚI (review SP-1): the hashed file must be the one identified at discovery.
                    known = self.db.execute("SELECT identity FROM dependencies WHERE source_id=? AND locator=?",
                                            (source_id, proof["locator"])).fetchone()
                    if ((proof["locator"] == source["locator"] and proof["identity"] != source["identity"])
                            or (known and known[0] is not None and known[0] != proof["identity"])):
                        raise SourceRejected("SOURCE_CHANGED")
                    self.db.execute("UPDATE dependencies SET identity=?,proof=? WHERE source_id=? AND locator=?",
                                    (proof["identity"], _json(proof), source_id, proof["locator"]))
                    self._tick()
            generation = _hash({"contents": result["content_set_sha256"], "policy": self.policy.fingerprint})
            metadata = {**result["metadata"], "file_size": safe_stat(Path(source["locator"])).st_size,
                        "probe_pid": result["pid"], "probe_pid_created_ns": result.get("pid_created_ns"),
                        "probe_peak_sampled_tree_rss": peak,
                        "content_set_sha256": result["content_set_sha256"]}
            self.db.execute("UPDATE sources SET state='READY',metadata=?,generation=?,verification='content_sha256' WHERE source_id=?",
                            (_json(metadata), generation, source_id))
            ledger_record(job_id, "DONE", ledger_path=ledger, worker_pid=result["pid"], peak_rss=peak)
            self.db.commit()
            return True
        except (SourceRejected, OSError) as exc:
            code = str(exc) if isinstance(exc, SourceRejected) else type(exc).__name__
            self._reject(source_id, code)
            ledger_record(job_id, "FAILED", ledger_path=ledger, reason=code)
            self.db.commit()
            return False
        finally:
            if child is not None and child.poll() is None:
                child.kill()
                child.wait(timeout=10)
            shutil.rmtree(work)  # unique invocation-owned directory, never source data

    def check_clinical(self, path: str | Path | None) -> None:
        """# MỚI (P04 review LP-7): read-only clinical pass before any source is hashed.

        The legacy builder read clinical metadata before touching slides; file-level
        errors (encoding, record limit, link ancestor) now surface before the scan.
        ``load_clinical`` still loads after ``begin_scan`` and re-verifies the bytes.
        """
        if path is None:
            return
        path = local_path(path)
        if not path.exists():
            return
        safe_stat(path)
        with path.open(encoding="utf-8", newline="") as handle:
            _, rows = legacy_dict_rows(handle, self.policy.metadata_max_bytes)
            for _ in rows:
                pass

    def load_clinical(self, path: str | Path | None) -> None:
        """Legacy last-row-wins fields; conflicting patient IDs are never fabricated/merged.

        # SỬA (P04-F4): legacy csv.DictReader semantics (no BOM stripping, any column
        # count, blank/short/long rows tolerated) keep slides.csv bytes equal to the
        # legacy builder; such row/header deviations are fixed-code audit events.
        File-level errors still abort: non-UTF-8 (as legacy), a record above
        ``metadata_max_bytes``, a link/reparse ancestor, or a change during the read.
        """
        if path is None:
            return
        path = local_path(path)
        if not path.exists():
            self.event(self._alias(str(path)), "CLINICAL_MISSING", "audit")
            return
        before = stable_digest(path, self.policy.stable_seconds, self.policy.hash_block_bytes)
        audit_id = self._alias(str(path))
        with path.open(encoding="utf-8", newline="") as handle:
            fields, rows = legacy_dict_rows(handle, self.policy.metadata_max_bytes)
            if fields and fields[0].startswith("﻿"):
                self.event(audit_id, "CLINICAL_UTF8_BOM_LEGACY", "audit")
            has_slide_id = "slide_id" in fields
            if not has_slide_id:
                self.event(audit_id, "CLINICAL_SLIDE_ID_COLUMN_MISSING", "audit")
            for row, shape_ok in rows:
                if not shape_ok:
                    self.event(audit_id, "CLINICAL_ROW_SHAPE", "audit")
                key = row.get("slide_id")
                if not key:
                    if has_slide_id:
                        self.event(audit_id, "CLINICAL_INVALID_ROW", "audit")
                    continue
                patient = row.get("patient_id") or None
                previous = self.db.execute("SELECT patient_id,patient_conflict FROM clinical WHERE slide_id=?", (key,)).fetchone()
                conflict = bool(previous and (previous[1] or (previous[0] and patient and previous[0] != patient)))
                if previous:
                    self.event(self._alias(key), "CLINICAL_DUPLICATE_LAST_WINS", "audit")
                self.db.execute("INSERT INTO clinical VALUES(?,?,?,?) ON CONFLICT(slide_id) DO UPDATE SET payload=excluded.payload,patient_id=excluded.patient_id,patient_conflict=excluded.patient_conflict",
                                (key, _json(row), patient, int(conflict)))
                self._tick()
        if stable_digest(path, self.policy.stable_seconds, self.policy.hash_block_bytes) != before:
            raise SourceRejected("CLINICAL_CHANGED")
        self.db.commit()

    def finish_scan(self) -> dict[str, int]:
        """External indexed collision grouping; failed/absent inputs invalidate stale jobs."""
        self.db.execute("UPDATE sources SET state='MISSING_FROM_SCAN' WHERE seen_run!=?", (self.run_id,))
        self.db.execute("UPDATE sources SET state='MAPPING_CONFLICT' WHERE seen_run=? AND mapping_conflict=1", (self.run_id,))
        self.db.execute("DROP TABLE IF EXISTS collisions")
        self.db.execute("CREATE TABLE collisions(slide_key TEXT PRIMARY KEY)")
        # Include malformed inputs when detecting ambiguous output basenames.
        self.db.execute("INSERT INTO collisions SELECT slide_key FROM sources WHERE seen_run=? AND state!='COMPANION' GROUP BY slide_key HAVING count(*)>1", (self.run_id,))
        self.db.execute("UPDATE sources SET state='SLIDE_ID_COLLISION' WHERE seen_run=? AND state!='COMPANION' AND slide_key IN (SELECT slide_key FROM collisions)", (self.run_id,))
        for row in self._source_pages(state=None):
            if row["state"] in {"SLIDE_ID_COLLISION", "MAPPING_CONFLICT", "INVALID_ID"}:
                self.event(row["source_id"], row["state"])
            elif row["state"] == "READY" and row["verification"] == "content_sha256":
                metadata = json.loads(row["metadata"])
                _, patient, join_status = self._clinical(row)
                generation = _hash({"contents": metadata["content_set_sha256"], "policy": self.policy_hash,
                                    "slide_id": row["slide_id"], "patient_id": patient, "patient_join_status": join_status})
                self.db.execute("UPDATE sources SET generation=? WHERE source_id=?", (generation, row["source_id"]))
                self._tick()
        self.db.execute("UPDATE jobs SET state='INVALIDATED' WHERE EXISTS(SELECT 1 FROM sources s WHERE s.source_id=jobs.source_id AND (s.state!='READY' OR s.generation IS NOT jobs.generation))")
        counts = {str(row[0]): int(row[1]) for row in self.db.execute("SELECT state,count(*) FROM sources WHERE seen_run=? GROUP BY state", (self.run_id,))}
        rejected = self.db.execute("SELECT count(*) FROM events WHERE run_id=? AND kind='rejected'", (self.run_id,)).fetchone()[0]
        self.db.execute("UPDATE runs SET state=? WHERE id=?", ("COMPLETE_WITH_REJECTIONS" if rejected else "COMPLETE", self.run_id))
        self.db.commit()
        return {**counts, "rejected_events": rejected}

    def _complete(self) -> None:
        row = self.db.execute("SELECT state FROM runs WHERE id=?", (self.run_id,)).fetchone()
        if row is None or row[0] not in {"COMPLETE", "COMPLETE_WITH_REJECTIONS"}:
            raise ArtifactConflict("Registry scan has no completed membership")

    def iter_sources(self) -> Iterator[dict[str, Any]]:
        """Stable external sort with keyset pagination, including exact ties."""
        self._complete()
        last_key, last_id = b"", ""
        while True:
            rows = self.db.execute("""SELECT * FROM sources WHERE seen_run=? AND state='READY'
                AND (sort_key,source_id)>(?,?) ORDER BY sort_key,source_id LIMIT ?""",
                (self.run_id, last_key, last_id, self.policy.batch_size)).fetchall()
            if not rows:
                return
            for row in rows:
                last_key, last_id = row["sort_key"], row["source_id"]
                yield dict(row)

    def lookup_source(self, source_id: str, *, ready: bool = True) -> dict[str, Any] | None:
        if ready:
            self._complete()
        row = self.db.execute("SELECT * FROM sources WHERE source_id=?", (source_id,)).fetchone()
        if row is None or (ready and (row["state"] != "READY" or row["seen_run"] != self.run_id)):
            return None
        return dict(row)

    def find_slide(self, slide_id: str) -> dict[str, Any] | None:
        self._complete()
        row = self.db.execute("SELECT source_id FROM sources WHERE slide_key=? AND state='READY' AND seen_run=?", (slide_key(slide_id), self.run_id)).fetchone()
        return self.lookup_source(row[0]) if row else None

    def _clinical(self, source: dict[str, Any]) -> tuple[dict[str, Any], str | None, str]:
        row = self.db.execute("SELECT * FROM clinical WHERE slide_id=?", (source["slide_id"],)).fetchone()
        payload = json.loads(row["payload"]) if row else {}
        patient = source["patient_id"] or (row["patient_id"] if row else None)
        conflict = source["mapping_conflict"] or (row and (row["patient_conflict"] or
                    (source["patient_id"] and row["patient_id"] and source["patient_id"] != row["patient_id"])))
        return payload, None if conflict else patient, "CONFLICT" if conflict else ("EXPLICIT" if patient else "MISSING")

    def iter_manifest(self, cohort: str = "dummy") -> Iterator[dict[str, Any]]:
        for source in self.iter_sources():
            clinical, _, _ = self._clinical(source)
            yield {"slide_id": source["slide_id"], "wsi_path": source["locator"], "cohort": cohort,
                   **{key: clinical[key] for key in REQUIRED_COLUMNS[3:] if key in clinical}}

    def iter_aliases(self) -> Iterator[dict[str, Any]]:
        for source in self.iter_sources():
            _, patient, status = self._clinical(source)
            yield dict(zip(ALIAS_COLUMNS, (source["source_id"], source["slide_id"], source["slide_id"] + ".h5",
                       source["locator"], source["generation"], patient, status)))

    def iter_events(self) -> Iterator[dict[str, Any]]:
        last = 0
        while True:
            rows = self.db.execute("SELECT * FROM events WHERE run_id=? AND id>? ORDER BY id LIMIT ?", (self.run_id, last, self.policy.batch_size)).fetchall()
            if not rows:
                return
            for row in rows:
                last = row["id"]
                yield dict(row)

    def export(self, output_path: str | Path, *, cohort: str = "dummy", overwrite: bool = False) -> GenerationSnapshot:
        """Publish matching registry/CSV/aliases/status in a P03 immutable generation.

        Flat CSV is a legacy projection. A crash may leave it on the previous
        generation; new consumers resolve CURRENT and pin all sidecars together.
        """
        self._complete()
        output = local_path(output_path)
        if output.exists() and not overwrite:
            raise FileExistsError("Manifest exists; explicit overwrite required")
        expected_csv = file_sha256(output) if output.exists() else None
        root = output.with_name(output.name + ".registry")
        previous = resolve_generation(root).generation if (root / "CURRENT.json").exists() else None
        digest = hashlib.sha256()
        count = 0
        for source in self.iter_sources():
            digest.update((_json([source["source_id"], source["generation"], source["slide_id"]]) + "\n").encode("utf-8"))
            count += 1
        provenance = {"source_fingerprint": digest.hexdigest(), "config_sha256": _hash([self.policy.fingerprint, cohort]),
                      "model_version": _hash("no-model-registry-v1"), "geometry_version": "not-computed-registry-v1",
                      "row_count": count, "row_range": [0, count], "ordered_rows_sha256": digest.hexdigest()}
        self.db.commit()
        with GenerationWriter(root, provenance, expected_generation=previous,
                              required_files=("slides.csv", "aliases.csv", "registry.sqlite", "events.csv", "contract.json")) as writer:
            writer.add_csv("slides.csv", self.iter_manifest(cohort), fieldnames=REQUIRED_COLUMNS)
            writer.add_csv("aliases.csv", self.iter_aliases(), fieldnames=ALIAS_COLUMNS)
            writer.add_csv("events.csv", self.iter_events(), fieldnames=["id", "run_id", "source_id", "code", "kind"])
            # SỬA (P04-F3): ``with sqlite3.connect()`` only commits; close explicitly so the
            # generation writer can validate/rename the file (WinError 32 on Python 3.14).
            def backup(path: Path) -> None:
                target = sqlite3.connect(path)
                try:
                    with target:
                        self.db.backup(target, pages=self.policy.batch_size)
                finally:
                    target.close()
            def validate(path: Path) -> None:
                handle = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
                try:
                    if handle.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                        raise ValueError("Registry backup failed integrity validation")
                finally:
                    handle.close()
            writer.add("registry.sqlite", backup, kind="binary", validator=validate)
            writer.add_json("contract.json", {"version": 1, "run_id": self.run_id, "policy": asdict(self.policy),
                "policy_fingerprint": self.policy.fingerprint, "required_columns": REQUIRED_COLUMNS,
                "registry_role": "local_only_contains_identifiers", "source_generation_validation_required": True,
                "selected_catalog": {"table": "features", "membership": "JOIN sources and jobs; READY source, DONE job, equal generation",
                                     "order": "sources.sort_key,source_id", "locator": "local absolute HDF5 path; arbitrary shard directories; basename from aliases.csv",
                                     "profile": "encoder/checkpoint/preprocess fingerprint supplied by P22/P23"}})
            snapshot = writer.commit()
        atomic_write_csv(output, CsvRows(snapshot.file("slides.csv"), count), fieldnames=REQUIRED_COLUMNS, expected_sha256=expected_csv)
        return snapshot

    def register_job(self, source_id: str, profile: str) -> str:
        source = self.lookup_source(source_id)
        if source is None or source["verification"] != "content_sha256":
            raise SourceRejected("UNVERIFIED_SOURCE")
        if json.loads(source["metadata"]).get("source_role") not in {"wsi", "raster_image"}:
            raise SourceRejected("SOURCE_POLICY_REQUIRED")
        if not profile or len(profile.encode("utf-8")) > 4096:
            raise ValueError("Bounded nonempty execution profile required")
        job_id = self._alias(_json([source_id, source["generation"], profile]))
        self.db.execute("INSERT OR IGNORE INTO jobs VALUES(?,?,?,?,'PENDING')", (job_id, source_id, source["generation"], profile))
        self.db.commit()
        return job_id

    def lookup_job(self, job_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        return dict(row) if row else None

    def validate_job(self, job_id: str) -> bool:
        """Rehash source+companions immediately before running a source-bound job.

        This validates admission, not protection from mutation during execution.
        Writers must validate again before publishing results (P15/P22 integration).
        """
        job = self.lookup_job(job_id)
        if job is None:
            raise KeyError(job_id)
        source = self.lookup_source(job["source_id"])
        valid = bool(source and source["generation"] == job["generation"] and job["state"] != "INVALIDATED")
        if not valid:
            # An obsolete job must not poison a newer source generation.
            self.db.execute("UPDATE jobs SET state='INVALIDATED' WHERE job_id=?", (job_id,))
            self.db.commit()
            return False
        if valid:
            try:
                # Parsing the index again catches changed dependency membership too.
                path = Path(source["locator"])
                if path.suffix.lower() == ".mrxs":
                    self._verify_companion_tree(job["source_id"], path.with_suffix(""))
                for companion in declared_companions(path, self.policy.metadata_max_bytes):
                    if not self.db.execute("SELECT 1 FROM dependencies WHERE source_id=? AND locator=?", (job["source_id"], str(companion))).fetchone():
                        raise SourceRejected("COMPANION_SET_CHANGED")
                for dep in self.db.execute("SELECT locator,proof FROM dependencies WHERE source_id=? ORDER BY locator", (job["source_id"],)):
                    if not dep["proof"]:
                        raise SourceRejected("UNVERIFIED_SOURCE")
                    old = json.loads(dep["proof"])
                    fresh = stable_digest(Path(dep["locator"]), self.policy.stable_seconds, self.policy.hash_block_bytes)
                    if any(fresh[key] != old[key] for key in ("sha256", "stat", "identity")):
                        raise SourceRejected("SOURCE_CHANGED")
            except (OSError, SourceRejected):
                valid = False
        if not valid:
            self._reject(job["source_id"], "SOURCE_CHANGED")
            self.db.commit()
        return valid

    def _verify_companion_tree(self, source_id: str, root: Path) -> None:
        """Detect newly added MRXS members without retaining a directory tree."""
        self.db.execute("DROP TABLE IF EXISTS temp.verify_dirs")
        self.db.execute("CREATE TEMP TABLE verify_dirs(id INTEGER PRIMARY KEY,path TEXT UNIQUE,physical TEXT UNIQUE)")
        self.db.execute("INSERT INTO verify_dirs(path,physical) VALUES(?,?)", (str(root), identity(root)))
        last = 0
        while True:
            row = self.db.execute("SELECT id,path FROM verify_dirs WHERE id>? ORDER BY id LIMIT 1", (last,)).fetchone()
            if row is None:
                break
            last = row[0]
            safe_stat(Path(row[1]))
            with os.scandir(row[1]) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    info = safe_stat(path)
                    if stat.S_ISDIR(info.st_mode):
                        self.db.execute("INSERT OR IGNORE INTO verify_dirs(path,physical) VALUES(?,?)", (str(path), identity(path, info)))
                    elif not self.db.execute("SELECT 1 FROM dependencies WHERE source_id=? AND locator=?", (source_id, str(path))).fetchone():
                        raise SourceRejected("COMPANION_SET_CHANGED")
        self.db.execute("DROP TABLE temp.verify_dirs")

    def stage_feature_locator(self, job_id: str, profile: str, locator: str | Path, sha256: str) -> None:
        """Stage a local locator; this does NOT validate H5 or complete the job.

        Only the P22/P23 canonical writer may mark a job DONE after its feature
        contract passes. A staged/unverified locator never enters selected output.
        """
        job = self.lookup_job(job_id)
        if job is None or job["profile"] != profile or not self.validate_job(job_id):
            raise SourceRejected("STALE_JOB")
        source = self.lookup_source(job["source_id"])
        path = local_path(locator)
        if source is None or path.name != source["slide_id"] + ".h5" or file_sha256(path) != sha256:
            raise SourceRejected("FEATURE_LOCATOR_OR_HASH")
        self.db.execute("INSERT INTO features VALUES(?,?,?,?,?,?) ON CONFLICT(source_id,profile) DO UPDATE SET job_id=excluded.job_id,generation=excluded.generation,locator=excluded.locator,sha256=excluded.sha256",
                        (job["source_id"], profile, job_id, job["generation"], str(path), sha256))
        self.db.commit()

    def iter_selected_features(self, profile: str) -> Iterator[dict[str, Any]]:
        """One membership/order index; no independent discovery of shard files."""
        for source in self.iter_sources():
            row = self.db.execute("""SELECT f.* FROM features f JOIN jobs j ON j.job_id=f.job_id
                WHERE f.source_id=? AND f.profile=? AND f.generation=? AND j.state='DONE' AND j.generation=f.generation AND j.profile=f.profile""",
                (source["source_id"], profile, source["generation"])).fetchone()
            if row:
                yield dict(row)


class CsvRows:
    """File-backed, repeatable len/iteration return contract; never a cohort list."""
    def __init__(self, path: Path, count: int) -> None:
        self.path, self.count = path, count

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[dict[str, str]]:
        with self.path.open(encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle)


class RejectedRows(CsvRows):
    """Streaming pseudonymized errors, retaining the old iterable-of-strings shape."""
    def __iter__(self) -> Iterator[str]:
        for row in super().__iter__():
            if row["kind"] == "rejected":
                yield row["code"] + ":" + row["source_id"]
