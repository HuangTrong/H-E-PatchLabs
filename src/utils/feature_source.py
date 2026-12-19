"""# MỚI (P22): immutable disk catalog with explicit cohort order and identity.

Legacy directory selection defaults to flat; recursive selection is explicit.
No patient identity, alias or representation is inferred. Catalogs are local
mapping registries, not safe cloud payloads. Job admission belongs to the caller.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import closing  # MỚI (P25): transaction contexts do not close SQLite handles.
import os
from pathlib import Path
import sqlite3
from typing import Iterator, Literal

import h5py

from .artifact_transactions import atomic_output, file_sha256
from .source_registry import bounded_csv, legacy_sort_key, slide_key


def assert_unique_basenames(paths: Iterator[Path], db: sqlite3.Connection) -> None:
    """Reject portable stem collisions before any task is yielded; no renaming.

    Caller supplies a private disk database. Reusing this guard in the exporter
    prevents distinct directories from becoming one downstream score identity.
    """
    db.execute("CREATE TEMP TABLE p22_names (name TEXT PRIMARY KEY)")
    try:
        for path in paths:
            try:
                db.execute("INSERT INTO p22_names VALUES (?)", (slide_key(path.stem),))
            except sqlite3.IntegrityError:
                raise ValueError("DUPLICATE_EXPORT_BASENAME: explicit upstream alias mapping required") from None
    finally:
        db.execute("DROP TABLE p22_names")


def _linked(path: Path) -> bool:
    info = path.lstat()
    return path.is_symlink() or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _plain_source(path: Path, root: Path) -> Path:
    """Reject traversal and reparse points instead of following external sources."""
    path = Path(os.path.abspath(path))
    if not path.is_relative_to(root):
        raise ValueError("FEATURE_OUTSIDE_ROOT")
    for parent in (path, *path.parents):
        if _linked(parent):
            raise ValueError("LINKED_FEATURE_SOURCE")
        if parent == root:
            break
    if not path.is_file() or path.suffix.lower() != ".h5":
        raise ValueError("FEATURE_FILE_REQUIRED")
    return path


def _directory_paths(root: Path, db: sqlite3.Connection, recursive: bool) -> Iterator[Path]:
    db.execute("CREATE TABLE frontier (seq INTEGER PRIMARY KEY, path TEXT UNIQUE)")
    db.execute("INSERT INTO frontier(path) VALUES (?)", (str(root),))
    seq = 0
    while True:
        item = db.execute("SELECT seq,path FROM frontier WHERE seq>? ORDER BY seq LIMIT 1", (seq,)).fetchone()
        if item is None:
            break
        seq = item[0]
        with os.scandir(item[1]) as entries:
            for entry in entries:
                path = Path(entry.path)
                if _linked(path):
                    raise ValueError("LINKED_FEATURE_SOURCE")
                if entry.is_dir(follow_symlinks=False):
                    if recursive and not entry.name.startswith((".feature-progress-", ".txn-", ".artifact-generations")):
                        db.execute("INSERT INTO frontier(path) VALUES (?)", (str(path),))
                elif entry.is_file() and path.suffix.lower() == ".h5":
                    yield path


def _verify_catalog(path: Path) -> None:
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:  # SỬA (P25)
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("CATALOG_CORRUPT")
        if db.execute("SELECT value FROM meta WHERE key='complete'").fetchone() != ("1",):
            raise ValueError("CATALOG_INCOMPLETE")
        if db.execute("SELECT value FROM meta WHERE key='version'").fetchone() != ("1",):
            raise ValueError("CATALOG_VERSION_UNSUPPORTED")


@dataclass(frozen=True)
class FeatureRecord:
    """Local identity only; downstream outputs must use this exact basename."""
    path: Path
    slide_id: str
    sha256: str


class FeatureSource:
    """Reusable read-only catalog; each iterator opens one bounded SQLite handle."""

    def __init__(self, catalog: str | Path) -> None:
        self.catalog = Path(catalog).resolve(strict=True)
        _verify_catalog(self.catalog)

    @classmethod
    def build(cls, root: str | Path, catalog: str | Path, *,
              mode: Literal["flat", "tree"] = "flat", manifest: str | Path | None = None,
              max_catalog_bytes: int = 1024**3) -> "FeatureSource":
        """Atomically freeze directory sort or explicit CSV order, never both.

        CSV feature_path is relative to root (never cwd); optional slide_id and
        export_basename must already match the H5 basename. Apply P04 aliases
        upstream; this adapter never silently relabels feature/clinical rows.
        """
        root = Path(os.path.abspath(Path(root).expanduser()))
        catalog = Path(catalog).absolute()
        if mode not in {"flat", "tree"} or not root.is_dir() or _linked(root):
            raise ValueError("INVALID_FEATURE_ROOT_OR_MODE")
        if catalog.resolve().is_relative_to(root.resolve()):
            raise ValueError("CATALOG_MUST_BE_OUTSIDE_FEATURE_TREE")
        if type(max_catalog_bytes) is not int or max_catalog_bytes < 65536:
            raise ValueError("INVALID_CATALOG_BUDGET")
        manifest_path = Path(manifest).resolve(strict=True) if manifest is not None else None
        manifest_hash = file_sha256(manifest_path) if manifest_path else None
        with atomic_output(catalog, _verify_catalog) as candidate:
            db = sqlite3.connect(candidate)
            try:
                db.execute("PRAGMA cache_size=-2048")
                db.execute("PRAGMA temp_store=FILE")
                db.execute("PRAGMA synchronous=FULL")
                db.execute(f"PRAGMA max_page_count={max_catalog_bytes // 4096}")
                db.executescript("""
                    CREATE TABLE meta (key TEXT PRIMARY KEY,value TEXT);
                    CREATE TABLE features (seq INTEGER PRIMARY KEY, path TEXT UNIQUE,
                        slide_id TEXT, name_key TEXT UNIQUE, sort_key BLOB, sha256 TEXT);
                    CREATE INDEX feature_order ON features(sort_key);
                """)
                paths = (bounded_csv(manifest_path, 65536, {"feature_path"}) if manifest_path
                         else ({"feature_path": str(p)} for p in _directory_paths(root, db, mode == "tree")))
                for seq, row in enumerate(paths):
                    path = Path(row["feature_path"])
                    path = _plain_source(path if path.is_absolute() else root / path, root)
                    name = path.stem
                    if any(row.get(key) and row[key] != expected for key, expected in
                           (("slide_id", name), ("export_basename", path.name))):
                        raise ValueError("ALIAS_REQUIRES_UPSTREAM_EXPORT")
                    with h5py.File(path, "r") as h:
                        if "slide_id" in h.attrs:
                            from .feature_compatibility import scalar_text
                            if scalar_text(h.attrs["slide_id"]) != name:
                                raise ValueError("FILENAME_SLIDE_MISMATCH")
                    try:
                        db.execute("INSERT INTO features VALUES (?,?,?,?,?,?)", (
                            seq, str(path), name, slide_key(name), legacy_sort_key(path), file_sha256(path)))
                    except sqlite3.IntegrityError:
                        raise ValueError("DUPLICATE_EXPORT_BASENAME_OR_SOURCE") from None
                    if seq % 512 == 0:
                        db.commit()
                if manifest_path and file_sha256(manifest_path) != manifest_hash:
                    raise ValueError("MANIFEST_CHANGED")
                db.executemany("INSERT INTO meta VALUES (?,?)", [
                    ("version", "1"), ("complete", "1"), ("root", str(root)),
                    ("order", "seq" if manifest_path else "sort_key"), ("mode", mode)])
                db.commit()
            finally:
                db.close()
        return cls(catalog)

    def __len__(self) -> int:
        with closing(sqlite3.connect(self.catalog.as_uri() + "?mode=ro", uri=True)) as db:  # SỬA (P25)
            return int(db.execute("SELECT COUNT(*) FROM features").fetchone()[0])

    def records(self, *, verify: bool = True) -> Iterator[FeatureRecord]:
        """Hash each source before yielding; membership never grows during reuse."""
        with closing(sqlite3.connect(self.catalog.as_uri() + "?mode=ro", uri=True)) as db:  # SỬA (P25)
            db.execute("PRAGMA cache_size=-2048")
            root = Path(db.execute("SELECT value FROM meta WHERE key='root'").fetchone()[0])
            order = db.execute("SELECT value FROM meta WHERE key='order'").fetchone()[0]
            if order not in {"seq", "sort_key"}:
                raise ValueError("CATALOG_ORDER_INVALID")
            for path, name, digest in db.execute(f"SELECT path,slide_id,sha256 FROM features ORDER BY {order}"):
                source = _plain_source(Path(path), root)
                if verify and file_sha256(source) != digest:
                    raise ValueError("FEATURE_GENERATION_CHANGED")
                yield FeatureRecord(source, name, digest)
