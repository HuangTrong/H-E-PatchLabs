"""# SỬA (P13): SQLite transactions and a bounded, recoverable JSONL outbox.

SQLite WAL/FULL is authoritative. Events/latest commit together. Legacy JSONL
bytes and torn fragments are preserved; new exports contain no raw locators.
No scientific arrays, algorithms, or artifact schemas are changed here.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any
import uuid

from src.utils import privacy
from src.utils.logger import get_logger

LOGGER = get_logger("kernel.ledger_store")
SCHEMA_VERSION = 2
# MỚI (Draft_v5, F9): compaction marks the sidecar version 3 so pre-Draft_v5 code fails closed on it.
COMPACTED_VERSION = 3
_SUPPORTED_VERSIONS = frozenset({str(SCHEMA_VERSION), str(COMPACTED_VERSION)})
# MỚI (Draft_v5): private keys never exported; owner is the implicit F10 owner.
_PUBLIC_EXCLUDED = frozenset({"task_id", "task_key", "completion", "lease", "owner", "state", "generation",
                              "attempt", "timestamp", "pid", "accepted"})
# MỚI (Draft_v5, F7): deep verifications of one generation, updated in place (no event).
_VERIFICATIONS_DDL = ("CREATE TABLE IF NOT EXISTS verifications(identity_id INTEGER NOT NULL, "
                      "generation INTEGER NOT NULL, verified_at REAL NOT NULL, "
                      "PRIMARY KEY(identity_id, generation)) WITHOUT ROWID")
VERIFY_THROTTLE_S = 60.0
MAX_RECORD_BYTES = 128 * 1024
BATCH_SIZE = 256
DEFAULT_MAX_SEGMENT_BYTES = 256 * 1024 * 1024
DEFAULT_LOCK_TIMEOUT_S = 30.0
STATES = frozenset({"PENDING", "ADMITTED", "RUNNING", "RETRYING", "DONE", "FAILED", "BLOCKED", "CANCELLED", "RESTARTED"})
TERMINAL = frozenset({"DONE", "FAILED", "CANCELLED"})
# MỚI (Draft_v4, F11): pinned ledger salt comes from the workspace, never the CWD.
_SALT_ROOT = Path(__file__).resolve().parents[2]
# MỚI (Draft_v4, F3): locator components such as job and stage in "job:stage".
_ID_SEPARATORS = re.compile(r"[:/\\]+")


class LedgerStoreError(RuntimeError):
    """Persistence error; fail closed without discarding evidence."""


class LedgerConflict(LedgerStoreError):
    """A stale owner, invalid transition, or conflicting delivery was rejected."""


class LedgerLockTimeout(TimeoutError):
    """Bounded cross-process lock acquisition timed out."""


class _FileLock:
    """Persistent anchor; Windows byte zero is locked even beyond EOF."""
    def __init__(self, lock_path: Path, timeout_s: float = DEFAULT_LOCK_TIMEOUT_S) -> None:
        self.path, self.timeout_s = lock_path, timeout_s
        self.fd: int | None = None

    def __enter__(self) -> _FileLock:
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        deadline = time.monotonic() + self.timeout_s
        try:
            while True:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.fd = fd
                    return self
                except OSError:
                    if time.monotonic() >= deadline:
                        raise LedgerLockTimeout("Ledger lock deadline exceeded") from None
                    time.sleep(min(0.025, max(0, deadline - time.monotonic())))
        except BaseException:
            os.close(fd)
            raise

    def __exit__(self, *args: Any) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def _encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _reject_constant(value: str) -> Any:
    raise ValueError('Nonfinite JSON number')


def _valid(entry: Any) -> bool:
    """Reject malformed records instead of silently creating bogus states."""
    return (isinstance(entry, dict) and isinstance(entry.get("task_id"), str)
            and bool(entry["task_id"]) and isinstance(entry.get("state"), str) and entry["state"] in STATES
            and all(type(entry.get(k, 0)) is int and 0 <= entry.get(k, 0) < 2**63
                    for k in ("generation", "attempt"))
            and isinstance(entry.get("timestamp", 0), (float, int))
            and math.isfinite(entry.get("timestamp", 0)))


def _collect_identifiers(value: Any, names: dict[str, str], depth: int, budget: list[int]) -> None:
    """# MỚI (Draft_v4, F3): values redact() pseudonymizes as identifiers, bounded like redact()."""
    budget[0] -= 1
    if budget[0] < 0 or depth > 6:
        return
    if isinstance(value, dict):
        for i, (key, item) in enumerate(value.items()):
            if i >= 32 or budget[0] <= 0:
                return
            if str(key) in privacy.HARD_BLOCKED_KEYS or str(key).endswith("_id"):
                if isinstance(item, (str, int)) and not isinstance(item, bool) and str(item):
                    names.setdefault(str(item), "VALUE")
            else:
                _collect_identifiers(item, names, depth + 1, budget)
    elif isinstance(value, (list, tuple)):
        for item in value[:32]:
            if budget[0] <= 0:
                return
            _collect_identifiers(item, names, depth + 1, budget)


def _replace_identifiers(text: str, names: Mapping[str, str], salt: bytes) -> str:
    """# MỚI (Draft_v4, F3): one pass, longest first; names under 4 chars match whole tokens only."""
    present = sorted((name for name in names if name in text), key=len, reverse=True)
    if not present:
        return text
    pattern = "|".join(re.escape(name) if len(name) >= 4 else rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])"
                       for name in present)
    return re.sub(pattern, lambda match: privacy.pseudonymize(match.group(0), salt=salt, prefix=names[match.group(0)],
                                                               length=64), text)


def redact(value: Any, *, salt: bytes, locator: str = "", depth: int = 0,
           _budget: list[int] | None = None, _names: dict[str, str] | None = None) -> Any:
    """Bound nested progress/errors; delegate redaction to the privacy module.

    # SỬA (Draft_v4, F3/PB-015): identifiers the record itself declares (the
    locator, its ':'/'/'/'\\' components and every ``*_id``/hard-blocked value)
    are replaced in all free text, not only the exact locator string. Text that
    names an identifier the record never declares is still only regex-sanitized.
    """
    if _budget is None:
        _budget = [128]
    if _names is None:
        _names = {}
        # An empty record (most imported legacy rows) has no text to scan.
        if value:
            if locator:
                _names[locator] = "TASK"
                for part in _ID_SEPARATORS.split(locator):
                    if part and part != locator:
                        _names.setdefault(part, "VALUE")
            _collect_identifiers(value, _names, depth, [128])
    _budget[0] -= 1
    if _budget[0] < 0:
        return "[NODE_LIMIT]"
    if depth > 6:
        return "[DEPTH_LIMIT]"
    if isinstance(value, str):
        value = _replace_identifiers(value, _names, salt)
        return privacy.sanitize_text(value).text[:500]
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for i, (key, item) in enumerate(value.items()):
            if i >= 32 or _budget[0] <= 0:
                result["truncated"] = True
                break
            name = str(redact(str(key), salt=salt, locator=locator, depth=depth + 1, _budget=_budget, _names=_names))
            if str(key) in privacy.HARD_BLOCKED_KEYS or str(key).endswith("_id"):
                result[name] = privacy.pseudonymize(item, salt=salt, prefix="VALUE", length=64)
            else:
                result[name] = redact(item, salt=salt, locator=locator, depth=depth + 1, _budget=_budget, _names=_names)
        return result
    if isinstance(value, (list, tuple)):
        result_list: list[Any] = []
        for item in value[:32]:
            if _budget[0] <= 0:
                result_list.append('[NODE_LIMIT]')
                break
            result_list.append(redact(item, salt=salt, locator=locator, depth=depth + 1, _budget=_budget, _names=_names))
        return result_list
    if value is None or isinstance(value, (int, bool)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return redact(str(value), salt=salt, locator=locator, depth=depth + 1, _budget=_budget, _names=_names)


class LatestStates(Mapping[str, dict[str, Any]]):
    """Read-only live Mapping; keyset pages bound memory independently of N."""
    def __init__(self, path: Path) -> None:
        self.path = path

    # SỬA (Draft_v5, F8): every view opens a lock-free reader handle.
    def __getitem__(self, key: str) -> dict[str, Any]:
        with IndexedLedger(self.path, reader=True) as store:
            result = store.get(key)
        if result is None:
            raise KeyError(key)
        return result

    def __iter__(self) -> Iterator[str]:
        for key, _ in self.items():
            yield key

    def items(self) -> Iterator[tuple[str, dict[str, Any]]]:
        with IndexedLedger(self.path, reader=True) as store:
            for row in store.iter_latest():
                yield row["task_id"], row

    def values(self) -> Iterator[dict[str, Any]]:
        for _, value in self.items():
            yield value

    def __len__(self) -> int:
        with IndexedLedger(self.path, reader=True) as store:
            return store.db.execute("SELECT count(*) FROM latest").fetchone()[0]


class IndexedLedger:
    """One connection per operation; no global cohort cache.

    SQLite contains local locators/completion paths and must remain local.
    Legacy source bytes remain unchanged. Corrupt SQLite is an explicit error,
    never an empty ledger. Each import/export transaction has a bounded batch.
    """
    def __init__(self, ledger_path: str | Path, *, max_segment_bytes: int = DEFAULT_MAX_SEGMENT_BYTES,
                 lock_timeout_s: float = DEFAULT_LOCK_TIMEOUT_S,
                 checkpoint: Callable[[str], None] | None = None,
                 reader: bool = False, import_batches: int | None = None) -> None:
        """# SỬA (Draft_v5, F8): ``reader=True`` serves a ready sidecar (import done, no
        rotation pending, audit not shorter than its export offset) on one WAL snapshot
        per statement without the cross-process lock, DDL or audit export; otherwise it
        falls back to the locked open. ``import_batches`` bounds the legacy import
        (``import_legacy``); an unfinished import never exports and refuses mutation.
        """
        self.path = Path(ledger_path).expanduser().resolve()
        self.db_path = self.path.with_name(self.path.name + ".sqlite3")
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.max_segment_bytes = max(MAX_RECORD_BYTES, int(max_segment_bytes))
        self.timeout, self.checkpoint = lock_timeout_s, checkpoint
        self.reader = False
        if reader and self._open_reader():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.db_path, timeout=lock_timeout_s)
        try:
            with self.locked():
                self.db.execute("PRAGMA journal_mode=WAL")
                self.db.execute("PRAGMA synchronous=FULL")
                self.db.execute("PRAGMA cache_size=-4096")
                self.db.execute("PRAGMA temp_store=FILE")
                self.db.executescript("""
                    CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS identities(
                        id INTEGER PRIMARY KEY, locator TEXT UNIQUE NOT NULL, task_key TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS aliases(key TEXT PRIMARY KEY, identity_id INTEGER NOT NULL);
                    CREATE TABLE IF NOT EXISTS events(
                        seq INTEGER PRIMARY KEY, identity_id INTEGER NOT NULL, payload TEXT NOT NULL,
                        public TEXT NOT NULL, delivery TEXT UNIQUE, request TEXT, accepted INTEGER NOT NULL);
                    CREATE INDEX IF NOT EXISTS events_task ON events(identity_id,seq);
                    CREATE TABLE IF NOT EXISTS latest(
                        identity_id INTEGER PRIMARY KEY, seq INTEGER NOT NULL, state TEXT NOT NULL);
                    CREATE INDEX IF NOT EXISTS latest_state ON latest(state,identity_id);
                """)
                self.db.execute(_VERIFICATIONS_DDL)  # MỚI (Draft_v5, F7)
                version = self.meta("version")
                if version is not None and version not in _SUPPORTED_VERSIONS:  # SỬA (Draft_v5, F9)
                    raise LedgerStoreError("Unsupported ledger backend version")
                if version is None:
                    if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='keymap'").fetchone():
                        raise LedgerStoreError("Experimental sidecar requires explicit migration")
                    with self.db:
                        self.set_meta("version", str(SCHEMA_VERSION))
                        self.set_meta("salt", privacy.get_salt(_SALT_ROOT).hex())  # SỬA (Draft_v4, F11)
                        self.set_meta("import_size", str(self.path.stat().st_size if self.path.exists() else 0))
                        for key in ("import_offset", "export_offset", "export_seq", "segment"):
                            self.set_meta(key, "0")
                self.salt = bytes.fromhex(self.meta("salt") or "")
            # SỬA (Draft_v5, F8-E): bounded batches for import_legacy; unlimited by default.
            self.import_complete = False
            calls = 0
            while import_batches is None or calls < import_batches:
                calls += 1
                if self._import_batch():
                    self.import_complete = True
                    break
            if self.import_complete:
                with self.locked():
                    self._export_batch()
        except BaseException:
            self.db.close()
            raise

    def _open_reader(self) -> bool:
        """# MỚI (Draft_v5, F8): lock-free read handle, or False to use the locked open.

        A shrunken audit file or a pending rotation is not judged here: the locked
        open decides (fail closed on real truncation, no false alarm on a rotation race).
        Corrupt SQLite still raises.
        """
        if not self.db_path.exists():
            return False
        db = sqlite3.connect(self.db_path, timeout=self.timeout)
        try:
            db.execute("PRAGMA cache_size=-4096")
            db.execute("BEGIN")
            try:
                meta = dict(db.execute("SELECT k,v FROM meta WHERE k IN "
                                       "('version','import_done','salt','export_offset','rotate_pending')").fetchall())
            except sqlite3.OperationalError:  # creator still initializing; locked open waits for it
                meta = {}
            finally:
                db.rollback()
            try:
                size = self.path.stat().st_size
            except FileNotFoundError:
                size = 0
            if (meta.get("version") not in _SUPPORTED_VERSIONS or meta.get("import_done") != "1"
                    or meta.get("rotate_pending") == "1" or size < int(meta.get("export_offset") or 0)):
                db.close()
                return False
        except BaseException:
            db.close()
            raise
        self.db, self.salt = db, bytes.fromhex(meta.get("salt") or "")
        self.reader = self.import_complete = True
        return True

    def __enter__(self) -> IndexedLedger:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        self.db.close()

    def locked(self) -> _FileLock:
        if self.reader:  # MỚI (Draft_v5, F8): every protocol write path takes this lock.
            raise LedgerStoreError("Read-only ledger handle")
        return _FileLock(self.lock_path, self.timeout)

    def point(self, name: str) -> None:
        if self.checkpoint:
            self.checkpoint(name)

    def meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.db.execute("INSERT INTO meta VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (key, value))

    def resolve(self, locator: str) -> int | None:
        row = self.db.execute("SELECT id FROM identities WHERE locator=?", (locator,)).fetchone()
        if row is None:
            row = self.db.execute("SELECT identity_id FROM aliases WHERE key=?", (locator,)).fetchone()
        return row[0] if row else None

    def identity(self, locator: str) -> tuple[int, str]:
        identity_id = self.resolve(locator)
        if identity_id is None:
            key = privacy.pseudonymize(locator, salt=self.salt, prefix="TASK", length=64)
            cursor = self.db.execute("INSERT INTO identities(locator,task_key) VALUES(?,?)", (locator, key))
            identity_id = cursor.lastrowid
            self.db.execute("INSERT INTO aliases VALUES(?,?)", (key, identity_id))
        row = self.db.execute("SELECT task_key FROM identities WHERE id=?", (identity_id,)).fetchone()
        return identity_id, row[0]

    def get(self, locator: str) -> dict[str, Any] | None:
        identity_id = self.resolve(locator)
        if identity_id is None:
            return None
        row = self.db.execute("SELECT e.payload FROM latest l JOIN events e ON e.seq=l.seq WHERE l.identity_id=?", (identity_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def _insert(self, locator: str, entry: dict[str, Any], *, delivery: str | None = None,
                request: str | None = None, accepted: bool = True) -> dict[str, Any]:
        identity_id, key = self.identity(locator)
        canonical = self.db.execute("SELECT locator FROM identities WHERE id=?", (identity_id,)).fetchone()[0]
        # SỬA (Draft_v4, F12): the private payload carries the additive accepted flag too.
        entry = dict(entry, task_id=canonical, task_key=key, accepted=accepted)
        public = self._public_view(entry, canonical, key, accepted)
        payload = _encode(entry)
        if len(payload.encode("utf-8")) > MAX_RECORD_BYTES:
            raise ValueError("Ledger record exceeds byte budget")
        cursor = self.db.execute("INSERT INTO events(identity_id,payload,public,delivery,request,accepted) VALUES(?,?,?,?,?,?)",
                                 (identity_id, payload, _encode(public), delivery, request, int(accepted)))
        seq = cursor.lastrowid
        entry["revision"] = seq
        public["event_seq"] = seq
        self.db.execute("UPDATE events SET payload=?,public=? WHERE seq=?", (_encode(entry), _encode(public), seq))
        if accepted:
            self.db.execute("INSERT INTO latest VALUES(?,?,?) ON CONFLICT(identity_id) DO UPDATE SET seq=excluded.seq,state=excluded.state", (identity_id, seq, entry["state"]))
        return entry

    def _public_view(self, entry: Mapping[str, Any], canonical: str, key: str, accepted: bool) -> dict[str, Any]:
        """# SỬA (Draft_v5): one redaction path for export and for recomputed views."""
        public = redact({k: v for k, v in entry.items() if k not in _PUBLIC_EXCLUDED},
                        salt=self.salt, locator=canonical)
        # Required audit fields must survive truncation of optional progress.
        public.update(task_id=key, task_key=key, state=entry['state'],
                      generation=entry.get('generation', 0), attempt=entry.get('attempt', 0),
                      timestamp=entry.get('timestamp', 0),
                      pid=entry.get('pid', 0) if type(entry.get('pid', 0)) is int else 0,
                      backend_version=SCHEMA_VERSION, accepted=accepted)
        return public

    def _recomputed_public(self, payload: str, identity_id: int, accepted: bool, seq: int,
                           locators: dict[int, str]) -> dict[str, Any]:
        """# MỚI (Draft_v5, F9-A): view of a compacted event; its audit line is in a JSONL segment."""
        entry = json.loads(payload)
        entry.pop("revision", None)
        canonical = locators.get(identity_id)
        if canonical is None:
            if len(locators) >= 1024:
                locators.clear()
            canonical = self.db.execute("SELECT locator FROM identities WHERE id=?", (identity_id,)).fetchone()[0]
            locators[identity_id] = canonical
        public = self._public_view(entry, canonical, entry.get("task_key", ""), accepted)
        public.update(event_seq=seq, public_recomputed=True)
        return public

    def mutate(self, locator: str, builder: Callable[[dict[str, Any] | None], dict[str, Any]], *,
               delivery: str | None = None, request: str | None = None) -> dict[str, Any]:
        """Atomic read/validate/commit; stale deliveries are audited, not applied."""
        if not self.import_complete:  # MỚI (Draft_v5, F8-E)
            raise LedgerStoreError("Legacy import incomplete")
        with self.locked():
            self._export_batch()
            try:
                self.db.execute("BEGIN IMMEDIATE")
                if delivery:
                    previous = self.db.execute("SELECT request,payload,accepted FROM events WHERE delivery=?", (delivery,)).fetchone()
                    if previous:
                        if request != previous[0]:
                            raise LedgerConflict("Conflicting duplicate delivery")
                        self.db.rollback()
                        # SỬA (Draft_v4, F12): pre-Draft_v4 payloads lack the flag.
                        return dict(json.loads(previous[1]), accepted=bool(previous[2]))
                current = self.get(locator)
                entry = builder(current)
                if not _valid(dict(entry, task_id=locator)):
                    raise ValueError("Invalid ledger state record")
                old = (current.get("generation", 0), current.get("attempt", 0)) if current else (-1, -1)
                version = (entry.get("generation", 0), entry.get("attempt", 0))
                result = self._insert(locator, entry, delivery=delivery, request=request, accepted=version >= old)
                self.point("before_commit")
                self.db.commit()
                self.point("after_commit")
            except BaseException:
                self.db.rollback()
                raise
            self._export_batch()
            return result

    def _import_batch(self) -> bool:
        """Legacy replay offset commits atomically with each bounded batch."""
        with self.locked():
            if self.meta("import_done") == "1":
                return True
            size = int(self.meta("import_size") or 0)
            offset = int(self.meta("import_offset") or 0)
            corrupt = blank = 0
            with self.db:
                if size:
                    with self.path.open("rb") as handle:
                        handle.seek(offset)
                        for _ in range(BATCH_SIZE):
                            if handle.tell() >= size:
                                break
                            start = handle.tell()
                            raw = handle.readline(MAX_RECORD_BYTES + 1)
                            oversize = len(raw) > MAX_RECORD_BYTES
                            if oversize:
                                while raw and not raw.endswith(b"\n"):
                                    raw = handle.readline(MAX_RECORD_BYTES + 1)
                            offset = handle.tell()
                            if not oversize and not raw.strip():
                                blank += 1  # MỚI (Draft_v4, F13): legacy readers skipped blank lines.
                                continue
                            entry = None
                            try:
                                entry = json.loads(raw, parse_constant=_reject_constant) if not oversize else None
                                if not _valid(entry):
                                    raise ValueError("Malformed record")
                            except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError):
                                corrupt += 1
                                self._mark_invalid(entry, start)  # MỚI (Draft_v4, F13)
                                continue
                            # Legacy JSONL cannot attest a transactional owner or
                            # a validator execution; never import reusable proof.
                            entry.pop('completion', None)
                            entry.pop('lease', None)
                            current = self.get(entry["task_id"])
                            version = (entry.get("generation", 0), entry.get("attempt", 0))
                            prior = (current.get("generation", 0), current.get("attempt", 0)) if current else (-1, -1)
                            self._insert(entry["task_id"], entry, accepted=version >= prior)
                self.set_meta("import_offset", str(offset))
                self.set_meta("corrupt", str(int(self.meta("corrupt") or 0) + corrupt))
                if blank:
                    self.set_meta("blank_lines", str(int(self.meta("blank_lines") or 0) + blank))
                if offset >= size:
                    seq = self.db.execute("SELECT coalesce(max(seq),0) FROM events").fetchone()[0]
                    self.set_meta("import_done", "1")
                    self.set_meta("export_seq", str(seq))
                    self.set_meta("export_offset", str(size))
                    if size:
                        with self.path.open("rb") as handle:
                            handle.seek(-1, os.SEEK_END)
                            if handle.read(1) != b"\n":
                                self.set_meta("rotate_pending", "1")
            if corrupt:
                LOGGER.warning("Ledger import found %d invalid records; original bytes preserved", corrupt)
            return offset >= size

    def _mark_invalid(self, entry: Any, start: int) -> None:
        """# MỚI (Draft_v4, F13): an attributable invalid legacy record stays visible.

        The task becomes BLOCKED at its current version instead of silently
        rolling back to its previous record; a later valid record supersedes it.
        Unattributable bytes (no usable task_id) are only counted as corrupt.
        """
        locator = entry.get("task_id") if isinstance(entry, dict) else None
        if not isinstance(locator, str) or not locator or len(locator) > 4096:
            return
        current = self.get(locator)
        version = (current.get("generation", 0), current.get("attempt", 0)) if current else (0, 0)
        self._insert(locator, {"state": "BLOCKED", "generation": version[0], "attempt": version[1],
                               "timestamp": time.time(), "reason": "legacy_record_invalid", "legacy_offset": start})

    def _archive_path(self) -> Path:
        return self.path.with_name(self.path.name + f".segment-{int(self.meta('segment') or 0):012d}")

    def _rotate(self) -> None:
        """Durable intent handles death on either side of the rename."""
        archive = self._archive_path()
        if self.meta("rotate_pending") != "1":
            with self.db:
                self.set_meta("rotate_pending", "1")
            self.point("rotation_intent")
        if archive.exists():
            if self.path.exists():
                raise LedgerStoreError("Ambiguous ledger rotation; preserve both files")
        elif self.path.exists():
            os.rename(self.path, archive)
        else:
            raise LedgerStoreError("Missing audit segment during rotation")
        self.point("rotation_rename")
        with self.db:
            self.set_meta("segment", str(int(self.meta("segment") or 0) + 1))
            self.set_meta("export_offset", "0")
            self.set_meta("rotate_pending", "0")

    def _recover_tail(self) -> None:
        offset = int(self.meta("export_offset") or 0)
        size = self.path.stat().st_size if self.path.exists() else 0
        if size < offset:
            raise LedgerStoreError("Audit log shrank; refusing silent recovery")
        if size == offset:
            return
        if size - offset > BATCH_SIZE * (MAX_RECORD_BYTES + 1024):
            raise LedgerStoreError("Unexpected audit tail exceeds recovery budget")
        seq = int(self.meta("export_seq") or 0)
        with self.path.open("rb") as handle:
            handle.seek(offset)
            while handle.tell() < size:
                raw = handle.readline(MAX_RECORD_BYTES + 1024)
                row = self.db.execute("SELECT seq,public FROM events WHERE seq>? ORDER BY seq LIMIT 1", (seq,)).fetchone()
                if row and raw == (row[1] + "\n").encode("utf-8"):
                    seq, offset = row[0], handle.tell()
                    continue
                fragment = self.path.with_name(self.path.name + ".torn-" + uuid.uuid4().hex)
                handle.seek(offset)
                with fragment.open("xb") as saved:
                    for block in iter(lambda: handle.read(MAX_RECORD_BYTES), b""):
                        saved.write(block)
                    saved.flush()
                    os.fsync(saved.fileno())
                with self.path.open("r+b") as target:
                    target.truncate(offset)
                    target.flush()
                    os.fsync(target.fileno())
                with self.db:
                    self.set_meta("corrupt", str(int(self.meta("corrupt") or 0) + 1))
                LOGGER.warning("Ledger torn export tail preserved; replaying committed event")
                break
        with self.db:
            self.set_meta("export_offset", str(offset))
            self.set_meta("export_seq", str(seq))

    def _export_batch(self) -> int:
        if self.meta("rotate_pending") == "1":
            self._rotate()
        self._recover_tail()
        seq = int(self.meta("export_seq") or 0)
        rows = self.db.execute("SELECT seq,public FROM events WHERE seq>? ORDER BY seq LIMIT ?", (seq, BATCH_SIZE)).fetchall()
        if not rows:
            return 0
        if int(self.meta("export_offset") or 0) >= self.max_segment_bytes:
            self._rotate()
        with self.path.open("ab") as handle:
            for seq, public in rows:
                handle.write((public + "\n").encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
            offset = handle.tell()
        self.point("after_log_fsync")
        with self.db:
            self.set_meta("export_offset", str(offset))
            self.set_meta("export_seq", str(seq))
        return len(rows)

    def iter_latest(self, state: str | None = None) -> Iterator[dict[str, Any]]:
        """Live keyset cursor releases SQLite readers between bounded pages."""
        last = 0
        while True:
            query = "SELECT l.identity_id,e.payload FROM latest l JOIN events e ON e.seq=l.seq WHERE l.identity_id>?"
            args: tuple[Any, ...] = (last,)
            if state:
                query += " AND l.state=?"
                args += (state,)
            rows = self.db.execute(query + " ORDER BY l.identity_id LIMIT ?", args + (BATCH_SIZE,)).fetchall()
            if not rows:
                return
            for last, payload in rows:
                yield json.loads(payload)

    def iter_records(self, locator: str | None = None, *, public: bool = False) -> Iterator[dict[str, Any]]:
        last = 0
        identity_id = self.resolve(locator) if locator is not None else None
        if locator is not None and identity_id is None:
            return
        locators: dict[int, str] = {}
        while True:
            # SỬA (Draft_v5, F9-A): a compacted public copy ('') is recomputed from the payload.
            column = "public,payload,identity_id" if public else "payload"
            query = f"SELECT seq,accepted,{column} FROM events WHERE seq>?"
            args: tuple[Any, ...] = (last,)
            if identity_id is not None:
                query += " AND identity_id=?"
                args += (identity_id,)
            rows = self.db.execute(query + " ORDER BY seq LIMIT ?", args + (BATCH_SIZE,)).fetchall()
            if not rows:
                return
            for values in rows:
                last, accepted = values[0], bool(values[1])
                if public and not values[2]:
                    row = self._recomputed_public(values[3], values[4], accepted, last, locators)
                else:
                    row = json.loads(values[2])
                row.setdefault("accepted", accepted)  # SỬA (Draft_v4, F12): pre-Draft_v4 payloads
                yield row

    def migrate_key(self, locator: str, salt: bytes) -> str:
        """Explicit local migration; old pseudonym aliases remain resolvable."""
        with self.locked(), self.db:
            identity_id, _ = self.identity(locator)
            canonical = self.db.execute("SELECT locator FROM identities WHERE id=?", (identity_id,)).fetchone()[0]
            key = privacy.pseudonymize(canonical, salt=salt, prefix="TASK", length=64)
            existing = self.resolve(key)
            if existing is not None and existing != identity_id:
                raise LedgerConflict("Task key collision")
            self.db.execute("INSERT OR IGNORE INTO aliases VALUES(?,?)", (key, identity_id))
            self.db.execute("UPDATE identities SET task_key=? WHERE id=?", (key, identity_id))
            return key

    def verified_at(self, identity_id: int, generation: int) -> float | None:
        """# MỚI (Draft_v5, F7): last successful deep verification of this generation."""
        try:
            row = self.db.execute("SELECT verified_at FROM verifications WHERE identity_id=? AND generation=?",
                                  (identity_id, generation)).fetchone()
        except sqlite3.OperationalError:  # sidecar created before Draft_v5 and only read since
            return None
        return row[0] if row else None

    def record_verification(self, identity_id: int, generation: int, when: float) -> None:
        """# MỚI (Draft_v5, F7): in-place UPSERT under SQLite's write lock; no event, no audit line.

        Throttled; one row per task (other generations are dropped) keeps it bounded.
        """
        previous = self.verified_at(identity_id, generation)
        if previous is not None and when - previous < VERIFY_THROTTLE_S:
            return
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self.db.execute(_VERIFICATIONS_DDL)
            self.db.execute("INSERT INTO verifications VALUES(?,?,?) ON CONFLICT(identity_id,generation) "
                            "DO UPDATE SET verified_at=excluded.verified_at", (identity_id, generation, when))
            self.db.execute("DELETE FROM verifications WHERE identity_id=? AND generation<>?", (identity_id, generation))
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def compact_public(self, max_events: int, batch_events: int) -> int:
        """# MỚI (Draft_v5, F9-A): empty public copies of durably exported events.

        Only ``seq <= export_seq`` is touched, so export and torn-tail recovery never
        read a compacted row; the audit copy is the JSONL segments, which are never
        deleted. Each batch is one transaction under the lock; ``compact_seq`` makes
        an interrupted run resume idempotently. The first batch marks version 3.
        """
        done = 0
        while done < max_events:
            with self.locked():
                self._export_batch()
                self.db.execute("BEGIN IMMEDIATE")
                try:
                    start = int(self.meta("compact_seq") or 0)
                    end = min(start + min(batch_events, max_events - done), int(self.meta("export_seq") or 0))
                    if end <= start:
                        self.db.rollback()
                        return done
                    if self.meta("version") != str(COMPACTED_VERSION):
                        self.set_meta("version", str(COMPACTED_VERSION))
                    self.db.execute("UPDATE events SET public='' WHERE seq>? AND seq<=?", (start, end))
                    self.set_meta("compact_seq", str(end))
                    self.point("compact_batch")
                    self.db.commit()
                except BaseException:
                    self.db.rollback()
                    raise
            done += end - start
        return done

    def vacuum(self, mode: str) -> dict[str, Any]:
        """# MỚI (Draft_v5, F9-C): explicit space reclamation; never runs implicitly.

        Emptying public copies only shrinks rows in place and frees no page (measured),
        so incremental vacuum would reclaim nothing; ``full`` rewrites the file under
        the lock in one step (needs about twice its size on disk) and truncates the WAL.
        """
        if mode not in ("none", "full"):
            raise ValueError("vacuum must be none or full")
        # Logical size: in WAL mode pages may still live in the -wal file.
        logical = lambda: (self.db.execute("PRAGMA page_count").fetchone()[0]  # noqa: E731
                           * self.db.execute("PRAGMA page_size").fetchone()[0])
        result: dict[str, Any] = {"vacuum": mode, "logical_bytes_before": logical(),
                                  "file_bytes_before": self.db_path.stat().st_size}
        if mode == "full":
            with self.locked():
                self.db.execute("VACUUM")
                self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        result.update(logical_bytes_after=logical(), file_bytes_after=self.db_path.stat().st_size)
        return result

    def stats(self) -> dict[str, int]:
        return {"indexed_tasks": self.db.execute("SELECT count(*) FROM latest").fetchone()[0],
                "events": self.db.execute("SELECT count(*) FROM events").fetchone()[0],
                "corrupt_records": int(self.meta("corrupt") or 0),
                "blank_lines": int(self.meta("blank_lines") or 0),  # MỚI (Draft_v4, F13)
                "compacted_seq": int(self.meta("compact_seq") or 0),  # MỚI (Draft_v5, F9)
                "segments": int(self.meta("segment") or 0) + int(self.path.exists()),
                "schema_version": int(self.meta("version") or SCHEMA_VERSION)}  # SỬA (Draft_v5)

    def import_progress(self) -> dict[str, Any]:
        """# MỚI (Draft_v5, F8-E): counts only, no identifiers."""
        return dict(self.stats(), import_done=self.meta("import_done") == "1",
                    import_offset=int(self.meta("import_offset") or 0),
                    import_size=int(self.meta("import_size") or 0))
