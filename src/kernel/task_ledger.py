"""# SỬA (P13): Indexed transactional execution ledger; scientific math unchanged.

Local APIs preserve legacy task locators. Public JSONL/progress uses pseudonyms.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import socket
import sqlite3
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal

from src.utils import privacy
from src.utils.logger import get_logger
from src.kernel.ledger_store import IndexedLedger, LatestStates, LedgerConflict, STATES, TERMINAL, redact

LOGGER = get_logger("kernel.task_ledger")

DEFAULT_LEDGER_PATH = Path("data/reports/task_ledger.jsonl")
# MỚI (Draft_v4, F11): workspace-scoped default salt, never the current directory.
_SALT_ROOT = Path(__file__).resolve().parents[2]

TaskState = Literal["PENDING", "ADMITTED", "RUNNING", "RETRYING", "DONE", "FAILED", "BLOCKED", "CANCELLED", "RESTARTED"]

# SỬA (Draft_v4): Same-attempt graph for fenced writers (explicit generation or
# lease); retries after a terminal state require new fencing. Unfenced legacy
# writers open a new generation instead of being rejected (see record()).
TRANSITIONS = {
    'PENDING': {'ADMITTED', 'RUNNING', 'FAILED', 'BLOCKED', 'CANCELLED'},
    'ADMITTED': {'RUNNING', 'RETRYING', 'FAILED', 'BLOCKED', 'CANCELLED'},
    'RUNNING': {'DONE', 'FAILED', 'RETRYING', 'BLOCKED', 'CANCELLED'},
    'RETRYING': {'PENDING', 'ADMITTED', 'RUNNING', 'FAILED', 'BLOCKED', 'CANCELLED', 'RESTARTED'},
    'RESTARTED': {'RUNNING', 'FAILED', 'CANCELLED'},
    'BLOCKED': {'PENDING', 'ADMITTED', 'RUNNING', 'RETRYING', 'FAILED', 'CANCELLED'},
    'DONE': set(), 'FAILED': set(), 'CANCELLED': set(),
}
_RESTART_STATES = frozenset({'PENDING', 'RUNNING', 'RETRYING', 'RESTARTED', 'ADMITTED'})
# MỚI (Draft_v4, F10): non-terminal states scanned by reconciliation, one index range each.
_RECONCILE_STATES = ('PENDING', 'ADMITTED', 'RUNNING', 'RETRYING', 'RESTARTED', 'BLOCKED')
_RECONCILE_QUERY = "SELECT identity_id,seq FROM latest WHERE state=? AND identity_id>? ORDER BY identity_id LIMIT ?"
# MỚI (Draft_v5, F10): states that mean "this writer process is executing the task".
# Parked states (PENDING/BLOCKED/RETRYING) may legitimately outlive their writer,
# e.g. scheduler-exported BLOCKED, and never get an implicit owner.
_OWNED_STATES = frozenset({'RUNNING', 'ADMITTED', 'RESTARTED'})
# MỚI (Draft_v5, F7): approved default age of the last deep check for verify='stat'.
DEFAULT_MAX_STAT_AGE_S = 24 * 3600.0

# --------------------------------------------------------------------------- privacy helpers


def _sanitize_for_ledger(raw: str) -> str:
    """Scrub identifiers from text going into the ledger.

    Delegates to ``privacy.sanitize_text`` (single source of truth for the
    redaction pattern list) instead of duplicating a weaker regex set.
    """
    if not isinstance(raw, str):
        return str(raw)
    return privacy.sanitize_text(raw).text


def _truncate_utf8_or_safe_string(raw: str, max_chars: int = 500) -> str:
    """Truncate to max_chars bytes, counting UTF-8 characters as one "char".

    max_chars is a character limit, not a byte limit. A short string is
    returned unchanged; a long string is cut to max_chars and appended with "…".
    """
    if len(raw) <= max_chars:
        return raw
    return raw[:max_chars] + "…"


def _safe_record_value(raw: Any, max_chars: int = 500) -> str:
    """Convert a value to string, sanitize it, then truncate to max_chars.

    Order: str() → sanitize_text() → truncate_utf8_or_safe_string()
    """
    return _truncate_utf8_or_safe_string(
        _sanitize_for_ledger(str(raw) if raw is not None else ""),
        max_chars=max_chars,
    )


# SỬA: Transactional API; legacy positional signatures remain accepted.

def make_task_key(source: str, job: str, params: Mapping[str, Any], *, salt: bytes | None = None) -> str:
    """Stable canonical source/job/params identity; never alters scientific data."""
    canonical = json.dumps([source, job, params], sort_keys=True, separators=(',', ':'), allow_nan=False)
    # SỬA (Draft_v4, F11): env salt first, then the workspace salt file; never CWD-relative.
    key = salt if salt is not None else privacy.get_salt(_SALT_ROOT)
    return privacy.pseudonymize(canonical, salt=key, prefix='TASK', length=64)


def record(task_id: str, state: TaskState, ledger_path: str | Path = DEFAULT_LEDGER_PATH,
           **extra: Any) -> dict[str, Any]:
    """Write a fenced transition; metadata remains additive and bounded.

    Legacy callers can record states but unproven DONE never authorizes skip.
    Leased callers must supply the exact token; completion uses complete_task.

    # SỬA (Draft_v4): a writer without generation/lease is unfenced. Its attempt
    is caller metadata (the kernel restarts it at 0 on every run), commit order
    is authoritative, and an event that cannot continue the current execution
    opens a new generation instead of being rejected or hidden. Explicit
    generation and lease writers keep strict fencing. The returned record
    carries the additive ``accepted`` flag (False: audited, not applied).

    # MỚI (Draft_v5, F10): an active state written without a lease records the
    writing process as its private owner, so reconciliation can close it once
    that process is provably dead.
    """
    if state not in STATES or not isinstance(task_id, str) or not task_id or len(task_id) > 4096:
        raise ValueError('Invalid task identity or state')
    if any(k in extra for k in ('task_key', 'revision', 'completion', 'timestamp', 'pid', 'backend_version', 'owner')):
        raise ValueError('Reserved ledger metadata')
    delivery = extra.pop('delivery_id', None)
    token = extra.pop('lease', None)
    generation = extra.pop('generation', None)
    attempt = extra.pop('attempt', None)
    for value in (generation, attempt):
        if value is not None and (type(value) is not int or not 0 <= value < 2**63):
            raise ValueError('Invalid generation/attempt')
    with IndexedLedger(ledger_path) as store:
        safe = redact(extra, salt=store.salt, locator=task_id)
        request = hashlib.sha256(json.dumps([task_id, state, generation, attempt, token, safe],
                                             sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        delivery_key = privacy.pseudonymize([task_id, delivery], salt=store.salt, length=64) if delivery else None
        owner = _process_owner(store.salt) if token is None and state in _OWNED_STATES else None

        def build(current: dict[str, Any] | None) -> dict[str, Any]:
            old = current or {}
            prior = (old.get('generation', 0), old.get('attempt', 0))
            gen = generation if generation is not None else prior[0]
            att = attempt if attempt is not None else prior[1]
            # SỬA (Draft_v4): a presented token is checked even after reconciliation
            # removed the lease, so a stale owner can never write.
            if old.get('lease') or token is not None:
                _check_lease(old, token)
                if gen != old['generation'] or att != old['attempt']:
                    raise LedgerConflict('Lease generation is immutable')
            if generation is None and token is None:
                # MỚI (Draft_v4, F1/F2): unfenced writer, never rejected for ordering.
                # After a terminal state (other than its exact duplicate), with an
                # attempt counter that went back, or outside the same-attempt graph,
                # the event starts a new execution and therefore a new generation.
                if old and ((old['state'] in TERMINAL and (state, att) != (old['state'], prior[1]))
                            or att < prior[1]
                            or (att == prior[1] and state != old['state']
                                and state not in TRANSITIONS[old['state']])):
                    gen = prior[0] + 1
            else:
                if old.get('state') in TERMINAL and (gen, att) == prior and state != old['state']:
                    raise LedgerConflict('Terminal state requires a new generation' if state in _RESTART_STATES
                                         else 'Terminal state cannot be overwritten in the same attempt')
                if old.get('lease') and state == 'DONE':
                    raise LedgerConflict('Leased completion requires artifact proof')
                if old and (gen, att) == prior and state != old['state'] and state not in TRANSITIONS[old['state']]:
                    raise LedgerConflict('Invalid same-attempt state transition')
            result = dict(safe, state=state, timestamp=time.time(), pid=os.getpid(), generation=gen, attempt=att)
            if old.get('lease'):
                result['lease'] = old['lease']
            elif owner is not None:
                result['owner'] = owner  # MỚI (Draft_v5, F10)
            return result

        return store.mutate(task_id, build, delivery=delivery_key, request=request)


# SỬA (Draft_v5, F8): read APIs use lock-free reader handles. Readers never export
# the audit JSONL; the next writer, import_legacy() or compact() catches it up.

def get_task(task_id: str, ledger_path: str | Path = DEFAULT_LEDGER_PATH) -> dict[str, Any] | None:
    """Indexed local lookup by legacy locator or pseudonym alias."""
    with IndexedLedger(ledger_path, reader=True) as store:
        return store.get(task_id)


def latest_states(ledger_path: str | Path = DEFAULT_LEDGER_PATH) -> Mapping[str, dict[str, Any]]:
    """Read-only live mapping with bounded keyset iteration, not a cohort dict."""
    with IndexedLedger(ledger_path, reader=True) as store:
        return LatestStates(store.path)


def iter_records(ledger_path: str | Path = DEFAULT_LEDGER_PATH, *, public: bool = False) -> Iterator[dict[str, Any]]:
    """Bounded iteration; public=True is the redacted progress/export boundary.

    # SỬA (Draft_v5, F9): rows compacted by compact() carry ``public_recomputed``;
    their audit line is in the JSONL segments.
    """
    with IndexedLedger(ledger_path, reader=True) as store:
        yield from store.iter_records(public=public)


def read_all(ledger_path: str | Path = DEFAULT_LEDGER_PATH) -> list[dict[str, Any]]:
    """Explicit legacy materialization API; never used in the scheduler hot path.

    # SỬA (Draft_v4, F12): events carry ``accepted``; a last-line-wins reader must
    skip ``accepted=False`` (stale fenced events kept only for audit).
    """
    return list(iter_records(ledger_path))


def iter_history(task_id: str, ledger_path: str | Path = DEFAULT_LEDGER_PATH) -> Iterator[dict[str, Any]]:
    """Stream one task's indexed history without scanning other tasks."""
    with IndexedLedger(ledger_path, reader=True) as store:
        yield from store.iter_records(task_id)


def history(task_id: str, ledger_path: str | Path = DEFAULT_LEDGER_PATH) -> list[dict[str, Any]]:
    """Explicit legacy list API; use iter_history for bounded retention readers."""
    return list(iter_history(task_id, ledger_path))


def _owner() -> dict[str, Any]:
    import psutil
    return {'pid': os.getpid(), 'created': psutil.Process().create_time(), 'nonce': uuid.uuid4().hex}


def _owner_alive(owner: Mapping[str, Any]) -> bool | None:
    """PID reuse is fenced by creation time; unknown evidence is not death."""
    import psutil
    try:
        return psutil.Process(owner['pid']).create_time() == owner['created']
    except psutil.NoSuchProcess:
        return False
    except (psutil.AccessDenied, OSError):
        return None


_PROCESS: dict[str, Any] | None = None


def _host(salt: bytes) -> str:
    """# MỚI (Draft_v5, F10): ledger-salted host pseudonym; the raw hostname is never stored."""
    return privacy.pseudonymize(socket.gethostname(), salt=salt, prefix='HOST', length=16)


def _process_owner(salt: bytes) -> dict[str, Any]:
    """# MỚI (Draft_v5, F10): implicit owner of unfenced active states, probed once per process.

    pid + creation time identify the writer (nonce for audit); boot time is
    diagnostic only, so boot-clock drift can never fake a death.
    """
    global _PROCESS
    if _PROCESS is None or _PROCESS['pid'] != os.getpid():
        import psutil
        _PROCESS = {'pid': os.getpid(), 'created': psutil.Process().create_time(), 'nonce': uuid.uuid4().hex,
                    'boot': psutil.boot_time()}
    return dict(_PROCESS, host=_host(salt))


def _owner_dead(owner: Any, host: str) -> bool | None:
    """# MỚI (Draft_v5, F10): True only with evidence on this host; malformed or remote owners are unknown."""
    if not isinstance(owner, Mapping) or owner.get('host') != host or not {'pid', 'created'} <= owner.keys():
        return None
    alive = _owner_alive(owner)
    return None if alive is None else not alive


def _ttl(ttl_s: float) -> float:
    if not math.isfinite(ttl_s) or ttl_s <= 0:
        raise ValueError('Lease TTL must be positive and finite')
    return ttl_s


def _check_lease(current: Mapping[str, Any], token: Any) -> None:
    if not isinstance(token, dict) or current.get('lease', {}).get('token') != token:
        raise LedgerConflict('Stale lease owner')
    if current['lease']['expires'] <= time.time():
        raise LedgerConflict('Lease expired')
    if current.get('state') in TERMINAL:
        raise LedgerConflict('Lease already terminal')


def acquire_lease(task_id: str, ledger_path: str | Path = DEFAULT_LEDGER_PATH, *, ttl_s: float = 60.0,
                  supersede_done: bool = False) -> dict[str, Any]:
    """Allocate generation/attempt/owner atomically; no process is terminated.

    # SỬA (Draft_v4, F6): a proven completion is never buried by a duplicate or
    late delivery. It is re-run only after is_done() invalidated it (stale
    provenance or artifact) or with an explicit ``supersede_done=True``.
    """
    ttl_s = _ttl(ttl_s)
    owner = _owner()
    with IndexedLedger(ledger_path) as store:
        def build(current: dict[str, Any] | None) -> dict[str, Any]:
            old = current or {}
            if old.get('state') == 'DONE' and old.get('completion') and not supersede_done:
                raise LedgerConflict('Task already completed with proof')
            lease = old.get('lease')
            if lease and old.get('state') not in TERMINAL and lease['expires'] > time.time():
                if _owner_alive(lease['token']['owner']) is not False:
                    raise LedgerConflict('Task already leased')
            token = {'generation': old.get('generation', 0) + 1,
                     'attempt': old.get('attempt', -1) + 1, 'owner': owner}
            return {'state': 'RUNNING', 'generation': token['generation'], 'attempt': token['attempt'],
                    'lease': {'token': token, 'expires': time.time() + ttl_s}, 'timestamp': time.time(), 'pid': os.getpid()}
        return store.mutate(task_id, build)['lease']['token']


def renew_lease(task_id: str, token: dict[str, Any], ledger_path: str | Path = DEFAULT_LEDGER_PATH,
                *, ttl_s: float = 60.0) -> None:
    ttl_s = _ttl(ttl_s)
    with IndexedLedger(ledger_path) as store:
        def build(current: dict[str, Any] | None) -> dict[str, Any]:
            _check_lease(current or {}, token)
            return dict(current, lease={'token': token, 'expires': time.time() + ttl_s}, timestamp=time.time())
        store.mutate(task_id, build)


def reconcile_stale_leases(ledger_path: str | Path = DEFAULT_LEDGER_PATH, *, limit: int = 256) -> int:
    """Bounded CAS reconciliation; no kill/terminate calls and no result queue.

    # SỬA (Draft_v5, F10): an unleased active state whose implicit owner is provably
    dead on this host becomes FAILED(reason='owner_dead') in the same generation;
    alive, unknown or remote owners are left untouched.
    """
    if not 1 <= limit <= 4096:
        raise ValueError('Reconciliation limit outside budget')
    changed = 0
    with IndexedLedger(ledger_path) as store:
        host = _host(store.salt)
        # Persist a keyset cursor so a live early lease cannot starve later tasks.
        after = int(store.meta('reconcile_after') or 0)
        # SỬA (Draft_v4, F10): merge one ordered index range per state instead of
        # sorting every non-terminal task after the cursor; same rows and order.
        # One read transaction keeps the six ranges on a single WAL snapshot.
        store.db.execute('BEGIN')
        try:
            heads = [row for state in _RECONCILE_STATES
                     for row in store.db.execute(_RECONCILE_QUERY, (state, after, limit)).fetchall()]
        finally:
            store.db.rollback()
        rows = sorted(heads)[:limit]
        for identity_id, seq in rows:
            candidate = json.loads(store.db.execute("SELECT payload FROM events WHERE seq=?", (seq,)).fetchone()[0])
            lease = candidate.get('lease')
            if lease:
                def build(current: dict[str, Any] | None) -> dict[str, Any]:
                    if not current or current['revision'] != candidate['revision']:
                        raise LedgerConflict('Lease changed during reconciliation')
                    if lease['expires'] > time.time() and _owner_alive(lease['token']['owner']) is not False:
                        raise LedgerConflict('Owner still active or unknown')
                    result = dict(current, state='RETRYING', generation=current['generation'] + 1,
                                  timestamp=time.time(), reason='stale_lease')
                    result.pop('lease', None)
                    return result
            elif candidate.get('owner') and candidate.get('state') in _OWNED_STATES:
                # MỚI (Draft_v5, F10): no TTL for implicit owners; only proven death counts.
                def build(current: dict[str, Any] | None) -> dict[str, Any]:
                    if not current or current['revision'] != candidate['revision']:
                        raise LedgerConflict('Owner changed during reconciliation')
                    if _owner_dead(current.get('owner'), host) is not True:
                        raise LedgerConflict('Owner still active or unknown')
                    result = dict(current, state='FAILED', timestamp=time.time(), reason='owner_dead')
                    result.pop('owner', None)
                    return result
            else:
                continue
            try:
                store.mutate(candidate['task_id'], build)
                changed += 1
            except LedgerConflict:
                pass
        with store.locked(), store.db:
            store.set_meta('reconcile_after', str(rows[-1][0] if len(rows) == limit else 0))
    return changed


def _fingerprints(values: Mapping[str, str]) -> dict[str, str]:
    if set(values) != {'input', 'config', 'model'}:
        raise ValueError('Input/config/model fingerprints are required')
    if any(not isinstance(v, str) or len(v) != 64 or any(c not in '0123456789abcdef' for c in v) for v in values.values()):
        raise ValueError('Fingerprints must be SHA256 hex digests')
    return dict(values)


def _artifact(path: str | Path) -> dict[str, Any]:
    """Stream bytes and bind identity/stat; detect replacement during validation."""
    # Keep the requested locator so a later symlink retarget is also detected.
    p = Path(os.path.abspath(Path(path).expanduser()))
    digest = hashlib.sha256()
    with p.open('rb') as handle:
        before = os.fstat(handle.fileno())
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
        after = os.fstat(handle.fileno())
    current = p.stat()
    if _stat_identity(before) != _stat_identity(after) or _stat_identity(after) != _stat_identity(current):
        raise LedgerConflict('Artifact changed during validation')
    return {'path': str(p), 'sha256': digest.hexdigest(), 'identity': list(_stat_identity(current))}


def _stat_identity(stat: os.stat_result) -> tuple[int, ...]:
    """# SỬA (Draft_v5, F7): module level so verify='stat' shares the proof identity."""
    # Windows fstat/stat ctime semantics differ on Python 3.14. Birthtime
    # is stable; on older Windows Python ctime is the creation time.
    # SỬA (Draft_v4, F5): st_dev is excluded; for the same file Windows
    # CPython 3.10 reports the 32-bit volume serial and 3.12+ the 64-bit one.
    stamp = getattr(stat, 'st_birthtime_ns', stat.st_ctime_ns) if os.name == 'nt' else stat.st_ctime_ns
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stamp


def _artifact_matches(recorded: Mapping[str, Any], version: int) -> bool:
    """# MỚI (Draft_v4, F5): version 1 proofs stored st_dev first; it is ignored."""
    current = _artifact(recorded['path'])
    identity = list(recorded['identity'])[1:] if version == 1 else list(recorded['identity'])
    return (current['path'], current['sha256'], current['identity']) == (recorded['path'], recorded['sha256'], identity)


def _stat_matches(recorded: Mapping[str, Any], version: int) -> bool:
    """# MỚI (Draft_v5, F7): identity only, no content read (verify='stat')."""
    identity = list(recorded['identity'])[1:] if version == 1 else list(recorded['identity'])
    return list(_stat_identity(Path(recorded['path']).stat())) == identity


def _output_keys(paths: Iterable[str | Path]) -> list[str]:
    """# MỚI (Draft_v4, F4): spelling-independent output set (case, drive letter, link, order)."""
    return sorted(os.path.normcase(os.path.realpath(Path(p).expanduser())) for p in paths)


def complete_task(task_id: str, token: dict[str, Any], outputs: list[str | Path],
                  fingerprints: Mapping[str, str], contract: str,
                  validator: Callable[[list[Path]], bool], ledger_path: str | Path = DEFAULT_LEDGER_PATH) -> dict[str, Any]:
    """Commit DONE only after contract validation and stable streaming proofs."""
    if not outputs or len(outputs) > 32 or not contract or len(contract) > 200:
        raise ValueError('Completion requires 1..32 artifacts and a contract version')
    fingerprints = _fingerprints(fingerprints)
    proofs = [_artifact(path) for path in outputs]
    if len({p['path'] for p in proofs}) != len(proofs):
        raise ValueError('Duplicate completion artifacts')
    if validator([Path(p['path']) for p in proofs]) is not True:
        raise LedgerConflict('Artifact contract rejected')
    if proofs != [_artifact(path) for path in outputs]:
        raise LedgerConflict('Artifacts changed during contract validation')
    # SỬA (Draft_v4, F5): version 2 = artifact identity without st_dev.
    completion = {'version': 2, 'generation': token['generation'], 'fingerprints': fingerprints,
                  'contract': contract, 'artifacts': proofs}
    with IndexedLedger(ledger_path) as store:
        def build(current: dict[str, Any] | None) -> dict[str, Any]:
            _check_lease(current or {}, token)
            return dict(current, state='DONE', completion=completion, timestamp=time.time())
        return store.mutate(task_id, build)


def is_done(task_id: str, ledger_path: str | Path = DEFAULT_LEDGER_PATH, outputs: list[str] | None = None,
            *, expected_generation: int | None = None, fingerprints: Mapping[str, str] | None = None,
            contract: str | None = None, verify: str = 'deep',
            max_stat_age_s: float = DEFAULT_MAX_STAT_AGE_S) -> bool:
    """A DONE marker alone never authorizes skip; current provenance is required.

    Legacy calls remain valid but fail closed until the caller supplies current
    fingerprints and contract. Changed artifacts are invalidated by revision CAS.

    # SỬA (Draft_v5, F7): ``verify='stat'`` (opt-in) trusts the recorded digest while
    every file identity is unchanged and the last deep check of this generation
    (or its completion) is at most ``max_stat_age_s`` old; otherwise it verifies
    deep. Approved residual risk: a same-size in-place edit with restored
    timestamps on Windows, or bit rot, stays undetected until the next deep check.
    A successful deep check is recorded in place, without an event.
    """
    if verify not in ('deep', 'stat'):
        raise ValueError("verify must be 'deep' or 'stat'")
    if not math.isfinite(max_stat_age_s) or max_stat_age_s < 0:
        raise ValueError('max_stat_age_s must be finite and non-negative')
    with IndexedLedger(ledger_path, reader=True) as store:
        current = store.get(task_id)
        if not current or current['state'] != 'DONE':
            return False
        if expected_generation is not None and expected_generation != current.get('generation'):
            # A stale requester must never invalidate a newer completed attempt.
            return False
        proof = current.get('completion')
        if not proof or fingerprints is None or contract is None:
            return False
        valid = (proof.get('version') in (1, 2) and proof.get('generation') == current.get('generation')
                 and (expected_generation is None or expected_generation == current['generation'])
                 and proof.get('fingerprints') == _fingerprints(fingerprints) and proof.get('contract') == contract)
        identity_id = store.resolve(task_id)
        deep = verify == 'deep'
        if valid and not deep:
            checked = store.verified_at(identity_id, current['generation']) or current.get('timestamp', 0)
            deep = time.time() - checked > max_stat_age_s
        try:
            artifacts = proof['artifacts']
            valid = valid and bool(artifacts) and len(artifacts) <= 32
            if outputs is not None:
                # SỬA (Draft_v4, F4): the same files under another spelling or order are
                # the same outputs; a genuinely different set is still stale (item 5).
                valid = valid and _output_keys(outputs) == _output_keys(p['path'] for p in artifacts)
            matches = _artifact_matches if deep else _stat_matches
            valid = valid and all(matches(p, proof['version']) for p in artifacts)
        except (OSError, ValueError, KeyError, TypeError, LedgerConflict):
            valid = False
        if valid:
            # Do not return a stale DONE if an attempt changed while hashing.
            fresh = store.get(task_id)
            if not (fresh and fresh['revision'] == current['revision']):
                return False
            if deep:
                try:
                    store.record_verification(identity_id, current['generation'], time.time())
                except sqlite3.OperationalError:
                    LOGGER.warning("Deep verification not recorded; the next stat check verifies deep")
            return True
    def invalidate(fresh: dict[str, Any] | None) -> dict[str, Any]:
        if not fresh or fresh['revision'] != current['revision']:
            raise LedgerConflict('Completion changed while validating')
        return {'state': 'PENDING', 'generation': current['generation'] + 1,
                'attempt': current['attempt'], 'timestamp': time.time(), 'reason': 'completion_invalidated'}
    # SỬA (Draft_v5, F8): invalidation is the only write, on a locked handle (revision CAS).
    with IndexedLedger(ledger_path) as store:
        try:
            store.mutate(task_id, invalidate)
        except LedgerConflict:
            pass
    return False


def import_legacy(ledger_path: str | Path = DEFAULT_LEDGER_PATH, *, max_batches: int | None = None) -> dict[str, Any]:
    """# MỚI (Draft_v5, F8-E): explicit, resumable legacy JSONL import in bounded batches.

    Each batch commits its replay offset, so repeated calls resume; the first API
    call still imports everything as before. Once complete, the call also catches up
    pending audit export. Returns counts only, never identifiers.
    """
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError('max_batches must be a positive integer')
    with IndexedLedger(ledger_path, import_batches=max_batches) as store:
        progress = store.import_progress()
    LOGGER.info("Ledger legacy import: done=%s offset=%d/%d events=%d corrupt=%d",
                progress['import_done'], progress['import_offset'], progress['import_size'],
                progress['events'], progress['corrupt_records'])
    return progress


def compact(ledger_path: str | Path = DEFAULT_LEDGER_PATH, *, max_events: int = 10_000_000,
            vacuum: str = 'none', batch_events: int = 4096) -> dict[str, Any]:
    """# MỚI (Draft_v5, F9): explicit maintenance; never called from record().

    Empties SQLite public copies of events whose audit line is durable in a JSONL
    segment (segments are never deleted). Disk space returns only with
    ``vacuum='full'`` (one exclusive rewrite); ``'none'`` leaves the file size as is.
    States, proofs, dedup and accepted flags are untouched; iter_records(public=True)
    recomputes compacted rows and marks them ``public_recomputed``.
    """
    if vacuum not in ('none', 'full'):
        raise ValueError('vacuum must be none or full')
    if type(max_events) is not int or max_events < 0 or type(batch_events) is not int or not 1 <= batch_events <= 65536:
        raise ValueError('Compaction budget outside limits')
    with IndexedLedger(ledger_path) as store:
        compacted = store.compact_public(max_events, batch_events)
        result = store.vacuum(vacuum)
        result.update(compacted_events=compacted, stats=store.stats())
    return result


def migrate_key(task_id: str, salt: bytes, ledger_path: str | Path = DEFAULT_LEDGER_PATH) -> str:
    """Explicit local salt migration retains historical lookup aliases."""
    with IndexedLedger(ledger_path) as store:
        return store.migrate_key(task_id, salt)


def reset_data(ledger_path: str | Path = DEFAULT_LEDGER_PATH) -> dict[str, Any]:
    """Preserve authoritative index and all append-only history."""
    path = Path(ledger_path).expanduser()
    if path.exists() or path.with_name(path.name + '.sqlite3').exists():
        raise PermissionError('Task ledger history is protected from reset')
    return {'ledger_path': str(path), 'status': 'absent'}
