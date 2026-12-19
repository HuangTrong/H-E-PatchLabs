"""# MỚI (P14): Durable bounded DAG scheduling; no scientific computations.

The wrapper owns exactly one job's child process lifetime. Supervisory threads
are NOT process isolation. The P14 CLI only supplies deterministic stubs; P15
must validate real child cleanup before enabling production dispatch.
"""
from __future__ import annotations

import inspect
import hashlib
from itertools import islice
import json
import math
import os
import queue
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from src.kernel import task_ledger
from src.kernel.ledger_store import LedgerLockTimeout, _FileLock

# SỬA (P14 review F4): the default resource domain is the machine (every user, shell and
# TEMP/TMP value), no longer a $TEMP file. An explicit path keeps a file-lock domain.
MACHINE_DOMAIN = 'machine'
DEFAULT_DOMAIN: str | Path = MACHINE_DOMAIN
TERMINAL = ('done', 'failed', 'blocked', 'cancelled', 'skipped', 'infra_failed', 'worker_error')
PAGE = 256


class SchedulerConfigurationError(ValueError):
    """The complete graph must validate before any job can run."""


class _MachineDomainLock:
    """# MỚI (P14 review F4): one orchestrator per machine resource domain.

    Windows: a named kernel mutex in the Global namespace used as an existence lock.
    The handle is non-inheritable, so stage children never hold the domain; it is
    closed on release or by the OS when the owner process dies (no stale file).
    A mutex owned by another user is not openable (ACCESS_DENIED): still "held".
    Elsewhere: a fixed /tmp file lock, independent of TMPDIR.
    """
    NAME = r'Global\he-patch-pipeline.scheduler.domain'
    PATH = Path('/tmp/he-patch-pipeline.scheduler.domain.lock')

    def __init__(self) -> None:
        self._handle: Any = None
        self._api: Any = None
        self._file: _FileLock | None = None

    def __enter__(self) -> _MachineDomainLock:
        if os.name != 'nt':
            lock = _FileLock(self.PATH, timeout_s=0)
            lock.__enter__()
            self._file = lock
            return self
        import ctypes
        from ctypes import wintypes
        api = ctypes.WinDLL('kernel32', use_last_error=True)
        api.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        api.CreateMutexW.restype = wintypes.HANDLE
        api.CloseHandle.argtypes = [wintypes.HANDLE]
        api.CloseHandle.restype = wintypes.BOOL
        ctypes.set_last_error(0)  # never read a stale ERROR_ALREADY_EXISTS of an earlier call
        handle = api.CreateMutexW(None, False, self.NAME)
        error = ctypes.get_last_error()
        if not handle:
            if error == 5:  # ERROR_ACCESS_DENIED: another user's live orchestrator
                raise LedgerLockTimeout('Resource domain is owned by another orchestrator')
            raise ctypes.WinError(error)
        if error == 183:  # ERROR_ALREADY_EXISTS
            api.CloseHandle(handle)
            raise LedgerLockTimeout('Resource domain is owned by another orchestrator')
        self._api, self._handle = api, handle
        return self

    def __exit__(self, *args: Any) -> None:
        if self._handle:
            self._api.CloseHandle(self._handle)
            self._handle = None
        if self._file is not None:
            self._file.__exit__()
            self._file = None


class ScheduleStore:
    """Private local scheduler ledger: bounded pages, atomic state/event updates."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, timeout=30, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            PRAGMA cache_size=-4096;
            PRAGMA temp_store=FILE;
            CREATE TABLE IF NOT EXISTS runs (
                generation INTEGER PRIMARY KEY, status TEXT NOT NULL,
                requested INTEGER NOT NULL DEFAULT 0, summary TEXT);
            CREATE TABLE IF NOT EXISTS jobs (
                seq INTEGER PRIMARY KEY, run INTEGER NOT NULL, key TEXT NOT NULL,
                spec TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
                remaining INTEGER NOT NULL, attempt INTEGER NOT NULL DEFAULT 0,
                available REAL NOT NULL DEFAULT 0, admitted INTEGER NOT NULL DEFAULT 0,
                error TEXT, exported INTEGER NOT NULL DEFAULT 0, UNIQUE(run,key));
            CREATE INDEX IF NOT EXISTS ready ON jobs(run,state,remaining,available,seq);
            CREATE INDEX IF NOT EXISTS outbox ON jobs(run,exported,seq);
            CREATE INDEX IF NOT EXISTS result_page ON jobs(run,seq);
            CREATE TABLE IF NOT EXISTS edges (
                run INTEGER NOT NULL, parent TEXT NOT NULL, child TEXT NOT NULL,
                PRIMARY KEY(run,parent,child));
            CREATE INDEX IF NOT EXISTS children ON edges(run,child,parent);
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY, run INTEGER NOT NULL, job INTEGER NOT NULL,
                attempt INTEGER NOT NULL, state TEXT NOT NULL, error TEXT,
                UNIQUE(run,job,attempt,state));
        ''')
        # MỚI (P15): additive per-attempt numeric telemetry, bounded by wrapper.
        if 'telemetry' not in {r[1] for r in self.db.execute('PRAGMA table_info(jobs)')}:
            self.db.execute("ALTER TABLE jobs ADD COLUMN telemetry TEXT")
        with self.db:
            # Domain ownership is already held: old owners cannot still dispatch.
            self.db.execute("UPDATE runs SET status='interrupted' WHERE status IN ('loading','running')")
            self.run = self.db.execute("INSERT INTO runs(status) VALUES ('loading')").lastrowid

    def add(self, tasks: Iterable[Any]) -> int:
        """Stream declarations into transactions; fn is unused on wrapper dispatch."""
        count = 0
        try:
            for task in tasks:
                deps = tuple(islice(task.depends_on, 33))
                if (not task.task_id or len(task.task_id) > 4096 or len(deps) > 32
                        or len(set(deps)) != len(deps) or task.task_id in deps):
                    raise SchedulerConfigurationError('Invalid task identity/dependencies')
                if len(task.inputs) > 32 or len(task.outputs) > 32:
                    raise SchedulerConfigurationError('Task declaration exceeds metadata budget')
                spec = dict(stage=task.stage, slide_id=task.slide_id,
                            inputs=[str(p) for p in task.inputs], outputs=[str(p) for p in task.outputs],
                            gpu=bool(task.gpu_required), ram=task.ram_estimate_mb,
                            vram=task.vram_estimate_mb, resume=task.resume_proof)
                raw = json.dumps(spec, allow_nan=False, separators=(',', ':'))
                if len(raw.encode('utf-8')) > 32768 or len(spec['inputs']) > 32 or len(spec['outputs']) > 32:
                    raise SchedulerConfigurationError('Task declaration exceeds metadata budget')
                self.db.execute('INSERT INTO jobs(run,key,spec,remaining) VALUES (?,?,?,?)',
                                (self.run, task.task_id, raw, len(deps)))
                self.db.executemany('INSERT INTO edges VALUES (?,?,?)',
                                    ((self.run, parent, task.task_id) for parent in deps))
                count += 1
                if count % PAGE == 0:
                    self.db.commit()
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        with self.db:
            self.db.execute('UPDATE runs SET requested=(SELECT count(*) FROM jobs WHERE run=?) WHERE generation=?',
                            (self.run, self.run))
        return count

    def validate(self) -> None:
        """Disk Kahn traversal; stale files never substitute for an edge."""
        missing = self.db.execute('''SELECT 1 FROM edges e LEFT JOIN jobs j
            ON j.run=e.run AND j.key=e.parent WHERE e.run=? AND j.seq IS NULL LIMIT 1''', (self.run,)).fetchone()
        if missing:
            raise SchedulerConfigurationError('Missing predecessor in this generation')
        self.db.executescript('''DROP TABLE IF EXISTS temp.topology;
            CREATE TEMP TABLE topology (key TEXT PRIMARY KEY, degree INTEGER);
            CREATE INDEX topology_ready ON topology(degree,key);''')
        with self.db:
            self.db.execute('INSERT INTO topology SELECT key,remaining FROM jobs WHERE run=?', (self.run,))
        while True:
            rows = self.db.execute('SELECT key FROM topology WHERE degree=0 LIMIT ?', (PAGE,)).fetchall()
            if not rows:
                break
            with self.db:
                for row in rows:
                    self.db.execute('''UPDATE topology SET degree=degree-1 WHERE key IN
                        (SELECT child FROM edges WHERE run=? AND parent=?)''', (self.run, row[0]))
                    self.db.execute('DELETE FROM topology WHERE key=?', (row[0],))
        if self.db.execute('SELECT 1 FROM topology LIMIT 1').fetchone():
            raise SchedulerConfigurationError('Dependency cycle')
        self.db.execute('DROP TABLE topology')
        with self.db:
            self.db.execute("UPDATE runs SET status='running' WHERE generation=?", (self.run,))

    def ready(self, limit: int) -> list[sqlite3.Row]:
        """Only bounded ready declarations leave the indexed pending store."""
        if not 0 <= limit <= 4096:
            raise ValueError('Ready page exceeds scheduler budget')
        return self.db.execute('''SELECT * FROM jobs WHERE run=? AND state='pending'
            AND remaining=0 AND available<=? ORDER BY available,seq LIMIT ?''',
                               (self.run, time.monotonic(), limit)).fetchall()

    def transition(self, seq: int, state: str, error: str | None = None) -> None:
        """Called under lock and transaction; one event per attempt/state."""
        row = self.db.execute('SELECT attempt FROM jobs WHERE seq=? AND run=?', (seq, self.run)).fetchone()
        self.db.execute('UPDATE jobs SET state=?,error=? WHERE seq=? AND run=?', (state, error, seq, self.run))
        self.db.execute('INSERT OR IGNORE INTO events(run,job,attempt,state,error) VALUES (?,?,?,?,?)',
                        (self.run, seq, row[0], state, error))

    def finish(self, seq: int, attempt: int, state: str, error: str | None = None) -> bool:
        """Fence duplicate/late completion; successors belong to this run only."""
        row = self.db.execute('SELECT key,attempt,state FROM jobs WHERE run=? AND seq=?', (self.run, seq)).fetchone()
        if not row or row['attempt'] != attempt or row['state'] not in ('queued', 'running'):
            return False
        self.transition(seq, state, error)
        if state in ('done', 'skipped'):
            # SỬA: Rowid lookup avoids a scan of all pending jobs per completion.
            self.db.execute('''UPDATE jobs SET remaining=remaining-1 WHERE seq IN
                (SELECT (SELECT seq FROM jobs WHERE run=? AND key=e.child)
                 FROM edges e WHERE e.run=? AND e.parent=?) AND state='pending' ''',
                            (self.run, self.run, row['key']))
        else:
            # SQLite temp_store=FILE bounds recursive traversal of wide descendants.
            self.db.execute('''WITH RECURSIVE descendants(key) AS (
                SELECT child FROM edges WHERE run=? AND parent=? UNION
                SELECT e.child FROM edges e JOIN descendants d ON e.parent=d.key WHERE e.run=?)
                UPDATE jobs SET state='blocked',error='predecessor_failed'
                WHERE seq IN (SELECT (SELECT seq FROM jobs WHERE run=? AND key=d.key)
                             FROM descendants d) AND state='pending' ''',
                            (self.run, row['key'], self.run, self.run))
        return True

    def summary(self) -> dict[str, Any]:
        """Reconcile every persisted requested job, including unadmitted failures."""
        with self.lock:
            counts = {state: 0 for state in TERMINAL}
            counts.update({r[0]: r[1] for r in self.db.execute(
                'SELECT state,count(*) FROM jobs WHERE run=? GROUP BY state', (self.run,))})
            requested, admitted = self.db.execute(
                'SELECT count(*),coalesce(sum(admitted),0) FROM jobs WHERE run=?', (self.run,)).fetchone()
            terminal = sum(counts[s] for s in TERMINAL)
            infra = counts['infra_failed'] + counts['worker_error']
            status = self.db.execute('SELECT status FROM runs WHERE generation=?', (self.run,)).fetchone()[0]
            code = 2 if terminal != requested or infra or status in ('invalid', 'interrupted') else (
                0 if counts['done'] + counts['skipped'] == requested else 1)
            return dict(generation=self.run, requested=requested, admitted=admitted,
                        completed=counts['done'], failed=counts['failed'] + infra,
                        blocked=counts['blocked'], cancelled=counts['cancelled'], skipped=counts['skipped'],
                        unfinished=requested-terminal, counts=counts, exit_code=code)

    def results(self) -> Iterator[dict[str, Any]]:
        """Keyset result reader, never a cohort-sized list."""
        after = 0
        while True:
            with self.lock:
                rows = self.db.execute('''SELECT seq,key,state,attempt,error,telemetry FROM jobs
                    WHERE run=? AND seq>? ORDER BY seq LIMIT ?''', (self.run, after, PAGE)).fetchall()
            if not rows:
                return
            for row in rows:
                yield dict(task_id=row['key'], status=row['state'], attempt=row['attempt'], error=row['error'],
                           telemetry=json.loads(row['telemetry']) if row['telemetry'] else {})
            after = rows[-1]['seq']

    def export(self, ledger_path: Path) -> None:
        """Recoverable terminal outbox into P13; never overwrite artifact proofs."""
        namespace = hashlib.sha256(str(self.path.resolve()).encode()).hexdigest()
        while True:
            with self.lock:
                rows = self.db.execute('''SELECT seq,key,state,attempt,error,telemetry FROM jobs
                    WHERE run=? AND exported=0 ORDER BY seq LIMIT ?''', (self.run, PAGE)).fetchall()
            if not rows:
                break
            for row in rows:
                if row['state'] not in TERMINAL:
                    raise RuntimeError('Unreconciled scheduler export')
                state = {'done': 'DONE', 'skipped': 'DONE', 'blocked': 'BLOCKED',
                         'cancelled': 'CANCELLED'}.get(row['state'], 'FAILED')
                # Scheduler accounting identity is separate from artifact identity.
                key = task_ledger.make_task_key(namespace, row['key'], {'run': self.run})
                task_ledger.record(key, state, ledger_path, generation=self.run,
                                   attempt=row['attempt'], delivery_id=f'{self.run}:{row["seq"]}',
                                   scheduler_status=row['state'], error=row['error'],
                                   telemetry=json.loads(row['telemetry']) if row['telemetry'] else {})
            with self.lock, self.db:
                self.db.executemany('UPDATE jobs SET exported=1 WHERE seq=?', ((r['seq'],) for r in rows))
        with self.lock, self.db:
            self.db.execute('''INSERT OR IGNORE INTO events(run,job,attempt,state,error)
                SELECT run,seq,attempt,state,error FROM jobs WHERE run=?''', (self.run,))
            self.db.execute('UPDATE runs SET summary=? WHERE generation=?',
                            (json.dumps(self.summary()), self.run))


class Dispatcher:
    """Bounded supervisory dispatch, durable DAG admission and completion barrier.

    start -> enqueue/enqueue_many -> wait -> shutdown. enqueue adds declarations;
    seal/wait validates the entire request before launching. get_results streams.
    A noncooperative wrapper causes exit 2 and retains its resource domain lock
    until it returns: Python threads cannot safely be killed.
    """

    def __init__(self, budget: Any, ledger_path: str | Path = task_ledger.DEFAULT_LEDGER_PATH,
                 timeout_s: float | None = None, max_retries: int = 1,
                 stage_wrapper_fn: Callable[..., dict[str, Any]] | None = None, *,
                 resource_domain: str | Path = DEFAULT_DOMAIN, retry_delay_s: float = 0.05,
                 deadline: float | None = None, termination_grace_s: float = 30.0) -> None:
        for name in ('max_workers', 'max_concurrent_slides', 'max_concurrent_gpu_tasks', 'queue_maxsize'):
            value = getattr(budget, name)
            if type(value) is not int or not 1 <= value <= 4096:
                raise SchedulerConfigurationError('Invalid concurrency/queue budget')
        for name in ('ram_mb', 'vram_mb', 'ram_safety_margin_mb', 'vram_safety_margin_mb'):
            if not math.isfinite(getattr(budget, name)) or getattr(budget, name) < 0:
                raise SchedulerConfigurationError('Invalid resource budget')
        # SỬA (P15 review F5): vram_mb=0 is a CPU-only host (GPU tasks are rejected at
        # enqueue); only a positive GPU budget smaller than its margin is invalid.
        if (budget.ram_mb <= budget.ram_safety_margin_mb or 0 < budget.vram_mb < budget.vram_safety_margin_mb
                or type(max_retries) is not int or not 0 <= max_retries <= 100
                or not math.isfinite(retry_delay_s) or retry_delay_s < 0):
            raise SchedulerConfigurationError('Invalid resource/retry budget')
        timeout_s = 3600.0 if timeout_s is None else timeout_s
        if not math.isfinite(timeout_s) or timeout_s <= 0 or (deadline is not None and not math.isfinite(deadline)):
            raise SchedulerConfigurationError('Finite positive timeout required')
        # MỚI (P14 review F1): bounded time a wrapper may spend confirming job-tree
        # termination after its deadline/cancel (measured CUDA teardown up to 0.891 s).
        if (type(termination_grace_s) not in (int, float) or not math.isfinite(termination_grace_s)
                or termination_grace_s < 0):
            raise SchedulerConfigurationError('Finite nonnegative termination grace required')
        if not callable(stage_wrapper_fn):
            raise SchedulerConfigurationError('Wrapper callable required')
        self.budget, self.ledger_path = budget, Path(ledger_path)
        self.timeout_s, self.max_retries = timeout_s, max_retries
        self.stage_wrapper_fn, self.retry_delay_s, self.deadline = stage_wrapper_fn, retry_delay_s, deadline
        self.termination_grace_s = float(termination_grace_s)
        self._domain: str | Path = (MACHINE_DOMAIN if isinstance(resource_domain, str) and resource_domain == MACHINE_DOMAIN
                                    else Path(resource_domain).resolve())
        self._task_queue: queue.Queue[Any] = queue.Queue(maxsize=budget.queue_maxsize)
        self._cancel, self._stop, self._wake = threading.Event(), threading.Event(), threading.Event()
        self._workers: list[threading.Thread] = []
        self._active: dict[int, tuple[bool, float | None]] = {}
        self._started = self._sealed = self._closed = False
        self._coordinator: threading.Thread | None = None
        self._domain_lock: Any = None
        self._store_lock: _FileLock | None = None  # MỚI (P14 review F2)
        self._fault: str | None = None
        self._loading_invalid = False
        self.queue_high_water = 0

    def start(self) -> None:
        if self._started:
            raise RuntimeError('Dispatcher already started')
        if self._domain == MACHINE_DOMAIN:
            lock: Any = _MachineDomainLock()
        else:
            self._domain.parent.mkdir(parents=True, exist_ok=True)
            lock = _FileLock(self._domain, timeout_s=0)
        lock.__enter__()
        self._domain_lock = lock
        try:
            store_path = self.ledger_path.with_name(self.ledger_path.name + '.scheduler.sqlite3')
            store_path.parent.mkdir(parents=True, exist_ok=True)
            # MỚI (P14 review F2): one live owner per scheduler store, whatever its domain.
            # The recovery below rewrites earlier runs; a second orchestrator on the same
            # ledger is rejected here instead of failing the first one's live jobs.
            self._store_lock = _FileLock(store_path.with_name(store_path.name + '.owner.lock'), timeout_s=0)
            self._store_lock.__enter__()
            # MỚI (PB-011, P13 Draft_v5 caller): bounded incremental close of P13 RUNNING
            # entries whose writer process is provably dead; live/unknown owners untouched.
            task_ledger.reconcile_stale_leases(self.ledger_path)
            self.store = ScheduleStore(store_path)
            # SỬA: Replay terminal outboxes; interrupted work is explicit failure,
            # never completion proof or an admission shortcut in the new run.
            current, previous = self.store.run, 0
            try:
                while True:
                    row = self.store.db.execute('''SELECT generation FROM runs WHERE generation>? AND generation<?
                        AND (summary IS NULL OR EXISTS (SELECT 1 FROM jobs WHERE run=runs.generation AND exported=0))
                        ORDER BY generation LIMIT 1''',
                                                (previous, current)).fetchone()
                    if not row:
                        break
                    previous = self.store.run = row[0]
                    with self.store.db:
                        self.store.db.execute("UPDATE jobs SET state='worker_error',error='previous_owner_interrupted' WHERE run=? AND state IN ('running','queued')", (previous,))
                        self.store.db.execute("UPDATE jobs SET state='cancelled',error='previous_owner_interrupted' WHERE run=? AND state='pending'", (previous,))
                    self.store.export(self.ledger_path)
            finally:
                self.store.run = current
            self._started = True
        except BaseException:
            self._release_domain()
            raise

    def enqueue(self, task: Any) -> None:
        self.enqueue_many((task,))

    def enqueue_many(self, tasks: Iterable[Any]) -> int:
        """Durably ingest finite iterable; no task can run before seal validates it."""
        if not self._started or self._sealed or self._closed or self._loading_invalid:
            raise RuntimeError('Dispatcher is not accepting declarations')
        def checked() -> Iterator[Any]:
            for task in tasks:
                # SỬA (P15 review F5): only GPU/VRAM tasks need VRAM headroom; a CPU-only
                # budget (vram_mb=0) rejects them explicitly instead of every task.
                needs_gpu = bool(task.gpu_required) or task.vram_estimate_mb > 0
                if needs_gpu and self.budget.vram_mb == 0:
                    raise SchedulerConfigurationError('GPU task requires a GPU budget; vram_mb=0 is CPU-only')
                if (not math.isfinite(task.ram_estimate_mb) or not math.isfinite(task.vram_estimate_mb)
                        or task.ram_estimate_mb < 0 or task.vram_estimate_mb < 0
                        or task.ram_estimate_mb > self.budget.ram_mb-self.budget.ram_safety_margin_mb
                        or (needs_gpu and task.vram_estimate_mb > self.budget.vram_mb-self.budget.vram_safety_margin_mb)):
                    raise SchedulerConfigurationError('Task exceeds safe resource budget; pre-split required')
                yield task
        try:
            with self.store.lock:
                return self.store.add(checked())
        except BaseException:
            self._loading_invalid = True
            with self.store.db:
                self.store.db.execute("UPDATE runs SET status='invalid' WHERE generation=?", (self.store.run,))
            self._fault = 'configuration'
            raise

    def seal(self) -> None:
        if self._sealed:
            return
        if self._fault:
            raise SchedulerConfigurationError('Invalid declaration stream')
        try:
            with self.store.lock:
                self.store.validate()
        except BaseException:
            with self.store.db:
                self.store.db.execute("UPDATE runs SET status='invalid' WHERE generation=?", (self.store.run,))
            self._fault = 'configuration'
            raise
        self._sealed = True
        try:
            for i in range(self.budget.max_workers):
                worker = threading.Thread(target=self._worker, name=f'p14-worker-{i}', daemon=True)
                worker.start()
                self._workers.append(worker)
            self._coordinator = threading.Thread(target=self._feed, name='p14-admission', daemon=True)
            self._coordinator.start()
        except BaseException:
            self._coordinator = None
            self._fault = 'worker_start_failure'
            self.cancel()
            self._stop.set()
            raise

    def cancel(self) -> None:
        self._cancel.set()
        self._wake.set()

    def _feed(self) -> None:
        cancelled_at: float | None = None
        try:
            while not self._stop.is_set():
                if self._fault:
                    break
                if self.deadline is not None and time.monotonic() >= self.deadline:
                    self.cancel()
                with self.store.lock, self.store.db:
                    if self._cancel.is_set():
                        cancelled_at = cancelled_at or time.monotonic()
                        self.store.db.execute("UPDATE jobs SET state='cancelled' WHERE run=? AND state='pending'", (self.store.run,))
                    else:
                        capacity = self.budget.queue_maxsize - self._task_queue.qsize()
                        for row in self.store.ready(max(0, capacity)):
                            self.store.transition(row['seq'], 'queued')
                            try:
                                self._task_queue.put_nowait(row['seq'])
                            except queue.Full:
                                # Preserve pending state; retry after consumer/cancel/deadline wake.
                                self.store.db.execute("UPDATE jobs SET state='pending' WHERE seq=?", (row['seq'],))
                                break
                            self.queue_high_water = max(self.queue_high_water, self._task_queue.qsize())
                    has_work = self.store.db.execute("SELECT 1 FROM jobs WHERE run=? AND state IN ('pending','queued','running') LIMIT 1", (self.store.run,)).fetchone()
                    if not has_work and self._task_queue.unfinished_tasks == 0:
                        break
                    if not all(w.is_alive() for w in self._workers):
                        self._fault = 'worker_death'
                        self.cancel()
                        break
                    now = time.monotonic()
                    # SỬA (P14 review F1): configurable termination grace, not a fixed 0.25 s.
                    if cancelled_at is not None and self._active and now-cancelled_at > self.termination_grace_s:
                        self._fault = 'uncooperative_cancellation'
                        break
                    if any(start is not None and now-start > self.timeout_s + self.termination_grace_s
                           for _, start in self._active.values()):
                        self._fault = 'uncooperative_wrapper_timeout'
                        self.cancel()
                        break
                self._wake.wait(0.01)
                self._wake.clear()
        except BaseException:
            self._fault = 'scheduler_infrastructure'
            self.cancel()
        finally:
            self._stop.set()
            self._wake.set()

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                seq = self._task_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                if seq is None:  # Compatibility poison pill; always accounted exactly once.
                    return
                self._execute(seq)
            except BaseException:
                self._fault = 'worker_infrastructure'
                self.cancel()
                try:
                    with self.store.lock, self.store.db:
                        row = self.store.db.execute('SELECT attempt FROM jobs WHERE seq=?', (seq,)).fetchone()
                        if row:
                            self.store.finish(seq, row[0], 'worker_error', self._fault)
                except Exception:
                    pass  # Shutdown retries durable reconciliation; never exit 0.
            finally:
                with self.store.lock:
                    self._active.pop(seq, None)
                self._task_queue.task_done()
                self._wake.set()

    def _execute(self, seq: int) -> None:
        with self.store.lock:
            row = self.store.db.execute('SELECT * FROM jobs WHERE seq=?', (seq,)).fetchone()
            spec = json.loads(row['spec'])
        # Owner tokens are reserved only when capacity is available. No job
        # holds a slide token while waiting on another owner's GPU token.
        while True:
            with self.store.lock, self.store.db:
                if self._cancel.is_set() or self._stop.is_set():
                    self.store.finish(seq, row['attempt'], 'cancelled')
                    return
                ram = sum(v[2] for v in self._reservations())
                vram = sum(v[3] for v in self._reservations())
                # SỬA (P15 review F5): a CPU job (no GPU, no VRAM) never waits on VRAM headroom.
                cpu_only = not spec['gpu'] and not spec['vram']
                if (len(self._active) < self.budget.max_concurrent_slides
                        and (not spec['gpu'] or sum(v[0] for v in self._active.values()) < self.budget.max_concurrent_gpu_tasks)
                        and ram + spec['ram'] <= self.budget.ram_mb-self.budget.ram_safety_margin_mb
                        and (cpu_only or vram + spec['vram'] <= self.budget.vram_mb-self.budget.vram_safety_margin_mb)):
                    self._active[seq] = (spec['gpu'], time.monotonic())
                    self.store.transition(seq, 'running')
                    self.store.db.execute('UPDATE jobs SET admitted=1 WHERE seq=?', (seq,))
                    break
            self._cancel.wait(0.01)
        proof = spec['resume']
        state, error = 'failed', None
        result: Any = None
        try:
            if proof and task_ledger.is_done(row['key'], self.ledger_path, outputs=spec['outputs'],
                    expected_generation=proof['generation'], fingerprints=proof['fingerprints'], contract=proof['contract']):
                state = 'skipped'
            elif not all(Path(p).exists() for p in spec['inputs']):
                state, error = 'failed', 'MissingInputs'
            else:
                kwargs = dict(stage=spec['stage'], slide_id=spec['slide_id'], task_id=row['key'],
                              timeout_s=self.timeout_s, ram_limit_mb=spec['ram'] or self.budget.ram_mb)
                params = inspect.signature(self.stage_wrapper_fn).parameters
                if 'vram_limit_mb' in params:
                    kwargs['vram_limit_mb'] = spec['vram']
                if 'cancel_event' in params:
                    kwargs['cancel_event'] = self._cancel
                if 'deadline' in params:
                    kwargs['deadline'] = min(self.deadline or math.inf, time.monotonic()+self.timeout_s)
                result = self.stage_wrapper_fn(**kwargs)
                if not isinstance(result, dict) or result.get('status') not in ('done', 'failed', 'cancelled'):
                    state, error = 'infra_failed', 'InvalidOrMissingResult'
                else:
                    state = result['status']
                    # MỚI: allowlisted numeric telemetry/categories only; no raw tails.
                    reason = result.get('error')
                    error = None if state == 'done' else (reason if isinstance(reason, str) and
                        len(reason) <= 64 and reason.replace('_', '').isalnum() else 'StageFailure')
                    names = ('worker_pid', 'inference_pid', 'duration_s', 'peak_tree_rss_bytes',
                             'peak_job_commit_bytes', 'peak_vram_bytes', 'peak_vram_reserved_bytes',
                             'rss_samples', 'peak_members', 'termination_confirmed', 'exitcode')
                    telemetry = {k: result[k] for k in names if k in result and
                                 (result[k] is None or isinstance(result[k], (bool, int, float)))}
                    with self.store.lock, self.store.db:
                        self.store.db.execute('UPDATE jobs SET telemetry=? WHERE seq=?', (json.dumps(telemetry), seq))
        except Exception as exc:
            state, error = 'infra_failed', type(exc).__name__
        except BaseException as exc:
            state, error = 'worker_error', type(exc).__name__
        with self.store.lock, self.store.db:
            elapsed = time.monotonic()-self._active[seq][1]
            # SỬA (P14 review F1): a wrapper reporting its own TIMEOUT with confirmed job-tree
            # termination failed THIS job (exit 1, not retried); its teardown up to
            # termination_grace_s belongs to that outcome. Any other late return, or one
            # beyond the grace, stays an infrastructure error (WrapperExceededDeadline).
            confirmed_timeout = (state == 'failed' and error == 'TIMEOUT' and isinstance(result, dict)
                                 and result.get('termination_confirmed') is True)
            if elapsed > self.timeout_s + self.termination_grace_s or (elapsed > self.timeout_s and not confirmed_timeout):
                state, error = 'worker_error', 'WrapperExceededDeadline'
            elif self._cancel.is_set() and state not in ('infra_failed', 'worker_error'):
                state = 'cancelled'
            if (state == 'failed' and row['attempt'] < self.max_retries
                    and error not in ('MissingInputs', 'TIMEOUT')):
                self.store.transition(seq, 'retrying', error)
                self.store.db.execute("UPDATE jobs SET state='pending',attempt=attempt+1,available=? WHERE seq=?",
                                      (time.monotonic()+self.retry_delay_s*(row['attempt']+1), seq))
            else:
                self.store.finish(seq, row['attempt'], state, error)

    def _reservations(self) -> Iterator[tuple[bool, float | None, float, float]]:
        for seq, (gpu, start) in self._active.items():
            spec = json.loads(self.store.db.execute('SELECT spec FROM jobs WHERE seq=?', (seq,)).fetchone()[0])
            yield gpu, start, spec['ram'], spec['vram']

    def wait(self, timeout_s: float | None = None) -> dict[str, Any]:
        self.seal()
        self._coordinator.join(timeout_s)
        if self._coordinator.is_alive():
            self.cancel()
            self._coordinator.join(0.5)
            if self._coordinator.is_alive():
                self._fault = 'completion_deadline'
                self._stop.set()
        return self.summary()

    def summary(self) -> dict[str, Any]:
        result = self.store.summary()
        if self._fault:
            result.update(exit_code=2, infrastructure_error=self._fault)
        result['queue_high_water'] = self.queue_high_water
        # MỚI (P14 review F4): the resource domain actually used, without a raw path.
        result['resource_domain'] = (MACHINE_DOMAIN if self._domain == MACHINE_DOMAIN else
                                     'file:' + hashlib.sha256(str(self._domain).encode()).hexdigest()[:16])
        return result

    def shutdown(self, wait_s: float = 60.0) -> None:
        """No poison-pill insertion: bounded shutdown cannot lose saturated pills."""
        if not self._started or self._closed:
            return
        try:
            if not self._sealed and not self._fault:
                self.seal()
            if self._coordinator:
                self._coordinator.join(max(0, wait_s))
                if self._coordinator.is_alive():
                    self.cancel()
                    self._coordinator.join(0.5)
                    if self._coordinator.is_alive():
                        self._fault = 'shutdown_deadline'
        finally:
            self._stop.set()
            for worker in self._workers:
                worker.join(0.1)
            while True:
                try:
                    seq = self._task_queue.get_nowait()
                except queue.Empty:
                    break
                try:
                    if seq is not None:
                        with self.store.lock, self.store.db:
                            row = self.store.db.execute('SELECT attempt FROM jobs WHERE seq=?', (seq,)).fetchone()
                            self.store.finish(seq, row[0], 'cancelled')
                except Exception:
                    self._fault = 'ledger_reconciliation_failure'
                finally:
                    self._task_queue.task_done()
            try:
                with self.store.lock, self.store.db:
                    self.store.db.execute("UPDATE jobs SET state='cancelled' WHERE run=? AND state='pending'", (self.store.run,))
                    if self._fault:
                        self.store.db.execute("UPDATE jobs SET state='worker_error',error=? WHERE run=? AND state IN ('queued','running')", (self._fault, self.store.run))
                    self.store.db.execute("UPDATE runs SET status=? WHERE generation=?", ('invalid' if self._fault else 'finished', self.store.run))
                self.store.export(self.ledger_path)
            except Exception:
                self._fault = 'ledger_export_failure'
                try:
                    with self.store.lock, self.store.db:
                        self.store.db.execute("UPDATE runs SET status='invalid' WHERE generation=?", (self.store.run,))
                        self.store.db.execute('UPDATE runs SET summary=? WHERE generation=?',
                                              (json.dumps(self.summary()), self.store.run))
                except Exception:
                    pass  # Broken persistence stays an explicit infrastructure error.
            finally:
                # SỬA: A persistence failure cannot leak an idle owner's domain lock.
                if any(w.is_alive() for w in self._workers):
                    self._fault = self._fault or 'owner_still_alive'
                    threading.Thread(target=self._release_after_owners, daemon=True).start()
                else:
                    self._release_domain()
                self._closed = True

    def _release_after_owners(self) -> None:
        for worker in self._workers:
            worker.join()
        self._release_domain()

    def _release_domain(self) -> None:
        # SỬA (P14 review F2): the store owner lock lives exactly as long as the domain.
        if self._store_lock is not None:
            self._store_lock.__exit__()
            self._store_lock = None
        if self._domain_lock:
            self._domain_lock.__exit__()
            self._domain_lock = None

    def get_results(self) -> Iterator[dict[str, Any]]:
        return self.store.results()

    @property
    def n_pending(self) -> int:
        """All unfinished work, including running and disk-pending declarations."""
        return self.store.summary()['unfinished']
