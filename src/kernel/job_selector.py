"""# MỚI (P15): bounded, content-addressed job selectors and output ownership.

Scientific formulas, row order and legacy CLI defaults are untouched. Registry
records are private local locators; public telemetry contains hashes only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from typing import Any, Iterable, Iterator

from src.utils.artifact_transactions import OutputOwner, atomic_write_json, file_sha256

MAX_RECORD = 32768
STAGES = frozenset(('01', '02', '03', '03b', '04', '04b'))
REQUIRED = {
    '01': {'raw_dir', 'output', 'clinical'},
    '02': {'manifest', 'mask_dir'},
    '03': {'manifest', 'mask_dir', 'patch_dir', 'partial_manifest_dir', 'output'},
    '03b': {'input_dir', 'patch_dir', 'output', 'mode', 'size'},
    '04': {'manifest', 'feature_dir', 'backbone', 'model_id', 'device', 'batch_size', 'num_workers', 'prefetch_factor'},
    '04b': {'feature_dir', 'output_dir', 'backbone', 'model_id', 'device', 'batch_size', 'num_workers'},
}
PATH_PARAMS = frozenset(('raw_dir', 'clinical', 'manifest', 'mask_dir', 'patch_dir', 'partial_manifest_dir',
                        'output', 'input_dir', 'feature_dir', 'output_dir', 'manifest_index_dir',
                        'source_map', 'patch_map', 'registry', 'wsi_dir'))


class SelectorError(ValueError):
    """A job selector is missing, ambiguous, incompatible or changed."""


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_dump(value).encode()).hexdigest()


def _safe_id(value: Any) -> str:
    if (not isinstance(value, str) or not value or len(value.encode('utf-8')) > 200
            or value[-1] in ' .' or value in ('.', '..')
            or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in value)
            or value.split('.')[0].upper() in {'CON', 'PRN', 'AUX', 'NUL',
                                             *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}):
        raise SelectorError('Unsafe slide identity')
    return value


def output_claims(record: dict[str, Any]) -> tuple[Path, ...]:
    """Derive claims from actual stage outputs, never a caller's optional list."""
    stage, p, slide = record['stage'], record['params'], record['slide_id']
    if stage == '01':
        values = [Path(p['output'])]
    elif stage == '02':
        root = Path(p['mask_dir'])
        values = [root/f'{slide}.png', root/f'{slide}_thumb.png', root/f'{slide}_mask_meta.json']
    elif stage in ('03', '03b'):
        values = [Path(p['patch_dir'])/slide, Path(p['output'])]
        if stage == '03':
            values.append(Path(p['partial_manifest_dir'])/f'{slide}.csv')
        else:
            path = Path(p['output'])
            values.append(path.with_name(path.stem+'_ingest_statuses.csv'))
    elif stage == '04':
        values = [Path(p['feature_dir'])/f'{slide}.h5']
    else:
        source, root = Path(record['source']), Path(p['feature_dir'])
        try:
            relative = source.relative_to(root)
        except ValueError as exc:
            raise SelectorError('04b source outside feature root') from exc
        values = [Path(p['output_dir'])/relative]
    return tuple(sorted(set(v.resolve() for v in values), key=lambda v: str(v).casefold()))


def validate_record(record: dict[str, Any]) -> None:
    """Fail before dispatch; no implicit paths, overwrite or scientific policy."""
    keys = {'version', 'stage', 'slide_id', 'source', 'page', 'params', 'ram_mb', 'vram_mb', 'depends_on'}
    if not isinstance(record, dict) or set(record) != keys or record['version'] != 1:
        raise SelectorError('Invalid job record schema')
    stage, p = record['stage'], record['params']
    if stage not in STAGES or not isinstance(p, dict) or len(p) > 64:
        raise SelectorError('Invalid stage parameters')
    if not REQUIRED[stage] <= p.keys() or any(k.startswith('child_') or k in {'job_registry', 'job_key', 'config', 'slide_limit', 'limit'} for k in p):
        raise SelectorError('Missing explicit paths/model/loader params or forbidden cohort override')
    if stage != '01':
        _safe_id(record['slide_id'])
    elif record['slide_id'] is not None:
        raise SelectorError('Stage01 discovery must be a separate job')
    if not isinstance(record['source'], str) or not Path(record['source']).is_absolute():
        raise SelectorError('Absolute source required')
    if type(record['page']) is not int or record['page'] < 0:
        raise SelectorError('Invalid source page')
    for key in PATH_PARAMS & p.keys():
        if p[key] is not None and (not isinstance(p[key], str) or not Path(p[key]).is_absolute()):
            raise SelectorError('Registry paths must be absolute')
    for key in ('ram_mb', 'vram_mb'):
        if isinstance(record[key], bool) or not isinstance(record[key], (float, int)) or not math.isfinite(record[key]) or record[key] < 0:
            raise SelectorError('Invalid resource estimate')
    if record['ram_mb'] <= 0:
        raise SelectorError('Measured positive RAM admission estimate required')
    if stage in ('04', '04b'):
        if p['device'] not in ('cpu', 'cuda'):
            raise SelectorError('Selected jobs require explicit cpu/cuda admission')
        if (p['device'] == 'cuda') != (record['vram_mb'] > 0):
            raise SelectorError('GPU admission estimate does not match device')
        if p['device'] == 'cuda' and (p.get('vram_budget_gb', 0)*1024 != record['vram_mb']):
            raise SelectorError('Explicit VRAM allocator cap must equal reserved budget')
        if not 0 <= p['num_workers'] <= 32 or (stage == '04' and not 1 <= p['prefetch_factor'] <= 16):
            raise SelectorError('Loader queue exceeds job cap')
    elif record['vram_mb']:
        raise SelectorError('CPU stage cannot reserve GPU memory')
    if stage == '03b' and p.get('append'):
        raise SelectorError('Selected job cannot append other slides')
    deps = record['depends_on']
    if not isinstance(deps, list) or len(deps) > 32 or any(not _key(k) for k in deps):
        raise SelectorError('Invalid dependency keys')
    if len(_dump(record).encode()) > MAX_RECORD:
        raise SelectorError('Job record exceeds metadata budget')
    output_claims(record)


def _key(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


class JobRegistry:
    """Streamed SQLite registry; digest keys pin every parameter in each child."""

    def __init__(self, path: str | Path, *, writable: bool = False) -> None:
        self.path = Path(path).resolve()
        if writable:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path.as_uri()+('?mode=rwc' if writable else '?mode=ro'), uri=True)
        self.db.execute('PRAGMA cache_size=-2048')
        self.db.execute('PRAGMA temp_store=FILE')
        if writable:
            self.db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
                CREATE TABLE IF NOT EXISTS jobs(seq INTEGER PRIMARY KEY, key TEXT UNIQUE, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS claims(path TEXT PRIMARY KEY COLLATE NOCASE, key TEXT NOT NULL);''')
        else:
            self.db.execute('PRAGMA query_only=ON')

    def add(self, record: dict[str, Any]) -> str:
        validate_record(record)
        key, payload = _digest(record), _dump(record)
        with self.db:
            self.db.execute('INSERT INTO jobs(key,payload) VALUES(?,?)', (key, payload))
            for path in output_claims(record):
                self.db.execute('INSERT INTO claims VALUES(?,?)', (os.path.normcase(str(path)), key))
        return key

    def get(self, key: str) -> dict[str, Any]:
        if not _key(key):
            raise SelectorError('Malformed registry key')
        rows = self.db.execute('SELECT payload FROM jobs WHERE key=? LIMIT 2', (key,)).fetchall()
        if len(rows) != 1 or len(rows[0][0]) > MAX_RECORD:
            raise SelectorError('Selector must match exactly one bounded job')
        record = json.loads(rows[0][0])
        validate_record(record)
        if _digest(record) != key:
            raise SelectorError('Registry record changed')
        return record

    def items(self) -> Iterator[tuple[str, dict[str, Any]]]:
        seq = 0
        while True:
            rows = self.db.execute('SELECT seq,key FROM jobs WHERE seq>? ORDER BY seq LIMIT 128', (seq,)).fetchall()
            if not rows:
                return
            for seq, key in rows:
                yield key, self.get(key)

    def close(self) -> None:
        self.db.close()


def parse_stage_args(parser: argparse.ArgumentParser, stage: str) -> argparse.Namespace:
    """One shared CLI selector; the normal stage parser validates all params."""
    parser.add_argument('--job-registry')
    parser.add_argument('--job-key')
    probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    probe.add_argument('--job-registry')
    probe.add_argument('--job-key')
    selected, rest = probe.parse_known_args()
    if selected.job_registry is None and selected.job_key is None:
        return parser.parse_args()
    if not selected.job_registry or not selected.job_key or rest or len(sys.argv[1:]) != 4:
        raise SelectorError('Use exactly --job-registry PATH --job-key KEY, without other overrides')
    registry = JobRegistry(selected.job_registry)
    try:
        record = registry.get(selected.job_key)
    finally:
        registry.close()
    if record['stage'] != stage:
        raise SelectorError('Selector stage mismatch')
    actions = {a.dest: a for a in parser._actions}
    argv: list[str] = []
    for key, value in record['params'].items():
        action = actions.get(key)
        if action is None or key in ('help', 'job_registry', 'job_key'):
            raise SelectorError('Unknown stage parameter')
        if value is None:
            continue
        if isinstance(action, argparse.BooleanOptionalAction):
            if type(value) is not bool:
                raise SelectorError('Boolean parameter required')
            argv.append(action.option_strings[0 if value else 1])
        elif isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            if type(value) is not bool:
                raise SelectorError('Boolean parameter required')
            if value == action.const:
                argv.append(action.option_strings[0])
            elif value != action.default:
                raise SelectorError('Boolean value cannot be represented by CLI')
        else:
            if isinstance(value, (dict, list, bool)):
                raise SelectorError('Scalar stage parameter required')
            argv += [action.option_strings[0], str(value)]
    args = parser.parse_args(argv)
    args.job_registry, args.job_key, args.job_record = selected.job_registry, selected.job_key, record
    if record['page'] != 0:
        raise SelectorError('UNSUPPORTED_PAGE: reader route only supports page zero')
    return args


def selected_manifest_row(args: argparse.Namespace) -> dict[str, str]:
    """Index a slide manifest once per immutable stat snapshot, then exact lookup.

Rows retain their original order/payload; duplicate selected IDs fail. A changed
input invalidates the index. This is selection metadata, never a resume proof.
"""
    record = args.job_record
    source = Path(args.manifest).resolve()
    def stamp() -> tuple[int, int, int]:
        st = source.stat()
        return st.st_size, st.st_mtime_ns, st.st_ctime_ns
    before = stamp()
    cache = Path(args.job_registry).resolve().parent / '.selector-index'
    cache.mkdir(exist_ok=True)
    target = cache / (_digest([str(source), before])+'.sqlite')
    from src.kernel.ledger_store import _FileLock
    with _FileLock(Path(str(target)+'.lock'), timeout_s=60):
        if not target.exists():
            fd, name = tempfile.mkstemp(dir=cache, suffix='.sqlite')
            os.close(fd)
            temp = Path(name)
            db = sqlite3.connect(temp)
            try:
                db.executescript('PRAGMA cache_size=-2048; PRAGMA temp_store=FILE; CREATE TABLE rows(id TEXT, payload TEXT); CREATE INDEX ids ON rows(id);')
                with source.open(encoding='utf-8-sig', newline='') as stream:
                    for row in csv.DictReader(stream):
                        payload = _dump(row)
                        if len(payload) > MAX_RECORD:
                            raise SelectorError('Manifest row exceeds metadata budget')
                        db.execute('INSERT INTO rows VALUES(?,?)', (row.get('slide_id'), payload))
                if stamp() != before:
                    raise SelectorError('Manifest changed during selection')
                db.commit()
                db.close()
                os.replace(temp, target)
            finally:
                db.close()
                temp.unlink(missing_ok=True)
    db = sqlite3.connect(target.as_uri()+'?mode=ro', uri=True)
    try:
        rows = db.execute('SELECT payload FROM rows WHERE id=? LIMIT 2', (record['slide_id'],)).fetchall()
    finally:
        db.close()
    if len(rows) != 1 or stamp() != before:
        raise SelectorError('Selector must match exactly one unchanged manifest row')
    row = json.loads(rows[0][0])
    if Path(row.get('wsi_path', '')).resolve() != Path(record['source']).resolve():
        raise SelectorError('Selected source disagrees with manifest')
    if str(row.get('page', '0') or '0') != str(record['page']):
        raise SelectorError('Selected page disagrees with manifest')
    return row


@contextmanager
def selected_job(args: argparse.Namespace) -> Iterator[None]:
    """Hold all output owners for the complete job and emit bounded telemetry."""
    record = getattr(args, 'job_record', None)
    if record is None:
        yield
        return
    report: dict[str, Any] = dict(key=args.job_key, inference_pid=os.getpid(), stage=record['stage'],
                                  status='FAILED', reason='INTERRUPTED', peak_vram_bytes=None)
    try:
        with ExitStack() as stack:
            identity = _digest([record['source'], record['page'], record['slide_id']])
            created: list[tuple[Path, Path]] = []
            try:
                for path in output_claims(record):
                    stack.enter_context(OutputOwner(str(path)+'.p15.lock'))
                    owner_file = Path(str(path)+'.p15-owner.json')
                    if owner_file.exists():
                        if owner_file.stat().st_size > 4096 or json.loads(owner_file.read_text()) != {'identity': identity}:
                            raise SelectorError('Output is bound to another source/page')
                    else:
                        atomic_write_json(owner_file, {'identity': identity})
                        created.append((owner_file, path))
                yield
            except BaseException:
                # MỚI (P15 review F6): a binding written by THIS failed attempt for an output
                # that was never published is removed while every owner lock is still held.
                # Bindings of existing outputs (partial or earlier generations) are kept.
                for owner_file, path in created:
                    if not path.exists():
                        owner_file.unlink(missing_ok=True)
                raise
            report.update(status='DONE', reason='OK')
    except BaseException as exc:
        report['reason'] = type(exc).__name__
        # SỬA: model loaders may wrap a real CUDA OOM in SystemExit; inspect
        # bounded typed causes, never publish exception messages/identifiers.
        cause: BaseException | None = exc
        for _ in range(8):
            if cause is None:
                break
            if type(cause).__name__ == 'OutOfMemoryError':
                report['reason'] = 'CUDA_OOM'
                break
            cause = cause.__cause__ or cause.__context__
        if isinstance(exc, SelectorError) and str(exc) in {'NO_PATCHES', 'NO_SUPPORTED_IMAGES', 'INPUT_REJECTED'}:
            report['reason'] = str(exc)
        raise
    finally:
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            report['peak_vram_bytes'] = torch.cuda.max_memory_allocated()
            report['peak_vram_reserved_bytes'] = torch.cuda.max_memory_reserved()
        report_path = os.environ.get('HE_P15_REPORT')
        if report_path:
            atomic_write_json(Path(report_path), report)


def rebind_outputs(registry: str | Path, key: str, *, force: bool = False) -> dict[str, int]:
    """# MỚI (P15 review F6): explicit rebind of a job's output claims to its current source/page.

    ``selected_job`` binds every claimed output path to (source, page, slide) in ``.p15-owner.json``
    so a second source can never write it silently. After the data moved (new absolute source) the
    user rebinds on purpose: a claim whose output does not exist is rebound; a claim whose output
    exists is rebound only with ``force=True`` (the stage still refuses to replace it without its own
    --overwrite). Every output owner lock is held, so no selected job of these outputs runs meanwhile;
    all claims are checked before any binding is replaced (no partial rebind). Counts only, no paths.
    """
    job_registry = JobRegistry(registry)
    try:
        record = job_registry.get(key)
    finally:
        job_registry.close()
    identity = _digest([record['source'], record['page'], record['slide_id']])
    counts = {'rebound': 0, 'rebound_existing_output': 0, 'already_bound': 0, 'unbound': 0}
    with ExitStack() as stack:
        claims = output_claims(record)
        for path in claims:
            stack.enter_context(OutputOwner(str(path)+'.p15.lock'))
        pending: list[tuple[Path, bool]] = []
        for path in claims:
            owner_file = Path(str(path)+'.p15-owner.json')
            if not owner_file.exists():
                counts['unbound'] += 1
                continue
            try:
                bound = json.loads(owner_file.read_text()) if owner_file.stat().st_size <= 4096 else None
            except ValueError:
                bound = None
            if bound == {'identity': identity}:
                counts['already_bound'] += 1
                continue
            if path.exists() and not force:
                raise SelectorError('Existing output is bound to another source/page; review it, then rebind with force')
            pending.append((owner_file, path.exists()))
        for owner_file, existing_output in pending:
            atomic_write_json(owner_file, {'identity': identity}, expected_sha256=file_sha256(owner_file))
            counts['rebound_existing_output' if existing_output else 'rebound'] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    """# MỚI (P15 review F6): ``python -m src.kernel.job_selector rebind --job-registry R --job-key K [--force]``."""
    parser = argparse.ArgumentParser(description='P15 job registry maintenance')
    commands = parser.add_subparsers(dest='command', required=True)
    rebind = commands.add_parser('rebind', help="Rebind a job's output claims to its current source/page")
    rebind.add_argument('--job-registry', required=True)
    rebind.add_argument('--job-key', required=True)
    rebind.add_argument('--force', action='store_true', help='Also rebind claims whose output already exists')
    args = parser.parse_args(argv)
    try:
        print(json.dumps(rebind_outputs(args.job_registry, args.job_key, force=args.force)))
    except SelectorError as exc:
        print(f'Rebind refused: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
