"""# MỚI: fresh OS process per 02/03/03b slide, using existing computation.

The parent handles descriptors and a disk catalog only. Workers call the
existing stage _main with one selected source. Cohort publication is delegated
to the original merge writers in a separate process; formulas, row order and
artifact schemas remain unchanged. The gated DAG production runner is unused.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any, Iterator
import uuid

from src.gui.catalog import ROOT, _parser_for, get_stage
from src.kernel import task_ledger
from src.kernel.process_supervisor import supervise
from src.utils.artifact_transactions import OutputOwner, atomic_write_json, _plain_path
from src.utils.logger import get_logger

LOGGER = get_logger("gui.isolated_stage")
STAGES = frozenset({"02", "03", "03b"})
MAX_METADATA_BYTES = 32768


class IsolationUnconfirmed(RuntimeError):
    """Admission must stop when the prior process tree has no cleanup proof."""


def wrap_command(command: list[str], storage: Path, ram_gb: float, timeout_s: float) -> list[str]:
    """Wrap cohort-only stages; keep all other public CLI commands unchanged."""
    if len(command) < 3 or command[1] != "-B":
        return command
    stage = next((stage for stage in STAGES if Path(command[2]).resolve() == get_stage(stage).script), None)
    if stage is None:
        return command
    if not math.isfinite(ram_gb) or ram_gb <= 0 or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Finite positive process budgets required")
    run = Path(storage).resolve() / "run" / uuid.uuid4().hex
    return [command[0], "-B", "-m", "src.gui.isolated_stage", "--stage", stage,
            "--rss-mb", str(max(1, int(ram_gb * 1024))), "--timeout", str(timeout_s),
            "--run-dir", str(run), "--", *command[3:]]


def _connection(path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    suffix = "?mode=ro" if readonly else "?mode=rwc"
    database = sqlite3.connect(path.resolve().as_uri() + suffix, uri=True)
    database.execute("PRAGMA cache_size=-1024")
    database.execute("PRAGMA temp_store=FILE")
    return database


def _safe_slide(value: Any) -> str:
    # Use the existing identifier/path guard; it performs no scientific work.
    from src.kernel.job_selector import _safe_id
    return _safe_id(value)


def _store(database: sqlite3.Connection, identity: str, payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    if len(serialized.encode("utf-8")) > MAX_METADATA_BYTES:
        raise ValueError("Slide metadata exceeds bounded descriptor budget")
    # Windows Path ordering uses Python str.lower, not Unicode casefold or
    # Windows native LCMapStringEx (whose dotted-I handling differs as well).
    sort_identity = identity.lower() if os.name == "nt" else identity
    database.execute("INSERT INTO sources(identity,payload) VALUES(?,?)", (sort_identity, serialized))


def _discover(stage: str, args: argparse.Namespace, database: sqlite3.Connection) -> int:
    """Preflight sources into SQLite, keeping one metadata row in memory."""
    database.execute("CREATE TABLE sources(seq INTEGER PRIMARY KEY,identity TEXT UNIQUE,payload TEXT NOT NULL)")
    if stage in {"02", "03"}:
        source = _plain_path(args.manifest)
        limit = getattr(args, "limit", None)
        if limit is not None and limit < 0:
            raise ValueError("A negative cohort limit is not supported by isolated execution")
        with source.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or not {"slide_id", "wsi_path"} <= set(reader.fieldnames):
                raise ValueError("Manifest requires slide_id and wsi_path")
            for number, row in enumerate(reader):
                if limit is not None and number >= limit:
                    break
                # Existing stage _main skips rows missing these two fields.
                if not row.get("slide_id") or not row.get("wsi_path"):
                    continue
                slide = _safe_slide(row["slide_id"])
                _plain_path(row["wsi_path"])
                _store(database, slide, {"row": row})
    else:
        root = _plain_path(args.input_dir)
        if not root.is_dir():
            raise FileNotFoundError("Input directory unavailable")
        # Preserve the original Path sort without a cohort-sized list.
        with os.scandir(root) as entries:
            for entry in entries:
                attributes = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
                if entry.is_symlink() or attributes & 0x400:
                    raise ValueError("Linked/reparse slide groups are not supported")
                if entry.is_dir(follow_symlinks=False):
                    slide = _safe_slide(entry.name)
                    _store(database, str(Path(entry.path)), {"source": entry.path, "slide_id": slide})
        if database.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 0:
            raise FileNotFoundError("No slide groups found")
    database.commit()
    return int(database.execute("SELECT COUNT(*) FROM sources").fetchone()[0])


def _selections(database: sqlite3.Connection, stage: str) -> Iterator[tuple[int, dict[str, Any]]]:
    order = "identity" if stage == "03b" else "seq"
    for seq, payload in database.execute(f"SELECT seq,payload FROM sources ORDER BY {order}"):
        yield int(seq), json.loads(payload)


def _load_stage(stage: str) -> Any:
    spec = importlib.util.spec_from_file_location("_gui_isolated_scientific_stage", get_stage(stage).script)
    if spec is None or spec.loader is None:
        raise ImportError("Stage unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _read_config(run: Path) -> dict[str, Any]:
    path = run / "config.json"
    if path.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError("Configuration exceeds descriptor budget")
    return json.loads(path.read_text(encoding="utf-8"))


def _worker(run: Path, seq: int) -> None:
    """One child owns one slide; only cohort selection is scoped in the wrapper."""
    config = _read_config(run)
    stage = config["stage"]
    database = _connection(run / "sources.sqlite", readonly=True)
    try:
        row = database.execute("SELECT payload FROM sources WHERE seq=?", (seq,)).fetchone()
        if row is None:
            raise ValueError("Unknown selected slide")
        selection = json.loads(row[0])
    finally:
        database.close()
    module = _load_stage(stage)
    sys.argv = [str(get_stage(stage).script), *config["argv"]]
    args = module.parse_args()
    if stage in {"02", "03"}:
        module.load_manifest = lambda _path: [selection["row"]]
        if stage == "03":
            # The original per-slide writes still execute. The original cohort
            # merge executes once in _merge, after all slide jobs finish.
            # SỬA P07 Draft_v3: accept the cohort scope keyword of the original merge.
            module.merge_partial_manifests = lambda _partial_dir, _output, **_scope: 0
            args.limit = None  # The parent already applied the original limit.
    else:
        module.find_slide_dirs = lambda _path: [Path(selection["source"])]
        args.output = str(run / f"slide-{seq:012d}.csv")
        args.append = False  # Original append is applied once by final merge.
    module._main(args)


def _merge(run: Path) -> None:
    """Use original streaming atomic writers and original cohort ordering."""
    config = _read_config(run)
    stage = config["stage"]
    module = _load_stage(stage)
    sys.argv = [str(get_stage(stage).script), *config["argv"]]
    args = module.parse_args()
    if stage == "03":
        # SỬA P07 Draft_v3 (review I4/PB-010): merge only the slides selected for this run.
        database = _connection(run / "sources.sqlite", readonly=True)
        try:
            cohort = [selection["row"]["slide_id"] for _seq, selection in _selections(database, stage)]
        finally:
            database.close()
        count = module.merge_partial_manifests(args.partial_manifest_dir, args.output, slide_ids=cohort)
    elif stage == "03b":
        database = _connection(run / "sources.sqlite", readonly=True)
        output = Path(args.output).expanduser().resolve()
        writer = module._IngestStatusWriter(output.with_name(output.stem + "_ingest_statuses.csv"))

        def rows() -> Iterator[dict[str, Any]]:
            for seq, _selection in _selections(database, stage):
                partial = run / f"slide-{seq:012d}.csv"
                if partial.is_file():
                    yield from module._iter_existing_manifest_rows(partial, module.INGEST_MANIFEST_FIELDS_V2)

        try:
            count = module._merge_manifest(output, rows(), append=args.append, new_rows_win=True,
                                           fieldnames=module.INGEST_MANIFEST_FIELDS_V2)
            for seq, selection in _selections(database, stage):
                status = run / f"slide-{seq:012d}_ingest_statuses.csv"
                if status.is_file():
                    with status.open("r", encoding="utf-8", newline="") as handle:
                        for row in csv.DictReader(handle):
                            writer.write(row["slide_id"], row["source_image"], row["status"], row.get("detail", ""))
                else:
                    # Crashed jobs have no committed status artifact; record
                    # the existing status schema and category for that slide.
                    writer.write(selection["slide_id"], "", "error:slide", "Isolated process failed")
            writer.commit()
        except BaseException:
            writer.abort()
            raise
        finally:
            database.close()
    else:
        count = 0
    print(json.dumps({"status": "DONE", "rows": count}))


def _receipt(command: list[str], run: Path, args: argparse.Namespace) -> dict[str, Any]:
    try:
        result = supervise(command, rss_limit=args.rss_mb * 1024**2, timeout=args.timeout,
                           cwd=ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))
    except Exception as error:
        raise IsolationUnconfirmed("Supervisor returned no process-tree cleanup proof") from error
    if result.get("termination_confirmed") is not True:
        raise IsolationUnconfirmed("Supervisor returned no process-tree cleanup proof")
    result.pop("stdout_tail", None)
    result.pop("stderr_tail", None)
    return result


def _run(args: argparse.Namespace) -> int:
    stage = args.stage
    run = Path(args.run_dir).expanduser().resolve()
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.rss_mb < 1:
        raise ValueError("Finite positive process budgets required")
    argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
    parsed = _parser_for(get_stage(stage).script).parse_args(argv)
    run.parent.mkdir(parents=True, exist_ok=True)
    run.mkdir(exist_ok=False)
    config = {"version": 1, "stage": stage, "argv": argv}
    if len(json.dumps(config).encode("utf-8")) > MAX_METADATA_BYTES:
        raise ValueError("Configuration exceeds descriptor budget")
    atomic_write_json(run / "config.json", config)
    database = _connection(run / "sources.sqlite")
    ledger = run / "task_ledger.jsonl"
    failed = succeeded = committed = 0
    try:
        count = _discover(stage, parsed, database)
        claims = [parsed.mask_dir] if stage == "02" else [parsed.patch_dir, parsed.output]
        if stage == "03":
            claims.append(parsed.partial_manifest_dir)
        # One cooperative owner for each shared cohort output; no parallel
        # workers ever mutate the same namespace through this GUI adapter.
        with ExitStack() as owners:
            for path in sorted({_plain_path(claim) for claim in claims}, key=lambda path: str(path).casefold()):
                owners.enter_context(OutputOwner(str(path) + ".gui-isolated.lock"))
            for seq, selection in _selections(database, stage):
                source = selection.get("source", selection.get("row", {}).get("wsi_path", ""))
                key = task_ledger.make_task_key(str(source), stage, {"seq": seq, "run": run.name})
                task_ledger.record(key, "PENDING", ledger, stage=stage)
                task_ledger.record(key, "RUNNING", ledger, stage=stage)
                command = [sys.executable, "-B", "-m", "src.gui.isolated_stage", "_worker", str(run), str(seq)]
                try:
                    result = _receipt(command, run, args)
                    if result.get("termination_confirmed") is not True:
                        raise IsolationUnconfirmed("Supervisor returned no process-tree cleanup proof")
                    atomic_write_json(run / f"receipt-{seq:012d}.json", result)
                    state = "FAILED" if result["error"] else "DONE"
                    task_ledger.record(key, state, ledger, stage=stage, **result)
                    failed += int(state == "FAILED")
                    succeeded += int(state == "DONE")
                except Exception as error:
                    failed += 1
                    task_ledger.record(key, "FAILED", ledger, stage=stage, error=type(error).__name__)
                    if isinstance(error, IsolationUnconfirmed):
                        raise  # Outer GUI supervisor still owns and terminates this entire tree.
                if stage == "03b" and (run / f"slide-{seq:012d}.csv").is_file():
                    committed += 1
            # Stage03 failures retain the prior cohort publication (SỬA P07 Draft_v3:
            # unless a slide rewrote JPEGs it may reference; then it was renamed
            # *.invalidated by stage 03); successful
            # per-slide partials remain available for an explicit retry. Stage
            # 03b retains its original publication of committed accepted rows.
            publish = (stage == "03" and failed == 0) or (stage == "03b" and committed > 0)
            if publish:
                merge_key = task_ledger.make_task_key(stage, "merge", {"run": run.name})
                task_ledger.record(merge_key, "RUNNING", ledger, stage=stage)
                result = _receipt([sys.executable, "-B", "-m", "src.gui.isolated_stage", "_merge", str(run)], run, args)
                atomic_write_json(run / "merge-receipt.json", result)
                task_ledger.record(merge_key, "FAILED" if result["error"] else "DONE", ledger, stage=stage, **result)
                failed += int(bool(result["error"]))
        print(json.dumps({"slides": count, "succeeded": succeeded, "failed": failed}))
        return int(failed > 0)
    finally:
        database.close()


def finalize_interrupted(run: Path, state: str) -> None:
    """After confirmed outer tree termination, close unfinished slide ledgers.

The caller must have confirmed termination. Public GUI jobs are serial, so
    run belongs exclusively to the caller. Metadata remains pseudonymized.
"""
    terminal = "CANCELLED" if state == "CANCELLED" else "FAILED"
    ledger = Path(run) / "task_ledger.jsonl"
    if not ledger.is_file():
        return
    for key, record in task_ledger.latest_states(ledger).items():
        if record["state"] in {"PENDING", "ADMITTED", "RUNNING", "RETRYING", "RESTARTED"}:
            task_ledger.record(key, terminal, ledger, error="GUI_PARENT_INTERRUPTED")


def finalize_command(command: list[str], state: str) -> None:
    """Close only the interrupted run named by a wrapped command after cleanup."""
    if len(command) < 5 or command[1:4] != ["-B", "-m", "src.gui.isolated_stage"]:
        return
    boundary = command.index("--") if "--" in command else len(command)
    flags = command[4:boundary]
    if "--run-dir" not in flags:
        return
    index = flags.index("--run-dir")
    if index + 1 >= len(flags):
        raise ValueError("Interrupted adapter has no owned run directory")
    finalize_interrupted(Path(flags[index + 1]), state)


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in {"_worker", "_merge"}:
        try:
            if arguments[0] == "_worker" and len(arguments) == 3:
                _worker(Path(arguments[1]), int(arguments[2]))
            elif arguments[0] == "_merge" and len(arguments) == 2:
                _merge(Path(arguments[1]))
            else:
                raise ValueError("Invalid worker locator")
            return 0
        except BaseException as error:
            # Legacy stage output is private bounded capture; no identifiers
            # from exception messages are exposed by the adapter itself.
            print(json.dumps({"status": "FAILED", "error": type(error).__name__}))
            return 1
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", required=True, choices=sorted(STAGES))
    parser.add_argument("--rss-mb", required=True, type=int)
    parser.add_argument("--timeout", required=True, type=float)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args(arguments)
    try:
        return _run(args)
    except Exception as error:
        LOGGER.error("Isolated adapter failed: %s", type(error).__name__)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
