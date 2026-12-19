"""Convert BigTIFF (.btf) slides into pyramidal tiled .tif files that the WSI flow (01 -> 02 -> 03) can read.

# MỚI (BTF2TIF, 2026-11-26). A single-level RGB BigTIFF (e.g. a 10x ``*_tissue_image.btf``) stops stage 02
with ``DecodeBudgetExceeded`` because OpenSlide sees one level only. This stage writes the same level-0
pixels plus a 2x2-mean pyramid as top-level IFDs (see src/utils/btf_convert.py for the invariants).

Contract:
  * one OS process per file (src/kernel/process_supervisor.supervise: Windows job tree, RSS/commit caps,
    timeout); only this parent writes the run TaskLedger; at most ``--workers`` files in flight;
  * outputs are published atomically with a ``<name>.tif.btf2tif.json`` sidecar; a file whose sidecar
    matches the source and parameters is skipped (resume); an output without a matching sidecar is never
    replaced unless ``--overwrite`` is given (SHA-256 compare-and-swap);
  * outputs never land in the folder of their source (03b/04b would see two copies of one image);
  * console, ledger and summaries use pseudonymised aliases only.

Exit code: 0 when every file is converted or up to date, 1 when any file is rejected, blocked or failed,
2 for invalid arguments.

    python scripts/00b_convert_btf_to_tif.py --input data/raw/prepped_patches_large --recursive --output-dir data/raw/slides_btf2tif
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import stat
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.kernel import task_ledger
from src.utils import privacy
from src.utils.btf_convert import (
    DEFAULT_TILE,
    ConversionError,
    conversion_params,
    convert,
    estimate_bytes,
    is_up_to_date,
    plan_levels,
    probe_source,
)
from src.utils.logger import get_logger

LOGGER = get_logger("convert_btf_to_tif")
SOURCE_SUFFIXES = (".btf",)
EXPLICIT_SUFFIXES = (".btf", ".tif", ".tiff")
_CHILD_REPORT_MAX_BYTES = 64 * 1024


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (literal declarations: the GUI catalog reads them)."""
    parser = argparse.ArgumentParser(description="Convert .btf (BigTIFF) slides into pyramidal tiled .tif files for the WSI flow (01 -> 02 -> 03); level-0 pixels are copied losslessly, one OS process per file.")
    parser.add_argument("--input", action="append", help="A .btf file (or .tif/.tiff file) or a folder scanned for .btf files; repeatable")
    parser.add_argument("--output-dir", help="Destination root; folder inputs keep their relative layout. Must not be the folder of any source.")
    parser.add_argument("--recursive", action="store_true", help="Scan input folders recursively (links and reparse points are skipped)")
    parser.add_argument("--tile", type=int, default=512, help="Output tile edge in pixels, multiple of 16 (default: %(default)s)")
    parser.add_argument("--compression", choices=["none", "deflate", "lzw", "zstd"], default="none", help="Lossless output compression (default: %(default)s); zstd needs a zstd-enabled reader")
    parser.add_argument("--bigtiff", choices=["auto", "always", "never"], default="auto", help="BigTIFF container: auto = only when the output can exceed 4 GB (default: %(default)s)")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing .tif whose sidecar does not match (SHA-256 compare-and-swap)")
    parser.add_argument("--skip-verify", action="store_true", help="Do not re-read the published file (pixel digests, OpenSlide levels, stage-02 thumbnail)")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan (levels, sizes, free space) without converting")
    parser.add_argument("--workers", type=int, default=1, help="Files converted at the same time, one OS process each (default: %(default)s)")
    parser.add_argument("--window-budget-mb", type=int, default=128, help="Pixel window size per read in MiB (default: %(default)s)")
    parser.add_argument("--ram-budget-gb", type=float, default=2.0, help="RSS limit of each file's process tree; the tree is killed above it (default: %(default)s)")
    parser.add_argument("--job-timeout-seconds", type=float, default=14400.0, help="Wall-time limit per file (default: %(default)s)")
    parser.add_argument("--run-dir", default="data/reports/btf2tif", help="Run ledger, summary and child reports (default: %(default)s)")
    parser.add_argument("--child-source", help=argparse.SUPPRESS)
    parser.add_argument("--child-target", help=argparse.SUPPRESS)
    parser.add_argument("--child-report", help=argparse.SUPPRESS)
    return parser.parse_args()


# --------------------------------------------------------------------------- discovery


def _is_link(path: Path) -> bool:
    """Symlink or Windows reparse point (junction): never followed."""
    try:
        info = os.stat(path, follow_symlinks=False)
    except OSError:
        return True
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _scan(folder: Path, recursive: bool) -> list[Path]:
    found: list[Path] = []
    pending = [folder]
    while pending:
        current = pending.pop()
        with os.scandir(current) as entries:
            for entry in sorted(entries, key=lambda item: item.name):
                path = Path(entry.path)
                if entry.name.startswith(".") or _is_link(path):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if recursive:
                        pending.append(path)
                elif path.suffix.lower() in SOURCE_SUFFIXES:
                    found.append(path)
    return sorted(found)


def discover(inputs: list[str], output_dir: Path, recursive: bool) -> list[tuple[Path, Path]]:
    """(source, target) pairs; refuses collisions and targets in a source's own folder."""
    pairs: list[tuple[Path, Path]] = []
    for raw in inputs:
        root = Path(raw).expanduser().absolute()
        if root.is_file():
            if root.suffix.lower() not in EXPLICIT_SUFFIXES:
                raise ValueError(f"unsupported input suffix {root.suffix!r} (expected one of {EXPLICIT_SUFFIXES})")
            pairs.append((root, output_dir / (root.stem + ".tif")))
        elif root.is_dir():
            pairs.extend((source, output_dir / source.relative_to(root).with_suffix(".tif"))
                         for source in _scan(root, recursive))
        else:
            raise FileNotFoundError("an --input path does not exist")
    seen: set[str] = set()
    for source, target in pairs:
        key = os.path.normcase(str(target.resolve()))
        if key in seen:
            raise ValueError("two inputs map to the same output file; convert them in separate runs")
        seen.add(key)
        if os.path.normcase(str(target.parent.resolve())) == os.path.normcase(str(source.parent.resolve())):
            raise ValueError("--output-dir would place a .tif next to its source; 03b/04b would then see "
                             "two copies of one image. Choose another --output-dir.")
    return pairs


def _alias(output_dir: Path, target: Path) -> str:
    """Stable pseudonym of the output's relative path (no raw identifier in logs or ledger)."""
    try:
        return privacy.pseudonymize(target.relative_to(output_dir).as_posix(), prefix="BTF")
    except Exception:  # noqa: BLE001 - never leak the raw value
        return "BTF-REDACTED"


# --------------------------------------------------------------------------- child


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _run_child(args: argparse.Namespace) -> int:
    """Exactly one file in this process; the parent reads only the small report."""
    report = Path(args.child_report)
    try:
        record = convert(Path(args.child_source), Path(args.child_target), tile=args.tile,
                         compression=args.compression, bigtiff=args.bigtiff, overwrite=args.overwrite,
                         verify=not args.skip_verify, window_budget=int(args.window_budget_mb) * 2**20)
        payload: dict[str, Any] = {
            "version": 1, "status": "converted",
            "source_bytes": record["source"]["size"], "output_bytes": record["output"]["size"],
            "levels": len(record["levels"]), "level0": [record["levels"][0]["width"], record["levels"][0]["height"]],
            "bigtiff": record["output"]["bigtiff"], "calibrated": record["um_per_px"] is not None,
            "wall_seconds": record["timing"]["wall_seconds"], "source_mb_per_s": record["timing"]["source_mb_per_s"],
            "verified": "skipped" not in record["verification"]}
        code = 0
    except ConversionError as exc:
        payload, code = {"version": 1, "status": exc.status, "detail": exc.detail[:300]}, 3
    except Exception as exc:  # noqa: BLE001 - classified for the ledger, traceback stays in this process
        payload, code = {"version": 1, "status": "error", "failure_class": type(exc).__name__}, 1
    _write_json_atomic(report, payload)
    return code


def _read_child_report(path: Path) -> dict[str, Any]:
    try:
        if not path.is_file() or path.stat().st_size > _CHILD_REPORT_MAX_BYTES:
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) and payload.get("version") == 1 else {}


# --------------------------------------------------------------------------- parent


def _child_command(args: argparse.Namespace, source: Path, target: Path, report: Path) -> list[str]:
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--child-source", str(source),
               "--child-target", str(target), "--child-report", str(report), "--tile", str(args.tile),
               "--compression", args.compression, "--bigtiff", args.bigtiff,
               "--window-budget-mb", str(args.window_budget_mb)]
    if args.overwrite:
        command.append("--overwrite")
    if args.skip_verify:
        command.append("--skip-verify")
    return command


def _convert_one(args: argparse.Namespace, source: Path, target: Path, report: Path,
                 cancel: threading.Event) -> dict[str, Any]:
    from src.kernel.process_supervisor import supervise

    rss_limit = int(args.ram_budget_gb * 1024**3)
    result = supervise(_child_command(args, source, target, report), rss_limit=rss_limit,
                       commit_limit=2 * rss_limit, timeout=float(args.job_timeout_seconds), cancel_event=cancel,
                       cwd=ROOT)
    result.pop("stdout_tail", None)
    result.pop("stderr_tail", None)
    child = _read_child_report(report)
    status = child.pop("status", None)
    if result["error"] in ("RSS_BUDGET", "TIMEOUT", "CANCELLED"):
        status = f"failed:{result['error'].lower()}"
    elif status is None:
        status = "failed:no_report"
    child.pop("version", None)
    return {"status": status, **child,
            "worker_pid": result.get("worker_pid"), "exitcode": result.get("exitcode"),
            "peak_tree_rss_mb": round(result.get("peak_tree_rss_bytes", 0) / 2**20, 1),
            "peak_job_commit_mb": round(result.get("peak_job_commit_bytes", 0) / 2**20, 1),
            "duration_s": round(result.get("duration_s", 0.0), 2)}


def _plan(pairs: list[tuple[Path, Path]], output_dir: Path, args: argparse.Namespace) -> int:
    """--dry-run: metadata probe only; nothing is written."""
    import shutil

    free = shutil.disk_usage(output_dir if output_dir.exists() else output_dir.anchor).free
    total = 0
    for source, target in pairs:
        alias = _alias(output_dir, target)
        try:
            facts = probe_source(source)
        except ConversionError as exc:
            print(f"{alias}: {exc.status} ({exc.detail})")
            continue
        levels = plan_levels(facts.width, facts.height, args.tile)
        estimate = estimate_bytes(levels, args.tile, 3)
        total += estimate["output"]
        state = "up_to_date" if is_up_to_date(source, target, conversion_params(args.tile, args.compression, args.bigtiff)) else "to_convert"
        print(f"{alias}: {state} {facts.width}x{facts.height} {len(levels)} levels, "
              f"source {source.stat().st_size / 1e9:.2f} GB -> up to {estimate['output'] / 1e9:.2f} GB "
              f"(+{estimate['temp'] / 1e9:.2f} GB temporary), calibration: {facts.um_source or 'none'}")
    print(f"Planned output up to {total / 1e9:.2f} GB; free on target volume {free / 1e9:.2f} GB")
    return 0


def run_cohort(args: argparse.Namespace) -> int:
    """Bounded admission (``--workers``), fresh OS process per file, parent-only ledger writes."""
    output_dir = Path(args.output_dir).expanduser().absolute()
    pairs = discover(args.input, output_dir, args.recursive)
    if not pairs:
        print("No .btf source found in --input (folders are scanned for *.btf; pass a file to convert .tif/.tiff).")
        return 1
    if args.dry_run:
        return _plan(pairs, output_dir, args)
    params = conversion_params(args.tile, args.compression, args.bigtiff)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.run_dir).expanduser().absolute() / f"run-{stamp}-{os.getpid()}"
    run_dir.mkdir(parents=True, exist_ok=False)
    ledger = run_dir / "task_ledger.jsonl"
    files_log = run_dir / "files.jsonl"
    counts: dict[str, int] = {}
    cancel = threading.Event()
    started = time.perf_counter()

    def finish(alias: str, outcome: dict[str, Any]) -> None:
        status = str(outcome["status"])
        group = status.split(":", 1)[0]
        counts[group] = counts.get(group, 0) + 1
        state = "DONE" if group in ("converted", "up_to_date") else ("CANCELLED" if status == "failed:cancelled" else "FAILED")
        task_ledger.record(alias, state, ledger, stage="00b", outcome=status,
                           **{key: value for key, value in outcome.items() if key != "status"})
        with files_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"alias": alias, **outcome}, sort_keys=True) + "\n")
        extra = (f" {outcome.get('source_bytes', 0) / 1e9:.2f} GB -> {outcome.get('output_bytes', 0) / 1e9:.2f} GB, "
                 f"{outcome.get('levels')} levels, {outcome.get('wall_seconds')} s, "
                 f"peak RSS {outcome.get('peak_tree_rss_mb')} MB") if status == "converted" else (
                 f" {outcome.get('detail', outcome.get('failure_class', ''))}" if group != "up_to_date" else "")
        print(f"{alias}: {status}{extra}")

    workers = max(1, int(args.workers))
    queue = iter(enumerate(pairs))
    in_flight: dict[concurrent.futures.Future[dict[str, Any]], str] = {}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                while len(in_flight) < workers and not cancel.is_set():
                    item = next(queue, None)
                    if item is None:
                        break
                    index, (source, target) = item
                    alias = _alias(output_dir, target)
                    task_ledger.record(alias, "PENDING", ledger, stage="00b")
                    task_ledger.record(alias, "RUNNING", ledger, stage="00b")
                    if is_up_to_date(source, target, params):
                        finish(alias, {"status": "up_to_date"})
                        continue
                    report = run_dir / f"child-{index}.json"
                    in_flight[pool.submit(_convert_one, args, source, target, report, cancel)] = alias
                if not in_flight:
                    break
                done, _ = concurrent.futures.wait(in_flight, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    alias = in_flight.pop(future)
                    try:
                        outcome = future.result()
                    except Exception as exc:  # noqa: BLE001 - supervisor failure is recorded, not raised
                        outcome = {"status": "failed:supervisor", "failure_class": type(exc).__name__}
                    finish(alias, outcome)
    except KeyboardInterrupt:
        cancel.set()
        raise
    summary = {"version": 1, "files": len(pairs), "counts": counts, "params": params,
               "workers": workers, "ram_budget_gb": args.ram_budget_gb, "verify": not args.skip_verify,
               "wall_seconds": round(time.perf_counter() - started, 2)}
    _write_json_atomic(run_dir / "run_summary.json", summary)
    print(f"Files: {len(pairs)}; " + ", ".join(f"{key}: {value}" for key, value in sorted(counts.items()))
          + f"; run record: {run_dir.name}")
    return 0 if set(counts) <= {"converted", "up_to_date"} else 1


def main() -> None:
    args = parse_args()
    if args.child_source or args.child_target or args.child_report:
        if not (args.child_source and args.child_target and args.child_report):
            raise SystemExit(2)
        raise SystemExit(_run_child(args))
    if not args.input or not args.output_dir:
        print("--input and --output-dir are required", file=sys.stderr)
        raise SystemExit(2)
    if args.tile % 16 or not 16 <= args.tile <= 4096 or args.workers < 1 or args.window_budget_mb < 1 \
            or args.ram_budget_gb <= 0 or args.job_timeout_seconds <= 0:
        print("invalid --tile/--workers/--window-budget-mb/--ram-budget-gb/--job-timeout-seconds", file=sys.stderr)
        raise SystemExit(2)
    try:
        code = run_cohort(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    raise SystemExit(code)


if __name__ == "__main__":
    main()
