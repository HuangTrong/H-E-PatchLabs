"""Import external input files into data/raw: one folder per input, named after the input.

# MỚI (INPUT-IMPORT, 2026-11-26). Puts each WSI, pre-cut patch image or patch folder into the layout the
stages already read; no stage changes:

  wsi          <slides root>/<name>/<file> (+ MIRAX/VMS/DICOM companions) -> 01 --raw-dir <root> --recursive -> 02 -> 03 -> 04
  patch_small  <small root>/<name>/...  pre-cut patches, both sides <= 224 px -> 03b --mode resize -> 04
  patch_large  <large root>/<name>/...  images larger than 224 px             -> 03b --mode grid   -> 04

Contract (src/utils/input_import.py):
  * byte-identical streamed copy (no pixel decode); sources are never modified, renamed or deleted;
  * atomic publish through <root>/../.import_staging on the same volume: 01/03b never see a half-copied folder;
  * never overwrites: an existing folder with other content is refused; the same files (name + size) = "present";
  * --route auto and --dry-run read header metadata only (registry_probe.probe_header, the P04 contract);
  * console, ledger and records use pseudonymised aliases only; --plan-out holds raw paths (local GUI use).

Exit code: 0 when every input is imported or already present, 1 when any input failed, 2 for invalid arguments.

    python scripts/00c_import_inputs.py --source D:/scans/case01.svs --route wsi
    python scripts/00c_import_inputs.py --source D:/patches/set_a --dry-run
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math  # MỚI (QA/SEC 2026-11-29, U-08)
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.kernel import task_ledger
from src.utils.input_import import (
    ROUTES,
    STAGING_DIR_NAME,
    ImportFailed,
    ImportUnit,
    absolute,
    alias,
    cleanup_dead_staging,
    collect_units,
    flat_stems,
    import_unit,
    plan_header,
    plan_record,
    probe_unit,
    read_sources_file,
    route_allowed,
    route_roots,
    write_json_atomic,
)
from src.utils.logger import get_logger

LOGGER = get_logger("import_inputs")
_PROGRESS_SECONDS = 5.0


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (literal declarations: the GUI catalog reads them)."""
    parser = argparse.ArgumentParser(description="Import external input files into data/raw: one folder per input, named after the input (byte-identical copy; sources are never modified).")
    parser.add_argument("--source", action="append", help="Input file or folder; repeatable. A folder is one patch set (images directly inside) or one DICOM series")
    parser.add_argument("--sources-from", help="UTF-8 text file with one input path per line, added to --source")
    parser.add_argument("--route", choices=["auto", "wsi", "patch_small", "patch_large"], default="auto", help="wsi = slides root (01 -> 04); patch_small = patches whose sides are <= --small-max-px (03b resize -> 04); patch_large = larger images (03b grid -> 04); auto = suggestion from header metadata (default: %(default)s)")
    parser.add_argument("--slides-root", default="data/raw/slides", help="WSI destination root; keep it equal to the --raw-dir of 01 (default: %(default)s)")
    parser.add_argument("--small-root", default="data/raw/prepped_patches_small", help="Destination root of small pre-cut patches, used as the --input-dir of 03b (default: %(default)s)")
    parser.add_argument("--large-root", default="data/raw/prepped_patches_large", help="Destination root of images larger than --small-max-px, used as the --input-dir of 03b (default: %(default)s)")
    parser.add_argument("--small-max-px", type=int, default=224, help="--route auto: largest width and height of a small patch (default: %(default)s)")
    parser.add_argument("--allow-unsupported", action="store_true", help="Also copy WSI formats that no stage reads yet (.isyntax, .czi, .dcm, .scn, .svslide)")
    parser.add_argument("--verify", action="store_true", help="Re-read every copied file and compare its SHA-256 with the source (slower)")
    parser.add_argument("--min-free-gb", type=float, default=2.0, help="Free space that must remain on the destination volume after each input (default: %(default)s)")
    parser.add_argument("--dry-run", action="store_true", help="Probe headers and print the plan; nothing is copied")
    parser.add_argument("--plan-out", help="With --dry-run: also write the plan as JSON (contains raw paths; keep it local)")
    parser.add_argument("--run-dir", default="data/reports/import_inputs", help="Task ledger and import records, aliases only (default: %(default)s)")
    return parser.parse_args()


def _label(unit: ImportUnit) -> str:
    return alias(unit.name) if unit.name else "SLIDE-INVALID"


def _dims_text(unit: ImportUnit) -> str:
    if unit.dims_max is None:
        return "dims ?"
    if unit.dims_min and unit.dims_min != unit.dims_max:
        return f"{unit.dims_min[0]}x{unit.dims_min[1]}..{unit.dims_max[0]}x{unit.dims_max[1]}"
    return f"{unit.dims_max[0]}x{unit.dims_max[1]}"


def _plan(units: list[ImportUnit], args: argparse.Namespace) -> int:
    """--dry-run: header probe and destination checks only; nothing is copied."""
    roots = route_roots(args.slides_root, args.small_root, args.large_root)
    stems = {route: flat_stems(path) for route, path in roots.items()}
    header = plan_header(roots, args.small_max_px)
    out = Path(args.plan_out).expanduser().absolute() if args.plan_out else None
    partial = out.with_name(out.name + ".partial") if out else None
    records: list[dict[str, Any]] = []
    handle = partial.open("w", encoding="utf-8") if partial else None
    try:
        for index, unit in enumerate(units):
            if handle:  # crash attribution: the GUI knows which input a dead probe was reading
                handle.write(json.dumps({"index": index, "state": "probing"}) + "\n")
                handle.flush()
            probe_unit(unit, args.small_max_px)
            record = plan_record(index, unit, roots, stems)
            records.append(record)
            if handle:
                handle.write(json.dumps({"index": index, "record": record}, ensure_ascii=False) + "\n")
                handle.flush()
            states = ", ".join(f"{route}:{value['state']}" for route, value in record["destinations"].items())
            problems = ";".join(unit.errors) or "-"
            print(f"{_label(unit)}: {unit.family} {unit.ext or '-'} {len(unit.members)} file(s) "
                  f"{unit.bytes / 1e9:.3f} GB {_dims_text(unit)} -> {unit.suggested or 'choose a route'} "
                  f"[{states}] errors={problems} warnings={';'.join(unit.warnings) or '-'}")
    finally:
        if handle:
            handle.close()
    for route in ROUTES:
        wanted = sum(unit.bytes for unit in units if unit.suggested == route and not unit.errors)
        free = header["roots"][route]["free_bytes"]
        print(f"{route}: {sum(1 for unit in units if unit.suggested == route)} input(s), {wanted / 1e9:.3f} GB; "
              f"free {'?' if free is None else f'{free / 1e9:.1f} GB'}")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out, {**header, "units": records})
        if partial is not None and partial.exists():
            partial.unlink()
    return 0


def _import(units: list[ImportUnit], args: argparse.Namespace) -> int:
    """Copy every unit; one failure never stops the others; ledger/records hold aliases only."""
    roots = route_roots(args.slides_root, args.small_root, args.large_root)
    run_dir = absolute(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ledger = run_dir / "task_ledger.jsonl"
    records = run_dir / "imports.jsonl"
    min_free = int(args.min_free_gb * 1024 ** 3)
    counts: dict[str, int] = {}
    for staging in {root.parent / STAGING_DIR_NAME for root in roots.values()}:  # MỚI: reclaim killed copies
        removed, freed = cleanup_dead_staging(staging)
        if removed:
            print(f"Removed {removed} unfinished copy folder(s) left by a stopped import ({freed / 1e9:.2f} GB)")
    for unit in units:
        label = _label(unit)
        route = unit.suggested if args.route == "auto" else args.route
        task_ledger.record(label, "RUNNING", ledger, stage="00c", route=route or "undecided")
        total, done, last = unit.bytes, 0, time.monotonic()

        def progress(count: int) -> None:
            nonlocal done, last
            done += count
            if time.monotonic() - last >= _PROGRESS_SECONDS:
                last = time.monotonic()
                print(f"{label}: {done / 1e9:.2f}/{total / 1e9:.2f} GB ({100 * done / max(total, 1):.0f}%)", flush=True)

        result: dict[str, Any] = {}
        try:
            if unit.errors:  # SỬA: the input's own problem (e.g. NOT_FOUND) comes before any route check
                raise ImportFailed(unit.errors[0])
            if route is None:
                raise ImportFailed("ROUTE_UNDECIDED")
            refused = route_allowed(unit, route, args.allow_unsupported)
            if refused:
                raise ImportFailed(refused)
            result = import_unit(unit, roots[route], route, verify=args.verify, min_free_bytes=min_free,
                                 progress=progress)
            status = str(result["status"])
        except ImportFailed as exc:
            status = f"failed:{exc.code}"
        except OSError as exc:
            LOGGER.error("Import of %s failed (%s)", label, type(exc).__name__)
            status = f"failed:{type(exc).__name__}"
        group = status.split(":", 1)[0]
        counts[group] = counts.get(group, 0) + 1
        task_ledger.record(label, "DONE" if group in {"imported", "present"} else "FAILED", ledger, stage="00c",
                           route=route or "undecided", outcome=status, files=len(unit.members), bytes=unit.bytes)
        entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "alias": label, "route": route,
                 "status": status, "files": len(unit.members), "bytes": unit.bytes, "verified": bool(args.verify),
                 "seconds": result.get("seconds"), "content_sha256": result.get("content_sha256")}
        with records.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
        print(f"{label}: {status} -> {route or '-'} ({len(unit.members)} file(s), {unit.bytes / 1e9:.3f} GB"
              + (f", {result['seconds']} s" if result.get("seconds") is not None else "") + ")", flush=True)
    print("Inputs: " + str(len(units)) + "; " + ", ".join(f"{key}: {value}" for key, value in sorted(counts.items())))
    return 0 if set(counts) <= {"imported", "present"} else 1


def main() -> None:
    args = parse_args()
    sources = list(args.source or [])
    try:
        if args.sources_from:
            sources += read_sources_file(args.sources_from)
    except (OSError, ValueError) as exc:
        print(f"error: --sources-from could not be read ({type(exc).__name__})", file=sys.stderr)
        raise SystemExit(2) from None
    if not sources:
        print("--source or --sources-from is required", file=sys.stderr)
        raise SystemExit(2)
    # SỬA (QA/SEC 2026-11-29, U-08): nan/inf passed "< 0" and later crashed in int() after creating the run dir.
    if (args.small_max_px < 1 or not math.isfinite(args.min_free_gb) or args.min_free_gb < 0
            or (args.plan_out and not args.dry_run)):
        print("invalid --small-max-px/--min-free-gb, or --plan-out without --dry-run", file=sys.stderr)
        raise SystemExit(2)
    try:
        units = collect_units(sources)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    if args.dry_run:
        raise SystemExit(_plan(units, args))
    if args.route == "auto":
        for unit in units:
            probe_unit(unit, args.small_max_px)
    raise SystemExit(_import(units, args))


if __name__ == "__main__":
    main()
