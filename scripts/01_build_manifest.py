"""Build a slide manifest from raw WSI files and optional clinical metadata."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Iterable

# SỬA: Direct CLI and imported callers use the same bounded registry API.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.source_registry import (CsvRows, RejectedRows, RegistryPolicy, SourceRegistry,
                                       REQUIRED_COLUMNS, SUPPORTED_EXTENSIONS)

LOGGER = get_logger("build_manifest")


def build_manifest(
    raw_dir: str | Path,
    output_path: str | Path,
    clinical_path: str | Path | None = None,
    overwrite: bool = False,
    cohort: str = "dummy",
    *,
    sources: Iterable[str | Path] | None = None,
    registry_path: str | Path | None = None,
    policy: RegistryPolicy | None = None,
) -> tuple[CsvRows, RejectedRows]:
    """Build a slide manifest from files in a raw directory.

    Args:
        raw_dir: Directory containing WSI-like files.
        output_path: Path to the output CSV manifest.
        clinical_path: Optional clinical metadata CSV to merge.
        overwrite: Whether to overwrite an existing manifest file.
        cohort: Cohort label to assign to all discovered slides.

    Returns:
        Repeatable disk-backed rows and rejected-status views (len/iteration).
        CSV field order and serialization are unchanged for valid legacy input.
    """
    # SỬA: Discovery, clinical join, sort and rejection streams stay on disk.
    from src.utils.registry_probe import local_path
    output_path = local_path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError("Manifest exists; explicit overwrite required")
    if sources is None and not Path(raw_dir).expanduser().exists():
        raise FileNotFoundError("Raw input is missing")
    registry_path = registry_path or output_path.with_name(output_path.name + ".index.sqlite")
    with SourceRegistry(registry_path, policy=policy) as registry:
        registry.check_clinical(clinical_path)  # MỚI (P04 review LP-7): fail before hashing sources
        registry.scan(sources if sources is not None else (raw_dir,))
        registry.load_clinical(clinical_path)
        counts = registry.finish_scan()
        snapshot = registry.export(output_path, cohort=cohort, overwrite=overwrite)
    rows = CsvRows(snapshot.file("slides.csv"), counts.get("READY", 0))
    skipped = RejectedRows(snapshot.file("events.csv"), counts["rejected_events"])
    LOGGER.info("Wrote %d valid slides; rejected events: %d", len(rows), len(skipped))
    validate_manifest(output_path)

    return rows, skipped


def validate_manifest(output_path: str | Path) -> None:
    """Validate the generated manifest for missing values and shape consistency."""
    output_file = Path(output_path).expanduser().resolve()
    if not output_file.exists():
        raise FileNotFoundError(f"Manifest output was not created: {output_file}")

    with output_file.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Manifest has no header row")

        if reader.fieldnames != REQUIRED_COLUMNS:
            LOGGER.warning("Header mismatch: expected %s, got %s", REQUIRED_COLUMNS, reader.fieldnames)

        row_count = 0
        nan_count = 0
        for row in reader:
            row_count += 1
            if len(row) != len(reader.fieldnames):
                raise ValueError(f"Shape mismatch at row {row_count}: expected {len(reader.fieldnames)} columns")
            for key, value in row.items():
                if value is None:
                    nan_count += 1
                elif isinstance(value, str) and value.strip().lower() in {"nan", "none", "null", ""}:
                    nan_count += 1

        if nan_count > 0:
            LOGGER.warning("Detected %d missing/NaN-like values in manifest", nan_count)
        else:
            LOGGER.info("No missing/NaN-like values detected in manifest")

        LOGGER.info("Manifest validation complete: %d rows, %d columns", row_count, len(reader.fieldnames))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Build a slide manifest from raw WSI files")
    parser.add_argument("--raw-dir", default="data/raw/slides", help="Directory containing raw slides")
    parser.add_argument("--output", default="data/manifests/slides.csv", help="Path to output manifest CSV")
    parser.add_argument("--clinical", default="data/clinical.csv", help="Optional clinical metadata CSV")
    parser.add_argument("--cohort", default="dummy", help="Cohort label to assign")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing manifest if present")
    parser.add_argument("--source", action="append", help="Input file, folder, or CSV manifest; repeatable")
    parser.add_argument("--registry", help="Persistent SQLite index path")
    parser.add_argument("--recursive", action="store_true", default=None, help="Recurse folders, denying all links/reparse points")
    parser.add_argument("--config", help="YAML config; optional registry policy mapping")
    return parser.parse_args()


def main() -> None:
    """Run the manifest builder.

    # SỬA (P04-F10): declared exit contract. 0 = manifest published, no rejected
    input; 2 = manifest published but some inputs were rejected (partial cohort,
    not success; see registry events.csv); 1 = build failed. Exit 1 can follow a
    committed registry generation when the flat ``slides.csv`` projection could not
    be replaced (e.g. held open on Windows): CURRENT then names the new generation
    while the flat CSV is still the previous one; rerun with ``--overwrite``.
    ``build_manifest()`` returns file-backed ``CsvRows``/``RejectedRows`` views
    (``len``/iteration only) instead of the legacy in-memory lists.
    """
    args = parse_args()

    try:
        options = dict(load_config(args.config).get("registry", {}))
        if args.recursive is not None:
            options["recursive"] = args.recursive
        rows, skipped = build_manifest(
            raw_dir=args.raw_dir,
            output_path=args.output,
            clinical_path=args.clinical,
            overwrite=args.overwrite,
            cohort=args.cohort,
            sources=args.source,
            registry_path=args.registry,
            policy=RegistryPolicy(**options),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.error("Manifest build failed (%s)", type(exc).__name__)
        raise SystemExit(1) from exc

    print(f"Valid slides: {len(rows)}")
    if len(rows) == 0 and not skipped:
        # MỚI (QC-02, 2026-11-10): a directory walk admits supported extensions only and skips every
        # other file by design (no event), so "0 valid, 0 rejected" used to be silent. Console hint
        # only: the manifest, the registry events and the exit code are unchanged.
        print("No source with a supported extension was found (supported: "
              + ", ".join(sorted(SUPPORTED_EXTENSIONS)) + ")")
    if skipped:
        print(f"Rejected events: {len(skipped)}; see registry events.csv")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
