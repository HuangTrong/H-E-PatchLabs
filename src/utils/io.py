"""File and directory I/O helpers for the pathology pipeline project."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, Iterable, Iterator

# MỚI: Additive publication API; compute and required artifact keys are unchanged.
from .artifact_transactions import (
    ArtifactConflict, ArtifactValidationError, GenerationSnapshot, GenerationWriter,
    OutputOwner, atomic_output, atomic_write_csv, atomic_write_h5, atomic_write_json,
    atomic_write_json_records, atomic_write_text, resolve_generation,
)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not already exist.

    Args:
        path: Directory path to create.

    Returns:
        The resolved Path object.
    """
    directory = Path(path).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def exists(path: str | Path) -> bool:
    """Check whether a path exists on disk."""
    return Path(path).expanduser().resolve().exists()


def read_csv(path: str | Path) -> list[dict[str, Any]]:
    """Read a CSV file into a list of dictionaries.

    Args:
        path: Path to the CSV file.

    Returns:
        A list of rows as dictionaries.
    """
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def iter_read_csv(path: str | Path) -> Iterator[dict[str, Any]]:
    """# MỚI: Read rows from a pinned artifact without collecting a whole CSV."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    """# SỬA: Restore the unreachable writer; preserve DictWriter serialization.

    Create-only publication is deliberate; use atomic_write_csv with an explicit
    expected_sha256 to replace a committed artifact.
    """
    return atomic_write_csv(path, rows)


# Single source of truth for "reset data" groups, shared by scripts/reset_data.py
# and the GUI's History/Privacy tabs so the two can never drift out of sync.
#
# Deliberately excluded from every group (never deleted by reset_data_group,
# regardless of group name):
#   - data/prompts/            (VLM normal/abnormal prompts -- reusable across runs)
#   - data/raw/slides/         (original WSI input, not a pipeline output)
#   - data/clinical.csv        (input, not a pipeline output)
#   - data/reports/privacy_audit.jsonl (append-only audit log, not a
#     recomputable artifact -- see src/utils/privacy.py)
DATA_GROUPS: dict[str, list[str]] = {
    "manifests_masks": ["data/manifests", "data/masks"],
    "patches": ["data/patches"],
    "features": ["data/features", "data/features_conch", "data/features_plip"],
    "anomaly": ["data/anomaly", "data/anomaly_vlm"],
    "embeddings_clusters": ["data/embeddings", "data/clusters"],
    "evaluation_predictions": ["data/evaluation", "data/predictions"],
    "reports": ["data/reports"],  # privacy_audit.jsonl is protected inside reset_data_group
}

DATA_GROUP_LABELS: dict[str, str] = {
    "manifests_masks": "Manifests & Masks (01, 02)",
    "patches": "Patches (03)",
    "features": "Features (04, 04b)",
    "anomaly": "Anomaly scores (06, 07, 07b, 07c, 07d)",
    "embeddings_clusters": "Embeddings & Clusters (08, 08b, 09)",
    "evaluation_predictions": "Evaluation & Predictions (10, 10b, 10c)",
    "reports": "Reports (11, 13)",
}

_PROTECTED_FILENAMES = {"privacy_audit.jsonl", "current.json", ".artifact-generations"}
_RESET_DETAIL_LIMIT = 1000


def _reset_protected(path: Path) -> bool:
    """# SỬA: Include SQLite ledger sidecars and lock anchors at any depth.

    Every lock anchor in this codebase is a file ending in ``.lock`` (owner, p15,
    gui-isolated, sqlite, scheduler domain); unlinking a held anchor lets a second
    owner in. Directories (e.g. a slide named ``x.lock``) are not anchors.
    """
    name = path.name.casefold()
    return (name in _PROTECTED_FILENAMES or "baseline" in name or "ledger" in name
            or name.endswith(".owner.lock") or (name.endswith(".lock") and not path.is_dir())
            or name.startswith(".txn-"))


def _reset_walk(path: Path, data_root: Path) -> Iterator[tuple[Path, str]]:
    """# MỚI: Postorder bounded walk; never follow symlinks or Windows junctions."""
    if path.is_symlink() or (path.exists() and path.resolve() != path.absolute()):
        yield path, "protected"
    elif not path.absolute().is_relative_to(data_root) or _reset_protected(path):
        yield path, "protected"
    elif path.is_dir():
        with os.scandir(path) as entries:
            for entry in entries:
                yield from _reset_walk(Path(entry.path), data_root)
        yield path, "directory"
    elif path.is_file():
        yield path, "file"


def _reset_roots(group: str, workspace_root: str | Path) -> tuple[list[str], Path, list[Path]]:
    root = Path(workspace_root).expanduser().resolve()
    data_root = root / "data"
    if data_root.is_symlink() or (data_root.exists() and data_root.resolve() != data_root):
        raise ValueError("Linked data root is not resettable")
    if group == "all":
        groups = list(DATA_GROUPS)
    elif group in DATA_GROUPS:
        groups = [group]
    else:
        raise ValueError("Unknown data group")
    targets = [root / rel for name in groups for rel in DATA_GROUPS[name]]
    return groups, data_root, targets


def reset_data_group(group: str, workspace_root: str | Path = ".") -> dict[str, Any]:
    """Delete every path belonging to ``group`` (see DATA_GROUPS), or every
    group if ``group == "all"``. Returns a summary dict, never raises for
    missing paths (nothing to delete is not an error).

    Safety: only deletes paths that resolve to somewhere under
    ``<workspace_root>/data`` -- a defensive check in case DATA_GROUPS is ever
    edited to include a bad relative path. Protected filenames (the privacy
    audit log) are skipped even inside a group directory that is otherwise
    deleted wholesale.
    """
    # SỬA: Delete leaves only; protected descendants can never be swept by rmtree.
    groups_to_clear, data_root, targets = _reset_roots(group, workspace_root)
    deleted: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []

    counts = {"deleted": 0, "skipped": 0, "errors": 0}
    def detail(kind: str, value: str) -> None:
        counts[kind] += 1
        output = {"deleted": deleted, "skipped": skipped, "errors": errors}[kind]
        if len(output) < _RESET_DETAIL_LIMIT:
            output.append(value)

    for target in targets:
        try:
            for item, kind in _reset_walk(target, data_root):
                if kind == "protected":
                    detail("skipped", str(item))
                elif kind == "file":
                    try:
                        item.unlink()
                        detail("deleted", str(item))
                    except OSError:
                        detail("errors", "File could not be removed")
                elif item != target:
                    try:
                        item.rmdir()  # Empty only; never removes protected descendants.
                    except OSError:
                        pass
        except OSError:
            detail("errors", "Directory could not be inspected")
    return {
        "groups": groups_to_clear,
        "deleted": deleted,
        "skipped": skipped,
        "errors": errors,
        "n_deleted": counts["deleted"],
        "n_errors": counts["errors"],
        "n_skipped": counts["skipped"],
        "details_truncated": any(n > _RESET_DETAIL_LIMIT for n in counts.values()),
    }


def preview_data_group(group: str, workspace_root: str | Path = ".") -> list[str]:
    """List every path reset_data_group(group, ...) would delete, without
    deleting anything. Shared by scripts/reset_data.py's --dry-run and the
    GUI's delete-confirmation preview, so both show identical counts."""
    # SỬA: Share the exact protected-file walk with reset; bound UI materialization.
    _, data_root, targets = _reset_roots(group, workspace_root)
    found: list[str] = []
    for target in targets:
        for item, kind in _reset_walk(target, data_root):
            if kind == "file":
                if len(found) == _RESET_DETAIL_LIMIT:
                    raise ValueError("Reset preview exceeds bounded UI detail limit")
                found.append(str(item))
    return found


def list_known_slide_ids(workspace_root: str | Path = ".") -> list[str]:
    """Slide IDs discoverable from data/features/*.h5 (or the VLM variants),
    for populating a "pick a slide to delete" UI without needing the manifest."""
    root = Path(workspace_root).expanduser().resolve()
    ids: set[str] = set()
    for sub in ("features", "features_conch", "features_plip"):
        feature_dir = root / "data" / sub
        if feature_dir.exists():
            for h5_file in feature_dir.glob("*.h5"):
                ids.add(h5_file.stem)
    return sorted(ids)


def preview_slide_data(slide_id: str, workspace_root: str | Path = ".") -> list[str]:
    """List every file (and any embedding-matrix row) that would be deleted
    for one slide, without deleting anything."""
    root = Path(workspace_root).expanduser().resolve()
    found: list[str] = []

    for sub in ("features", "features_conch", "features_plip"):
        candidate = root / "data" / sub / f"{slide_id}.h5"
        if candidate.exists():
            found.append(str(candidate))

    for sub in ("anomaly", "anomaly_vlm"):
        base = root / "data" / sub
        if not base.exists():
            continue
        for suffix in (".npz", "_heatmap.png", "_overlay.png", "_panel.png"):
            candidate = base / f"{slide_id}{suffix}"
            if candidate.exists():
                found.append(str(candidate))
        attn = base / "attention" / f"{slide_id}_top_attention_patches.csv"
        if attn.exists():
            found.append(str(attn))

    embeddings_dir = root / "data" / "embeddings"
    parquet_path = embeddings_dir / "patient_embeddings.parquet"
    csv_path = embeddings_dir / "patient_embeddings.csv"
    metadata_path = parquet_path if parquet_path.exists() else (csv_path if csv_path.exists() else None)
    if metadata_path is not None:
        try:
            import pandas as pd

            df = pd.read_parquet(metadata_path) if metadata_path.suffix == ".parquet" else pd.read_csv(metadata_path)
            if "slide_id" in df.columns and (df["slide_id"].astype(str) == str(slide_id)).any():
                found.append(f"{metadata_path} (1 dòng: {slide_id}) + patient_embedding_matrix.npy (1 hàng tương ứng)")
        except (ImportError, OSError, ValueError):
            pass

    return found


def delete_slide_data(slide_id: str, workspace_root: str | Path = ".") -> dict[str, Any]:
    """Cascading delete for one slide: its feature .h5 (every backbone
    variant), anomaly/heatmap outputs (both the plain and VLM pipelines,
    including attention CSVs), and its row in patient_embeddings.parquet/.csv
    + the matching row in patient_embedding_matrix.npy (kept in sync since
    08_patient_embedding.py builds both from the same parallel loop).

    Never touches data/patches/<slide_id>/, data/masks/, or the slide manifest
    rows -- those are upstream inputs to feature extraction, not its outputs,
    so removing them here would silently break re-running stage 04 for other
    slides that share the same manifest file.
    """
    root = Path(workspace_root).expanduser().resolve()
    deleted: list[str] = []
    errors: list[str] = []

    for sub in ("features", "features_conch", "features_plip"):
        candidate = root / "data" / sub / f"{slide_id}.h5"
        if candidate.exists():
            try:
                candidate.unlink()
                deleted.append(str(candidate))
            except OSError as exc:
                errors.append(f"{candidate}: {exc}")

    for sub in ("anomaly", "anomaly_vlm"):
        base = root / "data" / sub
        if not base.exists():
            continue
        for suffix in (".npz", "_heatmap.png", "_overlay.png", "_panel.png"):
            candidate = base / f"{slide_id}{suffix}"
            if candidate.exists():
                try:
                    candidate.unlink()
                    deleted.append(str(candidate))
                except OSError as exc:
                    errors.append(f"{candidate}: {exc}")
        attn = base / "attention" / f"{slide_id}_top_attention_patches.csv"
        if attn.exists():
            try:
                attn.unlink()
                deleted.append(str(attn))
            except OSError as exc:
                errors.append(f"{attn}: {exc}")

    embeddings_dir = root / "data" / "embeddings"
    parquet_path = embeddings_dir / "patient_embeddings.parquet"
    csv_path = embeddings_dir / "patient_embeddings.csv"
    matrix_path = embeddings_dir / "patient_embedding_matrix.npy"
    metadata_path = parquet_path if parquet_path.exists() else (csv_path if csv_path.exists() else None)

    if metadata_path is not None and matrix_path.exists():
        try:
            import numpy as np
            import pandas as pd

            df = pd.read_parquet(metadata_path) if metadata_path.suffix == ".parquet" else pd.read_csv(metadata_path)
            if "slide_id" in df.columns:
                mask_keep = df["slide_id"].astype(str) != str(slide_id)
                n_removed = int((~mask_keep).sum())
                if n_removed > 0:
                    matrix = np.load(matrix_path)
                    if len(matrix) == len(df):
                        filtered_df = df[mask_keep].reset_index(drop=True)
                        filtered_matrix = matrix[mask_keep.to_numpy()]
                        if metadata_path.suffix == ".parquet":
                            filtered_df.to_parquet(metadata_path, index=False)
                        else:
                            filtered_df.to_csv(metadata_path, index=False)
                        np.save(matrix_path, filtered_matrix)
                        deleted.append(f"{metadata_path} (1 dòng: {slide_id})")
                        deleted.append(f"{matrix_path} (1 hàng tương ứng)")
                    else:
                        errors.append(
                            f"{metadata_path} có {len(df)} dòng nhưng {matrix_path} có {len(matrix)} hàng "
                            "-- không khớp, bỏ qua để tránh làm lệch dữ liệu thêm."
                        )
        except (ImportError, OSError, ValueError) as exc:
            errors.append(f"embeddings: {exc}")

    return {"slide_id": slide_id, "deleted": deleted, "errors": errors, "n_deleted": len(deleted)}
