"""# MỚI: bounded local artifact previews and atomic GUI configuration copies.

Feature arrays are never read. Preview rows keep their original order; only
displayed identifiers are pseudonymized. Original artifacts remain untouched.
"""
from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import re
from typing import Any
import uuid

import yaml

from src.utils.config import load_config
from src.utils import privacy
from src.utils.logger import get_logger
from src.utils import schema

ROOT = Path(__file__).resolve().parents[2]
LOGGER = get_logger("gui.artifacts")
MAX_TEXT_BYTES = 512 * 1024
MAX_IMAGE_BYTES = 16 * 1024 * 1024
KINDS = {".csv": "csv", ".tsv": "tsv", ".h5": "h5", ".hdf5": "h5",
         ".json": "json", ".jsonl": "text", ".yaml": "yaml", ".yml": "yaml",
         ".txt": "text", ".log": "text", ".md": "text", ".png": "image",
         ".jpg": "image", ".jpeg": "image", ".pdf": "pdf", ".npz": "npz",
         ".sqlite": "sqlite"}
SAFE_KEYS = frozenset(
    value for name, value in vars(schema).items() if name.endswith("_KEY") and isinstance(value, str)
) | frozenset(schema.PATCH_MANIFEST_FIELDS) | frozenset({
    "case_id", "sample_id", "subject_id", "score", "stage", "grade", "status", "reason",
    "encoder", "backbone", "model", "dtype", "shape", "version", "count", "rows", "columns",
    "width", "height", "page", "coordinate_space", "patch_size_units", "embedding_space",
    "mask_shape", "source_shape", "level", "size", "tissue_ratio", "key", "value", "mean",
    "std", "min", "max", "seed", "path", "wsi_path", "patch_path", "source", "file", "filename",
})


def _safe_key(value: Any) -> str:
    """Unknown mapping/dataset keys may themselves be patient identifiers."""
    text = str(value)
    return text if text in SAFE_KEYS else privacy.pseudonymize(text[:4096], salt=privacy.get_salt(ROOT), prefix="FIELD")


def _bounded_text(path: Path) -> str:
    """Bound the opened file, including replacement races after any stat call."""
    with path.open("rb") as stream:
        raw = stream.read(MAX_TEXT_BYTES + 1)
    if len(raw) > MAX_TEXT_BYTES:
        raise ValueError("File vượt giới hạn xem trước 512 KiB.")
    return raw.decode("utf-8-sig")


def _plain_path(path: str | Path) -> Path:
    """Reject links and reparse points without decoding any source image."""
    candidate = Path(path).expanduser().absolute()
    for item in (candidate, *candidate.parents):
        if item.exists() and (item.is_symlink() or getattr(item.lstat(), "st_file_attributes", 0) & 0x400):
            raise ValueError("Không hỗ trợ symlink hoặc reparse point.")
    return candidate.resolve()


def _display(value: Any, *, key: str = "", depth: int = 0, _budget: list[int] | None = None) -> Any:
    """Bound recursion and pseudonymize text instead of guessing whether it is PHI."""
    budget = [1024] if _budget is None else _budget
    if budget[0] <= 0:
        return "[Giới hạn xem trước]"
    budget[0] -= 1
    if depth > 6:
        return "[Giới hạn xem trước]"
    if value is not None and (key.casefold() in privacy.DEFAULT_PSEUDONYM_KEYS
                              or key.casefold().endswith("_id") or key.casefold() == "id"):
        return privacy.pseudonymize(value, salt=privacy.get_salt(ROOT))
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for index, (k, v) in enumerate(value.items()):
            if index >= 100 or budget[0] <= 0:
                break
            result[_safe_key(k)] = _display(v, key=str(k), depth=depth + 1, _budget=budget)
        return result
    if isinstance(value, (tuple, list)):
        result_list: list[Any] = []
        for index, item in enumerate(value):
            if index >= 100 or budget[0] <= 0:
                break
            result_list.append(_display(item, key=key, depth=depth + 1, _budget=budget))
        return result_list
    text = str(value)
    if key.casefold() in {"path", "wsi_path", "patch_path", "source", "file", "filename", "filepath"}:
        return "[Đường dẫn đã che]"
    if text == "":
        return ""
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        return text if "id" not in key.casefold() else privacy.pseudonymize(text, salt=privacy.get_salt(ROOT))
    return privacy.pseudonymize(text[:4096], salt=privacy.get_salt(ROOT), prefix="TEXT")


def list_artifacts(directory: str | Path, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
    """Read one directory page with bounded memory; never recurse a WSI tree."""
    if not 1 <= limit <= 500 or not 0 <= offset <= 100000:
        raise ValueError("Giới hạn trang không hợp lệ.")
    folder = _plain_path(directory)
    if not folder.is_dir():
        raise ValueError("Thư mục artifact không tồn tại.")
    rows: list[dict[str, Any]] = []
    seen = 0
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.is_symlink():
                continue
            stat = entry.stat(follow_symlinks=False)
            if getattr(stat, "st_file_attributes", 0) & 0x400:
                continue
            is_dir = entry.is_dir(follow_symlinks=False)
            kind = "directory" if is_dir else KINDS.get(Path(entry.name).suffix.lower())
            if kind is None or entry.name.startswith(".") or entry.name.endswith(".tmp"):
                continue
            if seen < offset:
                seen += 1
                continue
            pseudo = privacy.pseudonymize(entry.name, salt=privacy.get_salt(ROOT), prefix="ART")
            rows.append({"name": pseudo, "pseudo_name": pseudo, "path": str(Path(entry.path).resolve()),
                         "kind": kind, "size_bytes": stat.st_size, "modified": stat.st_mtime})
            if len(rows) >= limit:
                break
    return rows


def inspect_artifact(path: str | Path, row_limit: int = 50) -> dict[str, Any]:
    """Preview a bounded prefix or HDF5 shapes, never a feature dataset payload."""
    if not 1 <= row_limit <= 200:
        raise ValueError("Số dòng xem trước phải nằm trong 1–200.")
    target = _plain_path(path)
    if not target.is_file():
        raise ValueError("Artifact phải là file.")
    kind = KINDS.get(target.suffix.lower())
    if kind is None:
        raise ValueError("Định dạng không hỗ trợ xem trước.")
    result: dict[str, Any] = {"kind": kind, "metadata": {"size_bytes": target.stat().st_size}}
    if kind in {"csv", "tsv"}:
        # A byte cap also bounds malformed gigantic records independently of row count.
        with target.open("rb") as stream:
            raw = stream.read(MAX_TEXT_BYTES + 1)
        capped = len(raw) > MAX_TEXT_BYTES
        raw = raw[:MAX_TEXT_BYTES]
        if capped:
            raw = raw.rsplit(b"\n", 1)[0]
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig", "replace")), delimiter="\t" if kind == "tsv" else ",")
        rows: list[dict[str, Any]] = []
        for row in reader:
            rows.append({_safe_key(k): _display(v, key=str(k)) for k, v in row.items()})
            if len(rows) >= row_limit:
                break
        result.update(rows=rows, metadata={**result["metadata"], "preview_rows": len(rows),
                                          "byte_cap_reached": capped, "identifiers": "pseudonymized"})
    elif kind == "h5":
        import h5py
        datasets: list[dict[str, Any]] = []
        with h5py.File(target, "r") as handle:
            # Top-level contract datasets only. No handle['features'][:] access.
            for index, key in enumerate(handle.keys()):
                if index >= 100:
                    break
                link = handle.get(key, getlink=True)
                if isinstance(link, (h5py.ExternalLink, h5py.SoftLink)):
                    continue
                obj = handle[key]
                if isinstance(obj, h5py.Dataset):
                    datasets.append({"key": _safe_key(key), "shape": list(obj.shape), "dtype": str(obj.dtype),
                                     "chunks": list(obj.chunks) if obj.chunks else None})
            result["metadata"]["feature_arrays_loaded"] = False
            if "features" in handle and isinstance(handle.get("features", getlink=True), h5py.HardLink):
                features = handle["features"]
                if isinstance(features, h5py.Dataset) and features.ndim > 0:
                    count = features.shape[0]
                    alignment: dict[str, bool] = {}
                    for key in ("coords", "x", "y", "patch_id"):
                        if key in handle and isinstance(handle.get(key, getlink=True), h5py.HardLink):
                            obj = handle[key]
                            alignment[key] = isinstance(obj, h5py.Dataset) and obj.ndim > 0 and obj.shape[0] == count
                    result["metadata"]["row_length_alignment"] = alignment
        result["datasets"] = datasets
    elif kind in {"json", "yaml"}:
        if target.stat().st_size > MAX_TEXT_BYTES:
            result["text"] = "File vượt giới hạn xem trước 512 KiB."
        else:
            text = _bounded_text(target)
            parsed = json.loads(text) if kind == "json" else yaml.safe_load(text)
            result["metadata"]["content"] = _display(parsed)
    elif kind == "text":
        with target.open("rb") as stream:
            raw = stream.read(MAX_TEXT_BYTES)
        lines = raw.decode("utf-8-sig", "replace").splitlines()[:row_limit]
        # Generic stage logs can contain arbitrary unrecognizable patient IDs.
        result["text"] = "\n".join(str(_display(line)) for line in lines)
        result["metadata"]["preview_lines"] = len(lines)
    elif kind == "image":
        from PIL import Image
        if target.stat().st_size > MAX_IMAGE_BYTES:
            result["text"] = "Ảnh vượt giới hạn xem trước 16 MiB."
            return result
        with Image.open(target) as image:
            result["metadata"].update(width=image.width, height=image.height, mode=image.mode)
            if image.width * image.height > 4_000_000:
                result["text"] = "Ảnh vượt giới hạn 4 triệu pixel; không decode."
                return result
            image.thumbnail((1600, 1600))
            with io.BytesIO() as output:
                image.save(output, format="PNG")
                result["preview_image"] = output.getvalue()
    else:
        result["text"] = "Chỉ hiển thị metadata cho định dạng này."
    return result


def load_gui_config(path: str | Path) -> dict[str, Any]:
    """Load a bounded YAML config through the project's canonical helper."""
    candidate = Path(path)
    target = _plain_path(candidate if candidate.is_absolute() else ROOT / candidate)
    if not target.is_file() or target.stat().st_size > MAX_TEXT_BYTES:
        raise ValueError("YAML phải tồn tại và không vượt 512 KiB.")
    # Pin a bounded local snapshot before invoking the path-only canonical
    # loader, so replacing the input cannot turn its read into an unbounded one.
    text = _bounded_text(target)
    scratch = _plain_path(ROOT / "data" / "gui" / "config_checks")
    scratch.mkdir(parents=True, exist_ok=True)
    snapshot = scratch / (".gui-config-" + uuid.uuid4().hex + ".yaml")
    try:
        with snapshot.open("x", encoding="utf-8") as stream:
            stream.write(text)
        config = load_config(snapshot)
    finally:
        snapshot.unlink(missing_ok=True)
    if not isinstance(config, dict):
        raise ValueError("Root YAML phải là mapping.")
    return config


def save_gui_config(path: str | Path, text: str) -> dict[str, Any]:
    """Atomically save a separate configs/gui*.yaml copy, preserving source config."""
    candidate = Path(path)
    if candidate.is_absolute():
        destination = candidate
    elif candidate.parts and candidate.parts[0] == "configs":
        destination = ROOT / candidate
    else:
        destination = ROOT / "configs" / candidate
    target = _plain_path(destination)
    if target.parent != _plain_path(ROOT / "configs") or not re.fullmatch(r"gui[\w.-]*\.ya?ml", target.name):
        raise ValueError("Lưu vào configs/gui*.yaml; không ghi đè cấu hình nguồn.")
    if len(text.encode("utf-8")) > MAX_TEXT_BYTES:
        raise ValueError("YAML vượt giới hạn 512 KiB.")
    value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError("Root YAML phải là mapping.")
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    LOGGER.info("GUI configuration copy saved")
    return load_gui_config(target)
