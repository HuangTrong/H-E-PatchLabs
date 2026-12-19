"""# MỚI: privacy-safe, bounded view models for the PatchLab shell.

Đọc artifact có sẵn (mask PNG, ``_thumb.png``, sidecar JSON, partial manifest
CSV, shape/attrs HDF5, NPZ score của P26) với giới hạn byte/dòng/pixel. Không
tính lại mask, feature hay score; không ghi artifact pipeline nào; WSI không bao
giờ được giải mã ở đây. Payload gửi tới trình duyệt chỉ chứa pseudonym/token,
đường dẫn và định danh thô ở lại phía Python.
"""
from __future__ import annotations

import ast
import base64
import csv
from dataclasses import dataclass
from functools import lru_cache
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import secrets
import stat
import sys
import time
from typing import Any, Iterator, Mapping, Sequence
import zipfile
import zlib  # MỚI (QA/SEC 2026-11-29, U-02): damaged deflate streams in a score .npz

from src.gui import artifacts as gui_artifacts
from src.gui import jobs as gui_jobs  # MỚI (stage-00 routes): env whitelist re-check
from src.gui.cohort import ManifestRow, read_manifest_rows
from src.utils import privacy

ROOT = Path(__file__).resolve().parents[3]

MAX_COHORT_ROWS = 2000
MAX_RAIL_THUMBS = 400
MAX_DISPLAY_PATCHES = 50_000
MAX_PARTIAL_SCAN = 500_000
MAX_JSON_BYTES = 512 * 1024
MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_777_216
MAX_PATCH_BYTES = 8 * 1024 * 1024
MAX_MASK_DISPLAY = 2048
MAX_DIR_SCAN = 5000
MAX_SCORE_ROWS = 5_000_000
# MỚI (QA/SEC 2026-11-29, SEC-11): bytes one score-NPZ read/decode may hold, measured on the widest member in its
# in-memory form (an "S" patch_id is decoded to "U": 4 bytes per character). Ordinary files keep 65536-row reads.
MAX_SCORE_CHUNK_BYTES = 32 * 1024 * 1024
RAIL_THUMB = (104, 80)
# Hằng số cố định trong source (không phải tham số CLI): 03 size/ngưỡng, 02 blur, JPEG Pillow mặc định.
FIXED = {"size": 256, "thresh": 0.25, "blur": 1.0, "jpegQ": 75}
GENERIC_NAMES = frozenset({"slides.csv", "patches.csv", "events.csv", "CURRENT.json", "bank.json",
                           "task_ledger.jsonl", "manifest.csv", "default.yaml", "gui.yaml"})
# Pipeline directory names (configs/default.yaml data section, stage defaults, GUI state).
PIPELINE_DIR_NAMES = frozenset({
    "data", "raw", "slides", "manifests", "patches_by_slide", "masks", "patches", "features", "anomaly",
    "embeddings", "clusters", "evaluation", "reports", "anomaly_vlm", "features_plip", "features_conch",
    "gui", "jobs", "isolated_runs", "config_checks", "webview", "configs", "banks", "scores", "qc",
})
_NAME_SUFFIXES = ("_mask_meta.json", "_downstream_stale.json", "_thumb.png", "_patch_generation.json",
                  ".prov.json", ".png", ".csv", ".h5", ".hdf5", ".jpg", ".jpeg", ".npz", ".json")
_STALE_REASONS = frozenset({
    "mask geometry, source fingerprint or PNG content changed on overwrite",
    "mask provenance (reader backend / RGB policy) recorded for the first time; "
    "mask PNG, geometry and source fingerprint unchanged",
    "reader backend or RGB policy changed; mask PNG and geometry unchanged",
})
_UNSAFE_STEM = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_HEX = re.compile(r"[0-9a-fA-F]{8,128}")
_TOKEN_TEXT = re.compile(r"[A-Za-z_][A-Za-z0-9_.:+-]{0,47}")
_VERSION = re.compile(r"\d{1,4}(?:\.\d{1,4}){1,3}")


# --------------------------------------------------------------------------- helpers
def salt() -> bytes:
    return privacy.get_salt(ROOT)


def pseudo(value: Any, prefix: str = "SUBJ", length: int = 10) -> str:
    return privacy.pseudonymize(str(value), salt=salt(), prefix=prefix, length=length)


# MỚI (2026-11-27): input/slide pseudonyms of privacy.pseudonymize(prefix="SLIDE") -- "SLIDE-" + 10
# lowercase hex -- are already non-identifying. ~15% of them contain >= 6 consecutive digits, which the
# free-text "phone"/"long_digits" patterns rewrote ("SLIDE-[PHONE]"), so the Console could not name the input.
_SLIDE_PSEUDONYM = re.compile(r"(?<![\w-])SLIDE-(?:[0-9a-f]{10}|INVALID)(?![\w-])")


def clean_text(value: Any, limit: int = 300) -> str:
    """Redact free text through the project's sanitizer (paths, IDs, dates…).

    # SỬA (2026-11-27): exact pipeline slide pseudonyms are held out of the sanitizer and put back
    afterwards; everything else (phones, MRNs, paths, raw IDs) is redacted exactly as before.
    """
    text = str(value).replace("", "").replace("", "")
    kept: list[str] = []

    def hold(match: re.Match[str]) -> str:
        kept.append(match.group(0))
        return f"{len(kept) - 1}"

    cleaned = privacy.sanitize_text(_SLIDE_PSEUDONYM.sub(hold, text)).text
    return re.sub("(\\d+)", lambda match: kept[int(match.group(1))], cleaned)[:limit]


def new_token() -> str:
    return "t" + secrets.token_hex(8)


def resolve_user_path(value: str | Path) -> Path:
    candidate = Path(str(value)).expanduser()
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    return candidate.absolute()


def plain_dir(value: str | Path) -> Path | None:
    """Resolved directory without link/reparse components, else ``None``."""
    try:
        path = gui_artifacts._plain_path(resolve_user_path(value))
    except (ValueError, OSError):
        return None
    return path


def _lstat(path: Path) -> os.stat_result | None:
    try:
        info = path.lstat()
    except OSError:
        return None
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        return None
    return info


def is_file(path: Path | None) -> bool:
    info = _lstat(path) if path is not None else None
    return info is not None and stat.S_ISREG(info.st_mode)


def safe_stem(slide_id: str | None) -> str | None:
    """Slide id usable as the file stem the stages write; anything else is skipped."""
    if (not slide_id or slide_id in {".", ".."} or _UNSAFE_STEM.search(slide_id)
            or slide_id[-1] in " ." or len(slide_id.encode("utf-8")) > 200):
        return None
    return slide_id


def data_url(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def display_dir_label(path: Path, slide_names: Mapping[str, str] | None = None,
                      allow: frozenset[str] | set[str] = frozenset()) -> str:
    """Relative-to-workspace label; components that are neither pipeline names nor
    configured path names are pseudonymized (slide-id folders map to their pseudonym)."""
    names = slide_names or {}
    known = PIPELINE_DIR_NAMES | set(allow)
    try:
        parts = path.relative_to(ROOT).parts
        prefix = ""
    except ValueError:
        parts = path.parts[-2:]
        prefix = "…/"
    shown = [part if part in known else names.get(part) or pseudo(part, "DIR", 8) for part in parts]
    return prefix + "/".join(shown) if shown else "."


def configured_names(values: Mapping[str, str]) -> set[str]:
    """Every path component of the shared paths the user configured or the CLI defaults."""
    out: set[str] = set()
    for value in values.values():
        if isinstance(value, str) and value:
            out.update(part for part in Path(value).parts if part not in {"/", "\\"} and not part.endswith(":\\"))
    return out


def safe_name(name: str, slide_names: Mapping[str, str], allow: frozenset[str] | set[str] = frozenset()) -> str:
    """Show generic pipeline names; map ``<slide_id><suffix>`` to its pseudonym; else pseudonymize."""
    if name in GENERIC_NAMES or name in allow or name in PIPELINE_DIR_NAMES:
        return name
    hidden = name.startswith(".")
    body = name[1:] if hidden else name
    for suffix in _NAME_SUFFIXES:
        if body.endswith(suffix) and body[: -len(suffix)] in slide_names:
            return ("." if hidden else "") + slide_names[body[: -len(suffix)]] + suffix
    if body in slide_names:
        return slide_names[body]
    if name.endswith(".index.sqlite") and (name[:-13] in GENERIC_NAMES or name[:-13] in allow):
        return name
    suffix = Path(name).suffix.lower()
    return pseudo(name, "ART", 8) + (suffix if re.fullmatch(r"\.[a-z0-9]{1,8}", suffix) else "")


def safe_value(key: str, value: Any, depth: int = 0) -> Any:
    """Bounded sanitizer for sidecar JSON shown in the UI (allowlist of value shapes)."""
    lowered = str(key).casefold()
    if depth > 4:
        return "[…]"
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value if not isinstance(value, float) or math.isfinite(value) else None
    if lowered == "patch_id":
        return pseudo(value, "PATCH")
    if lowered in privacy.DEFAULT_PSEUDONYM_KEYS or lowered.endswith("_id") or lowered == "id":
        return pseudo(value, "SLIDE" if lowered == "slide_id" else "SUBJ")
    if isinstance(value, Mapping):
        return {(str(k) if re.fullmatch(r"[a-z0-9_]{1,48}", str(k)) else pseudo(k, "FIELD", 8)): safe_value(str(k), v, depth + 1)
                for k, v in list(value.items())[:64]}
    if isinstance(value, (list, tuple)):
        return [safe_value(key, item, depth + 1) for item in list(value)[:64]]
    text = str(value)
    if "path" in lowered or lowered in {"file", "filename", "source", "source_image", "locator", "location",
                                        "superseded_location", "wsi"}:
        return "[Đường dẫn đã che]"
    if lowered == "reason":
        return text if text in _STALE_REASONS else "[lý do đã che]"
    if _HEX.fullmatch(text) or _VERSION.fullmatch(text):
        return text
    if _TOKEN_TEXT.fullmatch(text) and not re.search(r"\d{4,}", text):
        return clean_text(text, 48)
    return pseudo(text[:4096], "TEXT")


# --------------------------------------------------------------------------- cached readers
@lru_cache(maxsize=4096)
def _json_cached(path: str, mtime_ns: int, size: int) -> dict[str, Any] | None:
    if size > MAX_JSON_BYTES:
        return None
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            return None
        value = json.loads(raw.decode("utf-8-sig"))
    except (OSError, ValueError, UnicodeError):
        return None
    return value if isinstance(value, dict) else None


def read_json(path: Path | None) -> dict[str, Any] | None:
    info = _lstat(path) if path is not None else None
    if info is None or not stat.S_ISREG(info.st_mode):
        return None
    return _json_cached(str(path), info.st_mtime_ns, info.st_size)


def _open_small_image(path: str, size: int) -> Any:
    from PIL import Image
    if size > MAX_IMAGE_BYTES:
        raise ValueError("Ảnh vượt giới hạn byte xem trước.")
    image = Image.open(path)
    if image.width * image.height > MAX_IMAGE_PIXELS:
        image.close()
        raise ValueError("Ảnh vượt giới hạn pixel xem trước.")
    return image


@lru_cache(maxsize=1024)
def _rail_thumb_cached(path: str, mtime_ns: int, size: int) -> str | None:
    try:
        from PIL import Image
        with _open_small_image(path, size) as image:
            small = image.convert("RGB").resize(RAIL_THUMB, Image.BILINEAR)
        buffer = io.BytesIO()
        small.save(buffer, format="JPEG", quality=82)
    except Exception:  # noqa: BLE001 - a broken preview never breaks the cohort view
        return None
    return data_url(buffer.getvalue(), "image/jpeg")


@lru_cache(maxsize=64)
def _thumb_cached(path: str, mtime_ns: int, size: int) -> str | None:
    """The 02 QC preview (512² PNG) as a JPEG data URL for the viewer."""
    try:
        with _open_small_image(path, size) as image:
            rgb = image.convert("RGB")
        buffer = io.BytesIO()
        rgb.save(buffer, format="JPEG", quality=90)
    except Exception:  # noqa: BLE001
        return None
    return data_url(buffer.getvalue(), "image/jpeg")


@lru_cache(maxsize=32)
def _mask_cached(path: str, mtime_ns: int, size: int) -> tuple[str, int, int] | None:
    """Binary mask PNG, nearest-neighbour downscaled for display only."""
    try:
        from PIL import Image
        with _open_small_image(path, size) as image:
            mask = image.convert("L")
        longest = max(mask.width, mask.height)
        if longest > MAX_MASK_DISPLAY:
            scale = MAX_MASK_DISPLAY / longest
            mask = mask.resize((max(1, round(mask.width * scale)), max(1, round(mask.height * scale))), Image.NEAREST)
        buffer = io.BytesIO()
        mask.save(buffer, format="PNG", optimize=True)
    except Exception:  # noqa: BLE001
        return None
    return data_url(buffer.getvalue(), "image/png"), mask.width, mask.height


def cached_image(path: Path | None, kind: str) -> Any:
    info = _lstat(path) if path is not None else None
    if info is None or not stat.S_ISREG(info.st_mode):
        return None
    reader = {"rail": _rail_thumb_cached, "thumb": _thumb_cached, "mask": _mask_cached}[kind]
    return reader(str(path), info.st_mtime_ns, info.st_size)


@dataclass(frozen=True)
class PatchTable:
    """Parsed partial manifest columns (first ``MAX_DISPLAY_PATCHES`` rows, manifest order)."""

    ids: tuple[str, ...]
    xs: tuple[int, ...]
    ys: tuple[int, ...]
    ratios: tuple[float, ...]
    levels: tuple[int, ...]
    sizes: tuple[int, ...]
    paths: tuple[str, ...]
    pages: tuple[str, ...]
    roles: tuple[str, ...]
    fps: tuple[str, ...]
    total: int
    truncated: bool


@lru_cache(maxsize=4)
def _patch_table_cached(path: str, mtime_ns: int, size: int) -> PatchTable | None:
    cols: dict[str, list[Any]] = {key: [] for key in ("ids", "xs", "ys", "ratios", "levels", "sizes", "paths", "pages", "roles", "fps")}
    total = 0
    truncated = False
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not {"x", "y"} <= set(reader.fieldnames):
                return None
            for row in reader:
                if total >= MAX_PARTIAL_SCAN:
                    truncated = True
                    break
                total += 1
                if len(cols["ids"]) >= MAX_DISPLAY_PATCHES:
                    truncated = True
                    continue
                try:
                    x, y = int(float(row.get("x") or "")), int(float(row.get("y") or ""))
                    ratio = float(row.get("tissue_ratio") or "nan")
                    level = int(float(row.get("level") or 0))
                    patch_size = int(float(row.get("size") or 0))
                except (TypeError, ValueError):
                    continue
                cols["ids"].append(str(row.get("patch_id") or ""))
                cols["xs"].append(x)
                cols["ys"].append(y)
                cols["ratios"].append(round(ratio, 4) if math.isfinite(ratio) else 0.0)
                cols["levels"].append(level)
                cols["sizes"].append(patch_size)
                cols["paths"].append(str(row.get("path") or ""))
                cols["pages"].append(str(row.get("page") or ""))
                cols["roles"].append(str(row.get("source_role") or ""))
                cols["fps"].append(str(row.get("generation_fp") or ""))
    except (OSError, UnicodeError, csv.Error):
        return None
    return PatchTable(**{key: tuple(value) for key, value in cols.items()}, total=total, truncated=truncated)


def patch_table(path: Path | None) -> PatchTable | None:
    info = _lstat(path) if path is not None else None
    if info is None or not stat.S_ISREG(info.st_mode):
        return None
    return _patch_table_cached(str(path), info.st_mtime_ns, info.st_size)


@lru_cache(maxsize=512)
def _h5_cached(path: str, mtime_ns: int, size: int) -> dict[str, Any]:
    """Shape/dtype/chunks/alignment and a few safe attrs; never reads a feature payload."""
    try:
        import h5py
        out: dict[str, Any] = {}
        with h5py.File(path, "r") as handle:
            link = handle.get("features", getlink=True)
            if isinstance(link, h5py.HardLink) and isinstance(handle["features"], h5py.Dataset):
                features = handle["features"]
                out["rows"] = int(features.shape[0]) if features.ndim else None
                out["dim"] = int(features.shape[1]) if features.ndim > 1 else None
                out["dtype"] = str(features.dtype)
                out["chunks"] = list(features.chunks) if features.chunks else None
                align: dict[str, bool] = {}
                for key in ("coords", "x", "y", "patch_id"):
                    if key in handle and isinstance(handle.get(key, getlink=True), h5py.HardLink):
                        obj = handle[key]
                        align[key] = isinstance(obj, h5py.Dataset) and obj.ndim > 0 and obj.shape[0] == features.shape[0]
                out["align"] = align
            for key in ("encoder", "normalization", "embedding_space"):
                if key in handle.attrs:
                    value = handle.attrs[key]
                    text = value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)
                    out[key] = clean_text(text, 80)
        return out
    except Exception:  # noqa: BLE001 - corrupt/locked file is reported, not raised
        return {"error": "Không đọc được metadata HDF5."}


def h5_meta(path: Path | None) -> dict[str, Any] | None:
    info = _lstat(path) if path is not None else None
    if info is None or not stat.S_ISREG(info.st_mode):
        return None
    result = dict(_h5_cached(str(path), info.st_mtime_ns, info.st_size))
    result["bytes"] = info.st_size
    return result


# --------------------------------------------------------------------------- environment / catalog extras
@lru_cache(maxsize=1)
def env_info() -> dict[str, str]:
    try:
        import streamlit
        version = streamlit.__version__
    except Exception:  # noqa: BLE001
        version = "?"
    return {"python": platform.python_version(), "streamlit": version, "platform": sys.platform}


@lru_cache(maxsize=1)
def status_taxonomy() -> list[str]:
    """Literal 03b status names, read from the stage source (never invented)."""
    script = ROOT / "scripts" / "03b_ingest_prepped_patches.py"
    try:
        text = script.read_text(encoding="utf-8-sig")
    except OSError:
        return []
    found = re.findall(r'"(rejected:[a-z_]+|error_[a-z_]+|size_mismatch|qc_warning:[a-z_]+|skipped_[a-z_]+)"', text)
    return sorted(set(found), key=lambda name: (not name.startswith("rejected"), not name.startswith("error"), name))


@lru_cache(maxsize=1)
def required_columns() -> tuple[str, ...]:
    """REQUIRED_COLUMNS of stage 01's registry, read as a literal (no import)."""
    source = ROOT / "src" / "utils" / "source_registry.py"
    try:
        tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    except (OSError, SyntaxError):
        return ()
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "REQUIRED_COLUMNS"):
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                return ()
            return tuple(str(item) for item in value)
    return ()


# --------------------------------------------------------------------------- slide artifacts
@dataclass(frozen=True)
class SlidePaths:
    mask: Path
    thumb: Path
    meta: Path
    stale: Path
    partial: Path
    gen: Path
    h5: Path


@dataclass(frozen=True)
class SharedDirs:
    mask: Path | None
    partial: Path | None
    patch: Path | None
    feature: Path | None


def shared_dirs(shared: Mapping[str, str]) -> SharedDirs:
    return SharedDirs(plain_dir(shared["mask_dir"]), plain_dir(shared["partial_dir"]),
                      plain_dir(shared["patch_dir"]), plain_dir(shared["feature_dir"]))


def slide_paths(slide_id: str | None, dirs: SharedDirs) -> SlidePaths | None:
    """File names exactly as stages 02/03/04 write them for this slide."""
    stem = safe_stem(slide_id)
    if stem is None:
        return None
    missing = Path(os.devnull) / "unavailable"
    mask_dir = dirs.mask or missing
    return SlidePaths(
        mask=mask_dir / f"{stem}.png", thumb=mask_dir / f"{stem}_thumb.png",
        meta=mask_dir / f"{stem}_mask_meta.json", stale=mask_dir / f"{stem}_downstream_stale.json",
        partial=(dirs.partial or missing) / f"{stem}.csv",
        gen=(dirs.patch or missing) / stem / f".{stem}_patch_generation.json",
        h5=(dirs.feature or missing) / f"{stem}.h5",
    )


def source_exists(source_path: str | None) -> bool | None:
    """Stat only the manifest source; never opens image data."""
    if not source_path:
        return None
    candidate = Path(source_path).expanduser()
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    try:
        return candidate.is_file()
    except OSError:
        return False


def _pair(value: Any, kind: type) -> list[Any] | None:
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
        converted = [kind(item) for item in value]
        return converted if all(math.isfinite(float(item)) and float(item) > 0 for item in converted) else None
    return None


def mask_meta_view(meta: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not meta:
        return None
    shape = _pair(meta.get("mask_shape"), int)
    if shape is None:
        return None
    tissue = meta.get("tissue_fraction")
    otsu = meta.get("threshold_value")
    backend = meta.get("reader_backend")
    rgb = meta.get("rgb_policy")
    return {
        "shape": shape, "slide": _pair(meta.get("slide_shape"), int), "ds": _pair(meta.get("mask_downsample"), float),
        "tissue": float(tissue) if isinstance(tissue, (int, float)) and not isinstance(tissue, bool) and 0 <= tissue <= 1 else None,
        "otsu": int(otsu) if isinstance(otsu, (int, float)) and not isinstance(otsu, bool) else None,
        "thumbMax": meta.get("thumb_max_size") if isinstance(meta.get("thumb_max_size"), int) else None,
        "space": "thumbnail" if meta.get("mask_space") == "thumbnail" else None,
        "spaceV": meta.get("mask_space_version") if isinstance(meta.get("mask_space_version"), int) else None,
        "backend": clean_text(backend, 32) if isinstance(backend, str) and _TOKEN_TEXT.fullmatch(backend) else None,
        "rgbPolicy": clean_text(rgb.get("policy_id"), 40) if isinstance(rgb, Mapping) and isinstance(rgb.get("policy_id"), str) else None,
    }


def _mtime(path: Path) -> float:
    info = _lstat(path)
    return info.st_mtime if info is not None else 0.0


def row_summary(row: ManifestRow, paths: SlidePaths | None, *, with_thumb: bool) -> dict[str, Any]:
    """Status of one manifest row from the artifacts the stages wrote."""
    sid = row.display.get("slide_id") or row.token.split(" · ", 1)[0]
    suffix = Path(row.source_path).suffix.lower().lstrip(".") if row.source_path else ""
    fmt = suffix if re.fullmatch(r"[a-z0-9]{1,8}", suffix) else ""
    present = source_exists(row.source_path)
    meta = mask_meta_view(read_json(paths.meta)) if paths else None
    has_mask = bool(paths and is_file(paths.mask))
    gen = read_json(paths.gen) if paths else None
    has_partial = bool(paths and is_file(paths.partial))
    h5_info = _lstat(paths.h5) if paths else None
    has_h5 = h5_info is not None and stat.S_ISREG(h5_info.st_mode)
    stale_doc = read_json(paths.stale) if paths else None
    stale_active = bool(stale_doc) and (gen is None or _mtime(paths.stale) > _mtime(paths.gen))
    count = gen.get("patch_count") if gen else None
    patches = count if isinstance(count, int) and not isinstance(count, bool) and count >= 0 else None
    flags: list[dict[str, str]] = []
    if present is False:
        flags.append({"s": "source:missing", "d": "Đường dẫn nguồn trong manifest không tồn tại trên máy này.", "cls": "err"})
    if stale_active:
        reason = safe_value("reason", stale_doc.get("reason")) if stale_doc else ""
        flags.append({"s": "mask:downstream_stale", "d": f"02 đánh dấu artifact hạ nguồn stale ({reason}); chạy lại 03/04.", "cls": "warn"})
    if has_mask and meta is None:
        flags.append({"s": "mask:no_sidecar", "d": "Mask PNG không có sidecar _mask_meta.json hợp lệ (03 cần --legacy-mask-policy).", "cls": "warn"})
    if meta:
        flags.append({"s": f"mask_space:{meta['space'] or '?'} v{meta['spaceV'] or '?'}",
                      "d": f"reader {meta['backend'] or '?'} · thumb_max_size {meta['thumbMax'] or '?'}", "cls": "ready"})
    if has_h5:
        status, cls, label = "features", "ready", "features"
    elif has_partial or patches is not None:
        status, cls, label = "patches", "ready", "patches"
    elif has_mask:
        status, cls, label = "mask", "run", "mask"
    else:
        status, cls, label = "idle", "idle", "chưa chạy"
    if stale_active and status in {"features", "patches"}:
        status, cls, label = "stale", "warn", "stale"
    if present is False and status == "idle":
        status, cls, label = "missing", "err", "thiếu nguồn"
    slide_shape = meta["slide"] if meta else None
    fp = gen.get("generation_fp") if gen else None
    return {
        "tok": row.token, "sid": sid, "ord": row.ordinal, "fmt": fmt, "present": present,
        "w": slide_shape[0] if slide_shape else None, "h": slide_shape[1] if slide_shape else None, "mpp": None,
        "cohort": row.display.get("cohort") or None, "tissue": meta["tissue"] if meta else None, "patches": patches,
        "mask": has_mask, "h5": has_h5, "stale": stale_active, "status": status, "cls": cls, "label": label,
        "meta": {key: value for key, value in row.display.items() if key != "slide_id"},
        "lineage": {"mask_shape": meta["shape"] if meta else None, "otsu": meta["otsu"] if meta else None,
                    "fp": fp if isinstance(fp, str) and _HEX.fullmatch(fp) else None,
                    "h5_bytes": h5_info.st_size if has_h5 else None},
        "flags": flags,
        "img": cached_image(paths.thumb, "rail") if paths and with_thumb else None,
    }


@dataclass
class CohortState:
    """Server-only cohort data; never sent to the browser."""

    path: str
    rows: dict[str, ManifestRow]
    slide_names: dict[str, str]


def empty_cohort(path: str, rev: int, *, status: str = "empty", error: str | None = None) -> dict[str, Any]:
    return {"rev": rev, "path": path, "name": clean_text(Path(path).name, 80) if path else "slides.csv",
            "status": status, "error": error, "required_ok": False, "columns": [], "rows": [], "total": 0,
            "scanned": 0, "truncated": False, "stats": {"rows": 0, "masks": 0, "patches": 0, "h5": 0, "present": 0}}


def cohort_payload(path_text: str, shared: Mapping[str, str], rev: int) -> tuple[dict[str, Any], CohortState]:
    """Load the first rows of a slide manifest and summarize their artifacts."""
    result = read_manifest_rows(path_text, limit=MAX_COHORT_ROWS, expected_header=list(required_columns()))
    dirs = shared_dirs(shared)
    rows: list[dict[str, Any]] = []
    by_token: dict[str, ManifestRow] = {}
    names: dict[str, str] = {}
    for index, row in enumerate(result.rows):
        summary = row_summary(row, slide_paths(row.raw_slide_id, dirs), with_thumb=index < MAX_RAIL_THUMBS)
        rows.append(summary)
        by_token[row.token] = row
        if row.raw_slide_id:
            names[row.raw_slide_id] = summary["sid"]
    payload = empty_cohort(path_text, rev, status="loaded")
    payload.update({
        "required_ok": result.header_matches, "columns": list(result.columns), "rows": rows, "total": len(rows),
        "scanned": result.scanned_rows, "truncated": result.truncated,
        "stats": {"rows": len(rows), "masks": sum(1 for r in rows if r["mask"]),
                  "patches": sum(r["patches"] or 0 for r in rows), "h5": sum(1 for r in rows if r["h5"]),
                  "present": sum(1 for r in rows if r["present"])},
    })
    return payload, CohortState(path_text, by_token, names)


# --------------------------------------------------------------------------- studio
@dataclass
class StudioCache:
    """Server-only data for the active slide (patch rows keep their manifest order)."""

    tok: str
    slide_id: str
    sid: str
    paths: SlidePaths | None
    table: PatchTable | None


def _spatial_view(spatial: Any) -> dict[str, Any] | None:
    if not isinstance(spatial, Mapping):
        return None
    out: dict[str, Any] = {}
    for key, value in list(spatial.items())[:32]:
        if not re.fullmatch(r"[a-z0-9_]{1,48}", str(key)):
            continue
        if isinstance(value, bool) or (isinstance(value, (int, float)) and math.isfinite(float(value))):
            out[str(key)] = value
        elif isinstance(value, str) and _TOKEN_TEXT.fullmatch(value) and not re.search(r"\d{4,}", value):
            out[str(key)] = value
    return out or None


def studio_payload(row: ManifestRow, shared: Mapping[str, str], rev: int,
                   scores: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], StudioCache]:
    """Everything the viewer draws for one slide, from existing artifacts only."""
    dirs = shared_dirs(shared)
    paths = slide_paths(row.raw_slide_id, dirs)
    summary = row_summary(row, paths, with_thumb=False)
    errors: list[str] = []
    meta = mask_meta_view(read_json(paths.meta)) if paths else None
    thumb = cached_image(paths.thumb, "thumb") if paths else None
    mask = cached_image(paths.mask, "mask") if paths else None
    if paths and is_file(paths.mask) and mask is None:
        errors.append("Mask PNG vượt giới hạn xem trước hoặc không giải mã được.")
    table = patch_table(paths.partial) if paths else None
    patches = None
    grid = None
    slide = {"w": meta["slide"][0], "h": meta["slide"][1]} if meta and meta.get("slide") else None
    if table is not None and table.ids:
        size = next((value for value in table.sizes if value > 0), FIXED["size"])
        patches = {"total": table.total, "n": len(table.ids), "x": list(table.xs), "y": list(table.ys),
                   "r": list(table.ratios), "size": size, "level": table.levels[0] if table.levels else 0,
                   "truncated": table.truncated}
    if slide is None and patches:
        # No 02 sidecar: the canvas is the bounding box of the real patch coordinates (labelled as such).
        slide = {"w": max(patches["x"]) + patches["size"], "h": max(patches["y"]) + patches["size"], "extent": True}
    if slide:
        size = patches["size"] if patches else FIXED["size"]
        cols = len(range(0, slide["w"] - size + 1, size)) if slide["w"] >= size else 0
        rows_n = len(range(0, slide["h"] - size + 1, size)) if slide["h"] >= size else 0
        grid = {"size": size, "cols": cols, "rows": rows_n, "total": cols * rows_n}
    gen_doc = read_json(paths.gen) if paths else None
    gen = None
    if gen_doc:
        fp = gen_doc.get("generation_fp")
        count = gen_doc.get("patch_count")
        gen = {"fp": fp if isinstance(fp, str) and _HEX.fullmatch(fp) else None,
               "count": count if isinstance(count, int) and not isinstance(count, bool) else None,
               "spatial": _spatial_view(gen_doc.get("spatial_execution"))}
    h5 = h5_meta(paths.h5) if paths else None
    stale = None
    if summary["stale"] and paths:
        doc = read_json(paths.stale) or {}
        stale = {"reason": safe_value("reason", doc.get("reason"))}
    payload = {
        "key": f"{row.token}|{rev}", "tok": row.token, "sid": summary["sid"], "fmt": summary["fmt"],
        "present": summary["present"], "cohort": summary["cohort"], "meta": summary["meta"],
        "slide": slide, "mpp": None, "maskMeta": meta, "stale": stale,
        "thumb": thumb, "mask": mask[0] if mask else None, "maskDisp": [mask[1], mask[2]] if mask else None,
        "patches": patches, "grid": grid, "gen": gen,
        "h5": {key: h5.get(key) for key in ("rows", "dim", "dtype", "encoder", "normalization")} if h5 and "error" not in h5 else None,
        "fixed": dict(FIXED), "scores": dict(scores) if scores else None, "errors": errors,
    }
    return payload, StudioCache(row.token, row.raw_slide_id or "", summary["sid"], paths, table)


def _patch_file(raw: str) -> Path | None:
    if not raw or "\x00" in raw:
        return None
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    return candidate


def _read_patch_image(path: Path | None) -> tuple[str | None, int | None, str | None]:
    """Original patch bytes (JPEG/PNG) as a data URL after header-only bounds checks."""
    info = _lstat(path) if path is not None else None
    if info is None or not stat.S_ISREG(info.st_mode):
        return None, None, "Không tìm thấy file patch."
    if info.st_size > MAX_PATCH_BYTES:
        return None, info.st_size, "Patch vượt giới hạn xem trước."
    try:
        from PIL import Image
        with Image.open(path) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                return None, info.st_size, "Patch vượt giới hạn pixel."
            mime = {"JPEG": "image/jpeg", "PNG": "image/png"}.get(image.format or "")
        if mime is None:
            return None, info.st_size, "Định dạng patch không hỗ trợ xem trước."
        with open(path, "rb") as handle:
            raw = handle.read(MAX_PATCH_BYTES + 1)
    except Exception:  # noqa: BLE001
        return None, info.st_size, "Không đọc được file patch."
    return data_url(raw[:MAX_PATCH_BYTES], mime), info.st_size, None


def patch_detail(cache: StudioCache, index: int) -> dict[str, Any]:
    table = cache.table
    if table is None or type(index) is not int or not 0 <= index < len(table.ids):
        raise ValueError("Patch không thuộc slide đang mở.")
    path = _patch_file(table.paths[index])
    image, size, error = _read_patch_image(path)
    prov = read_json(path.with_suffix(".prov.json")) if path is not None else None
    fp = table.fps[index]
    page = table.pages[index]
    role = table.roles[index]
    return {
        "kind": "patch", "tok": cache.tok, "i": index, "pid": pseudo(table.ids[index] or f"{cache.slide_id}#{index}", "PATCH"),
        "x": table.xs[index], "y": table.ys[index], "level": table.levels[index], "size": table.sizes[index],
        "ratio": table.ratios[index], "page": page if re.fullmatch(r"\d{0,6}", page) else "",
        "role": role if _TOKEN_TEXT.fullmatch(role or "-") and not re.search(r"\d{4,}", role) else "",
        "fp": fp if _HEX.fullmatch(fp or "") else None, "img": image, "bytes": size,
        "prov": safe_value("prov", prov) if prov else None, "error": error,
    }


# --------------------------------------------------------------------------- exports (bounded, sanitized)
def export_mask(cache: StudioCache) -> dict[str, Any]:
    path = cache.paths.mask if cache.paths else None
    info = _lstat(path) if path is not None else None
    if info is None or not stat.S_ISREG(info.st_mode) or info.st_size > MAX_IMAGE_BYTES:
        raise ValueError("Không có mask PNG (hoặc vượt giới hạn) cho slide này.")
    with open(path, "rb") as handle:
        raw = handle.read(MAX_IMAGE_BYTES + 1)
    return {"kind": "download", "name": f"{cache.sid}_mask.png", "mime": "image/png", "data": data_url(raw, "image/png")}


def export_sidecar(cache: StudioCache) -> dict[str, Any]:
    doc = read_json(cache.paths.gen) if cache.paths else None
    if not doc:
        raise ValueError("Slide chưa có sidecar thế hệ của 03.")
    text = json.dumps(safe_value("sidecar", doc), ensure_ascii=False, indent=2)
    return {"kind": "download", "name": f".{cache.sid}_patch_generation.json", "mime": "application/json",
            "data": data_url(text.encode("utf-8"), "application/json")}


def export_manifest(cache: StudioCache) -> dict[str, Any]:
    table = cache.table
    if table is None or not table.ids:
        raise ValueError("Slide chưa có partial manifest của 03.")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["patch_id", "slide_id", "x", "y", "level", "size", "tissue_ratio", "path", "page", "source_role", "generation_fp"])
    for index in range(len(table.ids)):
        role = table.roles[index]
        writer.writerow([pseudo(table.ids[index], "PATCH"), cache.sid, table.xs[index], table.ys[index], table.levels[index],
                         table.sizes[index], table.ratios[index], "[masked]",
                         table.pages[index] if re.fullmatch(r"\d{0,6}", table.pages[index]) else "",
                         role if _TOKEN_TEXT.fullmatch(role or "-") else "",
                         table.fps[index] if _HEX.fullmatch(table.fps[index] or "") else ""])
    suffix = "_first%d" % len(table.ids) if table.truncated else ""
    return {"kind": "download", "name": f"{cache.sid}_patches{suffix}_pseudonymized.csv", "mime": "text/csv",
            "data": data_url(buffer.getvalue().encode("utf-8"), "text/csv")}


def export_contact_sheet(cache: StudioCache, limit: int = 64) -> dict[str, Any]:
    """Montage of the first patch JPEGs (display copy; no pixel statistics)."""
    from PIL import Image, ImageDraw
    table = cache.table
    if table is None or not table.ids:
        raise ValueError("Chưa có patch nào cho slide này.")
    count = min(limit, len(table.ids))
    cols, cell, gap = 8, 110, 6
    rows_n = math.ceil(count / cols)
    sheet = Image.new("RGB", (cols * cell + (cols + 1) * gap, rows_n * cell + (rows_n + 1) * gap), (18, 16, 42))
    draw = ImageDraw.Draw(sheet)
    for index in range(count):
        x, y = gap + (index % cols) * (cell + gap), gap + (index // cols) * (cell + gap)
        path = _patch_file(table.paths[index])
        info = _lstat(path) if path is not None else None
        tile = None
        if info is not None and stat.S_ISREG(info.st_mode) and info.st_size <= MAX_PATCH_BYTES:
            try:
                with Image.open(path) as image:
                    if image.width * image.height <= MAX_IMAGE_PIXELS:
                        tile = image.convert("RGB").resize((cell, cell), Image.BILINEAR)
            except Exception:  # noqa: BLE001
                tile = None
        if tile is not None:
            sheet.paste(tile, (x, y))
        else:
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], fill=(36, 30, 66))
        draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(232, 67, 127))
        draw.rectangle([x, y + cell - 15, x + cell - 1, y + cell - 1], fill=(10, 8, 20))
        draw.text((x + 4, y + cell - 13), f"#{index + 1} r{table.ratios[index]:.2f}", fill=(163, 230, 53))
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG")
    return {"kind": "download", "name": f"{cache.sid}_contact_sheet.png", "mime": "image/png",
            "data": data_url(buffer.getvalue(), "image/png")}


# --------------------------------------------------------------------------- jobs
_PUBLIC_ERROR = re.compile(r"[A-Z_]{3,40}")


def jobs_payload(snapshots: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Public JobManager snapshots → UI rows (numbers, categories, redacted tails)."""
    items: list[dict[str, Any]] = []
    for job in snapshots:
        identifier = str(job.get("id") or "")
        if not re.fullmatch(r"[0-9a-f]{32}", identifier):
            continue
        state = str(job.get("state") or "").upper()
        peak = job.get("peak_rss")
        elapsed = job.get("elapsed_s")
        created = job.get("created_at")
        code = job.get("returncode")
        error = job.get("error")
        stage = job.get("current_stage") or job.get("stage")
        environment = job.get("environment")
        items.append({
            "id": identifier, "short": identifier[:8], "label": clean_text(job.get("label") or "Job", 80), "state": state,
            "stage": stage if isinstance(stage, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", stage) else None,
            "done": int(job.get("completed_count") or 0), "total": int(job.get("commands_count") or 0),
            "elapsed": float(elapsed) if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) and math.isfinite(elapsed) else None,
            "rc": code if isinstance(code, int) and not isinstance(code, bool) else None,
            "error": error if isinstance(error, str) and _PUBLIC_ERROR.fullmatch(error) else (clean_text(error, 64) if error else None),
            "tail": clean_text(job.get("log_tail") or "", 2048),
            "rss": peak if isinstance(peak, int) and not isinstance(peak, bool) and peak > 0 else None,
            # SỬA (stage-00 routes): records are read from disk; re-apply the jobs.py whitelist
            # (packages, CUDA, native/codec status, per-route readiness, RESULT) before display.
            "env": gui_jobs.public_environment(environment),
            "created": float(created) if isinstance(created, (int, float)) and not isinstance(created, bool) else None,
        })
    return {"t": time.time(), "items": items, "active": any(item["state"] in {"RUNNING", "PENDING", "CANCELLING"} for item in items)}


# --------------------------------------------------------------------------- artifact listings
_KINDS = gui_artifacts.KINDS


def _scan_dir(folder: Path, limit: int) -> tuple[list[tuple[str, Path, str, int, float]], bool]:
    """Newest supported entries of one directory (bounded scan, nonrecursive)."""
    entries: list[tuple[str, Path, str, int, float]] = []
    more = False
    with os.scandir(folder) as iterator:
        for count, entry in enumerate(iterator):
            if count >= MAX_DIR_SCAN:
                more = True
                break
            if entry.name.startswith(".") or entry.name.endswith(".tmp") or entry.is_symlink():
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if getattr(info, "st_file_attributes", 0) & 0x400:
                continue
            kind = "directory" if entry.is_dir(follow_symlinks=False) else _KINDS.get(Path(entry.name).suffix.lower())
            if kind is None:
                continue
            entries.append((entry.name, Path(entry.path), kind, info.st_size, info.st_mtime))
    entries.sort(key=lambda item: item[4], reverse=True)
    if len(entries) > limit:
        more = True
    return entries[:limit], more


def artifact_groups(shared: Mapping[str, str], slide_names: Mapping[str, str],
                    tokens: dict[str, Path], rev: int, per_dir: int = 30) -> dict[str, Any]:
    """Recent outputs in the configured stage directories (Runs → Artifacts)."""
    allow = configured_names(shared)
    specs = [("Manifest", resolve_user_path(shared["slide_manifest"]).parent)]
    patch_parent = resolve_user_path(shared["patch_manifest"]).parent
    if patch_parent != specs[0][1]:
        specs.append(("Patch manifest", patch_parent))
    specs += [("Mask · 02", resolve_user_path(shared["mask_dir"])), ("Partial manifest · 03", resolve_user_path(shared["partial_dir"])),
              ("Feature H5 · 04", resolve_user_path(shared["feature_dir"]))]
    groups: list[dict[str, Any]] = []
    for title, folder in specs:
        label = f"{title} · {display_dir_label(folder, slide_names, allow)}"
        plain = plain_dir(folder)
        if plain is None:
            groups.append({"label": label, "error": "Đường dẫn đi qua symlink/reparse point.", "items": []})
            continue
        if not plain.is_dir():
            groups.append({"label": label, "missing": True, "items": []})
            continue
        try:
            entries, more = _scan_dir(plain, per_dir)
        except OSError:
            groups.append({"label": label, "error": "Không đọc được thư mục.", "items": []})
            continue
        items = []
        for name, path, kind, size, _ in entries:
            token = new_token()
            tokens[token] = path
            items.append({"tok": token, "name": safe_name(name, slide_names, allow), "kind": kind, "size": size})
        groups.append({"label": label, "items": items, "more": more})
    return {"rev": rev, "groups": groups}


def browse_listing(directory: Path, page: int, slide_names: Mapping[str, str], tokens: dict[str, Path],
                   rev: int, allow: frozenset[str] | set[str] = frozenset()) -> dict[str, Any]:
    """One page (100 entries) of a directory through the existing bounded lister."""
    page = max(1, int(page))
    try:
        items = gui_artifacts.list_artifacts(directory, limit=100, offset=(page - 1) * 100)
    except (ValueError, OSError) as exc:
        return {"rev": rev, "label": display_dir_label(directory, slide_names, allow), "page": page, "items": [], "error": clean_text(exc)}
    out = []
    for item in items:
        path = Path(item["path"])
        token = new_token()
        tokens[token] = path
        out.append({"tok": token, "name": safe_name(path.name, slide_names, allow), "kind": item.get("kind"),
                    "size": item.get("size_bytes")})
    return {"rev": rev, "label": display_dir_label(directory, slide_names, allow), "page": page, "items": out, "more": len(items) >= 100}


def inspect_payload(path: Path, slide_names: Mapping[str, str], allow: frozenset[str] | set[str] = frozenset()) -> dict[str, Any]:
    """Bounded preview through ``artifacts.inspect_artifact`` (no feature payload, no WSI decode).

    # SỬA (QA/SEC 2026-11-29, U-02): a CSV field above the csv module's limit and an image whose header declares a
    pixel count above Pillow's decompression-bomb limit are validation results (clear message), not the
    dispatcher's "unexpected error". The guards themselves are unchanged: nothing more is read or decoded.
    """
    from PIL import Image
    try:
        preview = gui_artifacts.inspect_artifact(path, row_limit=50)
    except csv.Error as exc:
        raise ValueError("CSV sai định dạng hoặc có trường vượt giới hạn của bộ đọc CSV; không xem trước được.") from exc
    except Image.DecompressionBombError as exc:
        raise ValueError("Ảnh khai báo số pixel vượt giới hạn chống decompression bomb; không giải mã.") from exc
    image = preview.pop("preview_image", None)
    if isinstance(image, (bytes, bytearray)):
        preview["image"] = data_url(bytes(image), "image/png")
    size = (preview.get("metadata") or {}).get("size_bytes")
    return {"kind": "inspect", "title": safe_name(path.name, slide_names, allow), "kind_label": preview.get("kind"),
            "size": size, "preview": preview}


def features_payload(directory: Path, slide_names: Mapping[str, str], rev: int, limit: int = 100,
                     allow: frozenset[str] | set[str] = frozenset(),
                     tokens: dict[str, Path] | None = None) -> dict[str, Any]:
    """Per-slide HDF5 metadata (shape/dtype/chunks/alignment + safe attrs).

    # SỬA (INPUT-IMPORT): with ``tokens`` each row gets an opaque ``tok`` (path stays server-side) so the
    shell can ask for a byte-identical copy of that file; nothing else changes.
    """
    label = display_dir_label(directory, slide_names, allow)
    plain = plain_dir(directory)
    if plain is None or not plain.is_dir():
        return {"rev": rev, "dir": label, "items": [], "error": "Thư mục feature không tồn tại hoặc đi qua symlink."}
    items: list[dict[str, Any]] = []
    more = False
    try:
        with os.scandir(plain) as iterator:
            for count, entry in enumerate(iterator):
                if count >= MAX_DIR_SCAN:
                    more = True
                    break
                if not entry.name.lower().endswith((".h5", ".hdf5")) or entry.name.startswith(".") or entry.is_symlink():
                    continue
                if len(items) >= limit:
                    more = True
                    break
                meta = h5_meta(Path(entry.path)) or {"error": "Không đọc được metadata HDF5."}
                item = {"name": safe_name(entry.name, slide_names, allow), "size": meta.get("bytes"), "rows": meta.get("rows"),
                        "dim": meta.get("dim"), "dtype": meta.get("dtype"), "align": meta.get("align") or {},
                        "encoder": meta.get("encoder"), "normalization": meta.get("normalization"), "error": meta.get("error")}
                if tokens is not None:  # MỚI (INPUT-IMPORT)
                    item["tok"] = new_token()
                    tokens[item["tok"]] = Path(entry.path)
                items.append(item)
    except OSError:
        return {"rev": rev, "dir": label, "items": [], "error": "Không đọc được thư mục feature."}
    items.sort(key=lambda item: item["name"])
    return {"rev": rev, "dir": label, "items": items, "more": more, "error": None}


# --------------------------------------------------------------------------- P26 score NPZ (read-only)
def _open_npy(archive: zipfile.ZipFile, member: str) -> tuple[Any, int, Any]:
    import numpy as np
    stream = archive.open(member + ".npy")
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError("NPY version không hỗ trợ.")
    if fortran or len(shape) != 1 or dtype.hasobject:
        raise ValueError("Member NPZ không phải mảng 1 chiều.")
    return stream, int(shape[0]), dtype


def _iter_npy(stream: Any, rows: int, dtype: Any, chunk: int = 65536) -> Iterator[Any]:
    import numpy as np
    remaining = rows
    while remaining > 0:
        take = min(chunk, remaining)
        raw = stream.read(take * dtype.itemsize)
        if len(raw) != take * dtype.itemsize:
            raise ValueError("NPZ bị cắt cụt.")
        yield np.frombuffer(raw, dtype=dtype)
        remaining -= take


def score_hits(path: Path, k: int, cache: StudioCache | None, slide_names: Mapping[str, str], rev: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Top-k rows of an existing P26/07 score NPZ (streamed, bounded); see ``_score_hits``.

    # MỚI (QA/SEC 2026-11-29, U-02): a damaged archive (not a zip, bad CRC-32, corrupt deflate stream, truncated
    member) is reported as a validation error with a clear message instead of the dispatcher's "unexpected error".
    Nothing else changes: the same values, the same top-k.
    """
    try:
        return _score_hits(path, k, cache, slide_names, rev)
    except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
        raise ValueError("File score .npz bị hỏng hoặc không phải NPZ (zip) hợp lệ.") from exc


def _score_hits(path: Path, k: int, cache: StudioCache | None, slide_names: Mapping[str, str], rev: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Top-k rows of an existing P26/07 score NPZ (streamed, bounded).

    Values are those written by ``bank_adapter.score_07``; nothing is rescored.
    Optionally aligns scores to the active slide's displayed patches by patch_id.
    # SỬA (QA/SEC 2026-11-29, SEC-11): rows per read follow ``MAX_SCORE_CHUNK_BYTES`` (all four members read the same
    row ranges, as before). Ordinary files keep 65536-row reads, so their result is unchanged; for very wide
    patch_id dtypes only the read size changes (top-k values and the Studio overlay are the same; among exactly
    equal scores at the k-th place the one shown may differ, as with any chunk boundary).
    """
    import numpy as np
    k = max(1, min(int(k), 50))
    info = _lstat(path)
    if info is None or not stat.S_ISREG(info.st_mode):
        raise ValueError("Không tìm thấy file score .npz.")
    with zipfile.ZipFile(path) as archive:
        names = {name[:-4] for name in archive.namelist() if name.endswith(".npy")}
        if not {"anomaly_score", "patch_id", "x", "y"} <= names:
            raise ValueError("NPZ không có các khoá score của P26/07 (anomaly_score, patch_id, x, y).")
        label = "score"
        if "score_source" in names:
            stream, count, dtype = _open_npy(archive, "score_source")
            if count == 1 and dtype.kind == "S":
                raw = next(_iter_npy(stream, 1, dtype, 1))[0]  # SỬA (SEC-11): one row is read; say so
                text = raw.decode("ascii", "replace")
                label = text if _TOKEN_TEXT.fullmatch(text) else "score"
        streams = {key: _open_npy(archive, key) for key in ("anomaly_score", "patch_id", "x", "y")}
        rows = streams["anomaly_score"][1]
        if any(entry[1] != rows for entry in streams.values()):
            raise ValueError("Các khoá NPZ lệch số dòng.")
        if rows > MAX_SCORE_ROWS:
            raise ValueError("NPZ vượt giới hạn dòng xem trước.")
        if streams["patch_id"][2].kind not in "US" or streams["patch_id"][2].itemsize > 4096:
            raise ValueError("patch_id trong NPZ không hợp lệ.")
        wanted = {}
        if cache is not None and cache.table is not None:
            wanted = {pid: index for index, pid in enumerate(cache.table.ids) if pid}
        aligned: list[float | None] = [None] * (len(cache.table.ids) if cache is not None and cache.table is not None else 0)
        best_index = np.empty(0, dtype=np.int64)
        best_value = np.empty(0, dtype=np.float64)
        low, high = math.inf, -math.inf
        offset = 0
        # SỬA (SEC-11): a 0.5 MB file with S4096 ids made one read 256 MiB and the decode below 1 GiB per chunk.
        widest = max(entry[2].itemsize * (4 if entry[2].kind == "S" else 1) for entry in streams.values())
        chunk = max(1, min(65536, MAX_SCORE_CHUNK_BYTES // max(1, widest)))
        iterators = {key: _iter_npy(entry[0], rows, entry[2], chunk) for key, entry in streams.items()}
        picks: dict[int, tuple[str, float, float]] = {}
        wanted_keys = np.array(list(wanted)) if wanted else None
        for scores in iterators["anomaly_score"]:
            ids, xs, ys = next(iterators["patch_id"]), next(iterators["x"]), next(iterators["y"])
            values = np.where(np.isfinite(scores), scores.astype(np.float64), -np.inf)
            finite = values[np.isfinite(values)]
            if finite.size:
                low, high = min(low, float(finite.min())), max(high, float(finite.max()))
            part = np.argpartition(-values, k)[:k] if values.size > k else np.arange(values.size)
            candidate_index = np.concatenate([best_index, part + offset])
            candidate_value = np.concatenate([best_value, values[part]])
            keep = np.argsort(-candidate_value, kind="stable")[:k]
            best_index, best_value = candidate_index[keep], candidate_value[keep]
            if wanted_keys is not None:
                decoded = np.char.decode(ids, "utf-8", "replace") if ids.dtype.kind == "S" else ids
                for local in np.flatnonzero(np.isin(decoded, wanted_keys)).tolist():
                    target = wanted.get(str(decoded[local]))
                    if target is not None and math.isfinite(values[local]):
                        aligned[target] = float(values[local])
            # Top-k only tightens, so a final hit is in the top-k when its own chunk is read.
            for position in best_index:
                local = int(position) - offset
                if 0 <= local < values.size:
                    raw = ids[local]
                    picks[int(position)] = (raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw),
                                            float(xs[local]), float(ys[local]))
            offset += values.size
    calibrated = label.startswith("knn_ecdf")
    hits = []
    for position, value in zip(best_index.tolist(), best_value.tolist()):
        if not math.isfinite(value) or position not in picks:
            continue
        pid, x, y = picks[position]
        index = wanted.get(pid, -1) if wanted else -1
        image = None
        if index >= 0 and cache is not None and cache.table is not None:
            image, _, _ = _read_patch_image(_patch_file(cache.table.paths[index]))
        hits.append({"pid": pseudo(pid, "PATCH"), "x": int(x), "y": int(y), "score": value, "i": index, "img": image})
    result = {"rev": rev, "label": label, "rows": rows, "calibrated": calibrated,
              "min": low if math.isfinite(low) else 0.0, "max": high if math.isfinite(high) else 0.0,
              "items": hits, "error": None, "tok": cache.tok if cache else None}
    studio_scores = None
    if cache is not None and any(value is not None for value in aligned):
        present = [value for value in aligned if value is not None]
        studio_scores = {"label": label, "values": aligned, "calibrated": calibrated,
                         "min": min(present), "max": max(present), "matched": len(present)}
    return result, studio_scores
