"""# MỚI: catalog-driven command preparation for the PatchLab shell.

Mọi lệnh vẫn được tạo bằng ``src.gui.catalog.build_command`` từ parser thật của
script. Module này chỉ (1) mô tả catalog cho giao diện, (2) liên kết đường dẫn
giữa các stage giống workflow cũ (manifest đầu ra của bước trước là đầu vào của
bước sau) và (3) che đường dẫn/định danh trong bản xem lệnh. Không chạy lệnh,
không import engine khoa học, không đổi default hay schema của CLI.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

from src.gui.catalog import OptionSpec, StageSpec, build_command, get_stages
from src.gui.cohort import ManifestRow
from src.utils.privacy import get_salt, pseudonymize

ROOT = Path(__file__).resolve().parents[3]

# SỬA: moved from app.py so the dispatcher and app share one definition.
CORE_OPTIONS = frozenset(
    {
        "raw_dir", "input_dir", "manifest", "output", "patch_dir", "mask_dir",
        "feature_dir", "output_dir", "wsi_dir", "features", "bank", "operation",
        "mode", "backbone", "model_id", "device", "batch_size", "num_workers",
        "engine", "config", "registry", "source", "job_key", "target", "build_dir",
    }
)
LABELS = {
    "raw_dir": "Thư mục WSI", "input_dir": "Thư mục patches đầu vào",
    "manifest": "Manifest đầu vào", "output": "File đầu ra",
    "patch_dir": "Thư mục patches", "mask_dir": "Thư mục tissue masks",
    "feature_dir": "Thư mục features", "output_dir": "Thư mục đầu ra",
    "wsi_dir": "Thư mục WSI nguồn", "features": "Features đầu vào",
    "bank": "Normal bank", "operation": "Thao tác bank", "mode": "Chế độ ingest",
    "backbone": "Encoder", "model_id": "Model / checkpoint",
    "device": "Thiết bị tính toán", "batch_size": "Batch size",
    "num_workers": "Workers", "engine": "Engine", "config": "File YAML cấu hình",
    "registry": "Registry SQLite", "source": "Nguồn đầu vào (mỗi dòng một nguồn)",
    "overwrite": "Ghi đè output đã có", "fp16": "FP16",
    "ram_budget_gb": "RAM của stage (GB)", "vram_budget_gb": "VRAM của stage (GB)",
    "job_timeout_seconds": "Timeout của từng slide/job (giây)",
    "target": "C++ target", "build_dir": "Thư mục build",
    "spatial_pruning": "Spatial pruning", "slide_limit": "Giới hạn số slide",
    "limit": "Giới hạn số slide", "clinical": "Metadata lâm sàng (CSV)",
    "cohort": "Cohort", "embedding_space": "Không gian embedding",
    "pin_memory": "Pin memory", "persistent_workers": "Giữ DataLoader workers",
    "thumb_max_size": "Cạnh dài thumbnail (px)", "quadtree_leaf_cells": "QuadTree leaf cells",
    "patch_id_mode": "Kiểu patch_id", "legacy_mask_policy": "Chính sách mask cũ",
    "validate_cache": "Kiểm tra JPEG cache", "partial_manifest_dir": "Partial manifests theo slide",
    "recursive": "Duyệt thư mục con", "size": "Kích thước patch", "tissue_ratio_threshold": "Ngưỡng tissue_ratio",
    "source_qc": "Source QC", "channel_policy": "Chính sách kênh", "tiff_page_policy": "Chính sách page TIFF",
    "patch_map": "Patch map (CSV patch cha)", "coordinate_space": "Không gian toạ độ",
    "bank_size": "Kích thước bank", "topk": "Top-k", "profile": "Profile tìm kiếm",
    "seed": "Seed", "caller": "Caller", "reference_size": "Reference size",
    # MỚI (INPUT-IMPORT): 00c options.
    "sources_from": "File danh sách nguồn", "route": "Route đích", "slides_root": "Root WSI đích",
    "small_root": "Root patch nhỏ", "large_root": "Root patch lớn", "small_max_px": "Ngưỡng patch nhỏ (px)",
    "allow_unsupported": "Copy cả định dạng chưa có stage đọc", "verify": "Kiểm tra SHA-256 sau khi copy",
    "min_free_gb": "Dung lượng trống tối thiểu (GB)", "dry_run": "Chỉ lập kế hoạch", "plan_out": "File kế hoạch JSON",
    "run_dir": "Thư mục ledger",
}

# GUI-owned scratch manifests for queue runs; never the cohort's own manifest.
QUEUE_MANIFEST = "data/manifests/gui_queue_slides.csv"
QUEUE_PATCHES = "data/manifests/gui_queue_patches.csv"
SHARED_LABELS = {
    "raw_dir": "Thư mục WSI (--raw-dir)", "slide_manifest": "Slide manifest",
    "mask_dir": "Thư mục mask", "partial_dir": "Partial manifests theo slide",
    "patch_dir": "Thư mục patch", "patch_manifest": "Patch manifest",
    "feature_dir": "Thư mục feature", "prepped_input": "Thư mục patch đầu vào (03b)",
    "queue_manifest": "Manifest hàng đợi (GUI)", "queue_patches": "Patch manifest hàng đợi (GUI)",
    "prepped_small": "Root patch nhỏ ≤ 224 px (00c → 03b)", "prepped_large": "Root patch lớn > 224 px (00c → 03b)",  # MỚI
}
MAX_QUEUE = 200


def _option(stage_id: str, dest: str) -> OptionSpec | None:
    for stage in get_stages():
        if stage.id == stage_id:
            return next((option for option in stage.options if option.dest == dest), None)
    return None


def _default(stage_id: str, dest: str, fallback: str) -> str:
    option = _option(stage_id, dest)
    value = option.default if option is not None else None
    return value if isinstance(value, str) and value else fallback


@lru_cache(maxsize=1)
def shared_defaults() -> dict[str, str]:
    """Shared path defaults, read from the CLI parsers (single source of truth)."""
    return {
        "raw_dir": _default("01", "raw_dir", "data/raw/slides"),
        "slide_manifest": _default("01", "output", "data/manifests/slides.csv"),
        "mask_dir": _default("02", "mask_dir", "data/masks"),
        "partial_dir": _default("03", "partial_manifest_dir", "data/manifests/patches_by_slide"),
        "patch_dir": _default("03", "patch_dir", "data/patches"),
        "patch_manifest": _default("03", "output", "data/manifests/patches.csv"),
        "feature_dir": _default("04", "feature_dir", "data/features"),
        "prepped_input": "",
        "queue_manifest": QUEUE_MANIFEST,
        "queue_patches": QUEUE_PATCHES,
        # MỚI (INPUT-IMPORT): import roots, from the 00c parser defaults; WSI imports use raw_dir (01 --raw-dir).
        "prepped_small": _default("00c", "small_root", "data/raw/prepped_patches_small"),
        "prepped_large": _default("00c", "large_root", "data/raw/prepped_patches_large"),
    }


def merged_shared(values: Mapping[str, Any] | None) -> dict[str, str]:
    """Client values over defaults; only known keys, stripped strings."""
    merged = dict(shared_defaults())
    for key, value in (values or {}).items():
        if key in merged and isinstance(value, str) and value.strip():
            if "\x00" in value or len(value) > 4096:
                raise ValueError("Đường dẫn dùng chung không hợp lệ.")
            merged[key] = value.strip()
    return merged


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return str(value)
    return value


@lru_cache(maxsize=1)
def catalog_payload() -> dict[str, Any]:
    """Every public option of every catalog stage, with parser defaults/help."""
    stages: list[dict[str, Any]] = []
    for stage in get_stages():
        options = [{
            "dest": option.dest, "flags": list(option.flags), "kind": option.kind,
            "default": _jsonable(option.default),
            "choices": [_jsonable(choice) for choice in option.choices] if option.choices is not None else None,
            "required": option.required, "help": option.help, "positional": option.positional,
            "label": LABELS.get(option.dest, option.dest.replace("_", " ")),
            "prominent": option.required or option.dest in CORE_OPTIONS,
        } for option in stage.options]
        stages.append({"id": stage.id, "title": stage.title, "script": stage.script.name,
                       "desc": stage.description, "options": options,
                       "has_config": any(option.dest == "config" for option in stage.options)})
    digest = hashlib.sha256(json.dumps(stages, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return {"rev": digest, "stages": stages}


def _coerce(option: OptionSpec, value: Any) -> Any:
    """Normalize JSON input to the semantic values ``build_command`` validates."""
    if isinstance(value, str) and value == "" and option.kind not in {"repeat", "multi_choice"}:
        return None
    if option.kind == "int" and isinstance(value, float) and value.is_integer():
        return int(value)
    if option.kind in {"repeat", "multi_choice"}:
        if value is None:
            return None
        if isinstance(value, str):
            value = [line.strip() for line in value.splitlines() if line.strip()]
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{option.dest}: danh sách giá trị không hợp lệ")
        return [item for item in value if item not in (None, "")]
    return value


def form_values(stage: StageSpec, user: Mapping[str, Any] | None, *, force: bool = False) -> dict[str, Any]:
    """Same rule as the previous Streamlit forms: pass changed or required options.

    With ``force`` every option value is passed (overrides YAML defaults for
    stages with ``--config``). Unknown keys are rejected by ``build_command``.
    """
    user = dict(user or {})
    known = {option.dest: option for option in stage.options}
    unknown = set(user) - set(known)
    if unknown:
        raise ValueError("Unknown or private CLI arguments")
    values: dict[str, Any] = {}
    for dest, option in known.items():
        value = _coerce(option, user[dest]) if dest in user else option.default
        if force or option.required or value != option.default:
            values[dest] = value
    return values


@dataclass(frozen=True)
class PreparedJob:
    """A validated command list plus display-only notes."""

    commands: tuple[tuple[str, ...], ...]
    steps: tuple[str, ...]
    label: str
    notes: tuple[str, ...]


def _same_file(left: str, right: str | None) -> bool:
    if not right:
        return False
    def norm(value: str) -> Path:
        path = Path(value).expanduser()
        return (path if path.is_absolute() else ROOT / path).absolute()
    try:
        return norm(left) == norm(right)
    except (OSError, ValueError):
        return False


def build_job(request: Mapping[str, Any], *, rows_by_token: Mapping[str, ManifestRow],
              cohort_manifest: str | None = None) -> PreparedJob:
    """Validate a UI request and build argv lists in catalog order.

    Linking mirrors the legacy workflow: 01 --output → 02/03 --manifest;
    03/03b --output → 04 --manifest. A non-empty slide queue is passed to 01
    through the existing repeatable ``--source`` option and written to a
    GUI-owned queue manifest, so the cohort manifest is never overwritten.
    """
    wanted = request.get("stages")
    if not isinstance(wanted, (list, tuple)) or not wanted or not all(isinstance(item, str) for item in wanted):
        raise ValueError("Chưa chọn stage.")
    stages = [stage for stage in get_stages() if stage.id in set(wanted)]
    if len(stages) != len(set(wanted)):
        raise ValueError("Unknown or unavailable stage")
    ids = [stage.id for stage in stages]
    if "03" in ids and "03b" in ids:
        raise ValueError("Chọn một luồng: 03 (WSI) hoặc 03b (patch có sẵn), không cả hai.")
    standalone = bool(request.get("standalone"))
    shared = merged_shared(request.get("shared") if isinstance(request.get("shared"), Mapping) else None)
    values_in = request.get("values") if isinstance(request.get("values"), Mapping) else {}
    force_in = request.get("force") if isinstance(request.get("force"), Mapping) else {}
    queue = [] if standalone else list(request.get("queue") or [])
    if not all(isinstance(token, str) for token in queue):
        raise ValueError("Hàng đợi không hợp lệ.")
    notes: list[str] = []
    sources: list[str] = []
    use_queue = bool(queue) and "01" in ids
    if queue and not use_queue and any(item in ids for item in ("02", "03")):
        raise ValueError("Hàng đợi slide cần stage 01 (--source) để lập manifest con. "
                         "Bật 01 hoặc bỏ hàng đợi để chạy toàn bộ manifest.")
    if use_queue:
        if len(queue) > MAX_QUEUE:
            raise ValueError(f"Hàng đợi tối đa {MAX_QUEUE} slide mỗi job.")
        for token in queue:
            row = rows_by_token.get(token)
            if row is None:
                raise ValueError("Hàng đợi có slide không còn trong manifest đã tải.")
            if not row.source_path:
                raise ValueError("Mỗi slide trong hàng đợi cần đường dẫn nguồn trong manifest.")
            sources.append(row.source_path)
        if _same_file(shared["queue_manifest"], cohort_manifest) or _same_file(shared["queue_manifest"], shared["slide_manifest"]):
            raise ValueError("Manifest hàng đợi phải khác manifest cohort để không ghi đè cohort.")
        notes.append(f"Hàng đợi {len(sources)} slide → 01 --source (đường dẫn đã che). Manifest hàng đợi do GUI quản lý "
                     "nên 01 chạy với --overwrite; manifest cohort không bị ghi.")
    slide_manifest = shared["queue_manifest"] if use_queue else shared["slide_manifest"]
    patch_manifest = shared["queue_patches"] if use_queue and "03" in ids else shared["patch_manifest"]
    links: dict[str, dict[str, Any]] = {
        # MỚI (INPUT-IMPORT): 00c writes where 01 (--raw-dir) and the import roots of the GUI point.
        "00c": {"slides_root": shared["raw_dir"], "small_root": shared["prepped_small"], "large_root": shared["prepped_large"]},
        "01": ({"source": sources, "output": shared["queue_manifest"], "overwrite": True} if use_queue
               else {"raw_dir": shared["raw_dir"], "output": shared["slide_manifest"]}),
        "02": {"manifest": slide_manifest, "mask_dir": shared["mask_dir"]},
        "03": {"manifest": slide_manifest, "mask_dir": shared["mask_dir"], "patch_dir": shared["patch_dir"],
               "output": patch_manifest, "partial_manifest_dir": shared["partial_dir"]},
        "03b": {"input_dir": shared["prepped_input"], "patch_dir": shared["patch_dir"], "output": shared["patch_manifest"]},
        "04": {"manifest": patch_manifest, "feature_dir": shared["feature_dir"]},
    }
    commands: list[tuple[str, ...]] = []
    for stage in stages:
        user = values_in.get(stage.id) if isinstance(values_in.get(stage.id), Mapping) else {}
        values = form_values(stage, user, force=bool(force_in.get(stage.id)))
        if not standalone and stage.id in links:
            linked = links[stage.id]
            if stage.id == "03b" and not str(linked.get("input_dir") or "").strip():
                raise ValueError("Cần thư mục patch đầu vào cho 03b (Đường dẫn dùng chung).")
            if use_queue and stage.id == "01":
                values.pop("raw_dir", None)
            values.update({key: value for key, value in linked.items() if value not in (None, "")})
        commands.append(tuple(build_command(stage.id, values)))
    label = "Pipeline" if len(stages) > 1 else stages[0].title
    if "03b" in ids and str((values_in.get("03b") or {}).get("mode") or "") == "resize":
        notes.append("03b --mode resize tạo toạ độ synthetic; 04b cần --patch-map cho các patch này.")
    return PreparedJob(tuple(commands), tuple(ids), label, tuple(notes))


def safe_command(command: Sequence[str]) -> str:
    """Display only fixed CLI choices/defaults, numeric values and argv structure.

    # SỬA: moved unchanged from app.py. Paths become ``[PATH]``; any other free
    text becomes a keyed pseudonym. The job itself receives the exact values.
    """
    tokens = list(command)
    if tokens:
        tokens[0] = Path(tokens[0]).name
    script_index = 2 if len(tokens) > 2 and tokens[1] == "-B" else 1
    stage = next((item for item in get_stages() if len(command) > script_index and str(item.script) == command[script_index]), None)
    if len(tokens) > script_index:
        try:
            tokens[script_index] = str(Path(tokens[script_index]).relative_to(ROOT))
        except ValueError:
            tokens[script_index] = Path(tokens[script_index]).name
    options = {flag: option for option in (stage.options if stage else ()) for flag in option.flags}
    positional = next((option for option in (stage.options if stage else ()) if option.positional), None)
    active_option: OptionSpec | None = positional
    salt = get_salt(ROOT)
    path_dests = {"manifest", "output", "features", "bank", "registry", "source", "clinical", "config", "spatial_config",
                  "sources_from", "plan_out", "slides_root", "small_root", "large_root"}  # SỬA (INPUT-IMPORT): + 00c paths
    known_paths = {value for value in shared_defaults().values() if value}  # MỚI: CLI/GUI default paths only
    for index in range(script_index + 1, len(tokens)):
        token = command[index]
        if token in options:
            active_option = options[token]
            continue
        # MỚI (QA/SEC 2026-11-28, U-01): build_command attaches a value that starts with "-" (--flag=value);
        # show the flag and mask the attached value by the same rules as a separate value token.
        flag, attached, value = token.partition("=")
        prefix = ""
        if attached and flag in options:
            active_option, prefix, token = options[flag], f"{flag}=", value
        allowed = active_option is not None and (
            active_option.kind in {"int", "float"}
            or token in tuple(str(value) for value in (active_option.choices or ()))
            or (active_option.default is not None and token == str(active_option.default))
            or (active_option.dest != "source" and token in known_paths)
        )
        if allowed:
            tokens[index] = prefix + token  # SỬA (U-01): + prefix (empty for a separate value token)
        elif active_option is not None and (active_option.dest in path_dests or active_option.dest.endswith(("_dir", "_path", "_map"))):
            tokens[index] = prefix + "[PATH]"
        else:
            tokens[index] = prefix + pseudonymize(token, salt=salt, prefix="ARG")
    return subprocess.list2cmdline(tokens)
