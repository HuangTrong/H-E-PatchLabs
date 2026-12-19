"""# MỚI (INPUT-IMPORT, 2026-11-26): nạp input từ ngoài và xuất features .h5 cho PatchLab shell.

Bất biến:

* Đường dẫn thô chỉ ở phía Python. Hộp thoại native chạy trong process của launcher (pywebview ``js_api``
  ghi file handoff một lần ``data/gui/handoff/<token>.json``) hoặc trong một process tkinter riêng khi chạy
  bằng trình duyệt; trình duyệt chỉ nhận token mờ, pseudonym và số liệu.
* Quét = ``scripts/00c_import_inputs.py --dry-run --plan-out`` trong process riêng: chỉ đọc header, không copy.
* Nạp = lệnh catalog 00c (mỗi input một lệnh; gộp theo lô khi nhiều) → bản xem đã che → JobManager, tuần tự
  với các job pipeline (01 không bao giờ quét ``data/raw`` trong lúc đang copy).
* Xuất .h5 = copy stream trong một process riêng (``export_worker``) tới thư mục người dùng chọn: byte-identical,
  giữ tên file, không ghi đè, không ghi vào ``data/`` của pipeline, tiến độ qua JSON atomic.
* Không hàm nào ở đây đọc payload HDF5, giải mã ảnh hay đổi artifact/schema của pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

from src.gui.catalog import build_command, get_stage
from src.gui.patchlab import model
from src.gui.patchlab.commands import PreparedJob
from src.utils import input_import

ROOT = Path(__file__).resolve().parents[3]
HANDOFF_DIR = ROOT / "data" / "gui" / "handoff"
WORK_DIR = ROOT / "data" / "gui" / "intake"
PIPELINE_DATA = ROOT / "data"
HANDOFF_MAX_AGE_S = 900.0
HANDOFF_MAX_BYTES = 4 * 1024 * 1024
MAX_PATHS = 1000
SCAN_TIMEOUT_S = 900.0
DIALOG_TIMEOUT_S = 1800.0
COMMAND_CHAR_BUDGET = 24_000
MAX_IMPORT_COMMANDS = 100
MAX_EXPORT_ITEMS = 500
MAX_EXPORTS = 8
BUSY_STAGES = frozenset({"04_extract_features", "04b_extract_vlm_from_coords"})
ROUTE_LABELS = {"wsi": "WSI", "patch_small": "Patch nhỏ", "patch_large": "Patch lớn"}
ROUTE_ROOT_KEYS = {"wsi": "raw_dir", "patch_small": "prepped_small", "patch_large": "prepped_large"}
_TOKEN = re.compile(r"[0-9a-f]{32}")
_CODE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,47}")
_CLOUD_MARKERS = ("onedrive", "dropbox", "google drive", "googledrive", "my drive", "icloud drive", "iclouddrive",
                  "box", "box sync", "pcloud drive", "megasync")
_DIALOG_TYPES = [["WSI và ảnh", " ".join(f"*{ext}" for ext in sorted(input_import.IMPORTABLE_EXTENSIONS))],
                 ["Tất cả", "*.*"]]
_DIALOG_CODE = r"""
import json, sys
mode, title, types = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
out = {"ok": False, "paths": []}
try:
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    root.update()
    if mode == "files":
        chosen = filedialog.askopenfilenames(parent=root, title=title, filetypes=[tuple(item) for item in types])
        out["paths"] = [str(item) for item in chosen]
    else:
        chosen = filedialog.askdirectory(parent=root, title=title, mustexist=True)
        out["paths"] = [str(chosen)] if chosen else []
    root.destroy()
    out["ok"] = True
except Exception as exc:
    out["error"] = type(exc).__name__
sys.stdout.write(json.dumps(out))
"""

NOTE_TEXT = {
    "FORMAT_NOT_READ_BY_PIPELINE": "Chưa có stage nào đọc định dạng này (01 nhận .svs .ndpi .mrxs .tif/.tiff/.btf "
                                   ".qptiff .bif .vms .vmu). Chỉ copy để lưu; chưa chạy pipeline được.",
    "PYRAMID_TIFF": "TIFF nhiều tầng (pyramid) → luồng WSI 01→04.",
    "MULTICHANNEL_NOT_HE": "Nhiều kênh / không phải RGB 8-bit (ví dụ IF): luồng WSI hiển thị pseudo-color, 03b từ chối "
                           "mặc định. Đưa vào là quyết định khoa học.",
    "SINGLE_LEVEL_TIFF": "TIFF một tầng (không pyramid): luồng WSI dừng ở 02 với ảnh lớn; 03b --mode grid chạy được "
                         "(hoặc chuyển .btf RGB thành pyramid bằng 00b).",
    "MIXED_SIZES": "Có cả patch ≤ 224 px và lớn hơn: gợi ý Patch lớn; nên tách thành hai thư mục.",
    "SAMPLED_SIZES": "Kích thước đọc từ tối đa 64 file đầu (theo tên).",
    "FOLDER_WSI_NOT_TAKEN": "Thư mục có file WSI: không nạp theo thư mục, dùng “Chọn file” cho từng WSI.",
    "FOLDER_HAS_PYRAMID_TIFF": "Thư mục có TIFF dạng pyramid (giống WSI); 03b xử lý như ảnh thường hoặc bỏ qua.",
    "PROBE_FAILED": "Không đọc được header ({detail}); vẫn chọn route thủ công được.",
}
ERROR_TEXT = {
    "NOT_FOUND": "Không tìm thấy file/thư mục.",
    "LINK_OR_REPARSE": "Là symlink/junction: không nạp qua liên kết.",
    "NOT_REGULAR_FILE": "Không phải file thường.",
    "UNSUPPORTED_EXTENSION": "Định dạng không nạp được.",
    "INVALID_NAME": "Tên không dùng được làm tên thư mục (ký tự cấm, tên thiết bị, bắt đầu bằng “.” hoặc quá dài).",
    "DUPLICATE_NAME": "Trùng tên thư mục đích với một input khác trong lần nạp này.",
    "MISSING_MIRAX_DATA_FOLDER": "Thiếu thư mục dữ liệu MIRAX cùng tên (.dat/.ini) cạnh file .mrxs.",
    "MISSING_MIRAX_SLIDEDAT": "Thư mục dữ liệu MIRAX thiếu Slidedat.ini.",
    "MISSING_COMPANION": "Thiếu file đi kèm do index VMS/VMU khai báo.",
    "MISSING_COMPANIONS": "Index VMS/VMU không khai báo đủ file ảnh/map.",
    "MALFORMED_COMPANION_INDEX": "Index VMS/VMU không đọc được.",
    "COMPANION_OUTSIDE_ROOT": "Index VMS/VMU trỏ ra ngoài thư mục của nó.",
    "METADATA_LIMIT": "Index VMS/VMU quá lớn.",
    "NO_SUPPORTED_FILES": "Thư mục không có ảnh patch (.png .jpg .jpeg .tif .tiff .btf) hay DICOM.",
    "TOO_MANY_FILES": "Quá nhiều file (tối đa 100.000).",
    "PROBE_ABORTED": "Process quét dừng bất thường khi đọc input này.",
    "NOT_SCANNED": "Chưa quét được (process quét dừng trước input này).",
    # MỚI: codes 00c reports while copying (job time).
    "SOURCE_CHANGED": "File nguồn đổi trong lúc copy — chạy lại khi file đã ổn định.",
    "DEST_EXISTS": "Thư mục đích đã có với nội dung khác — không ghi đè.",
    "SLIDE_ID_COLLISION": "Trùng slide_id với một file WSI đang có ở root đích.",
    "INSUFFICIENT_SPACE": "Không đủ dung lượng trống ở ổ đích (giữ lại tối thiểu --min-free-gb).",
    "STAGING_ON_OTHER_VOLUME": "Thư mục tạm .import_staging không cùng ổ với thư mục đích.",
    "STAGING_NOT_PLAIN_FOLDER": "Thư mục tạm .import_staging là liên kết hoặc file.",
    "COPY_SIZE_MISMATCH": "Kích thước bản copy khác file nguồn.",
    "VERIFY_MISMATCH": "SHA-256 của bản copy khác file nguồn.",
    "ROUTE_NOT_ALLOWED": "Route này không đọc được loại input đó.",
    "ROUTE_UNDECIDED": "Chưa chọn route cho input này.",
    "FORMAT_NOT_READ_BY_PIPELINE": "Định dạng chưa có stage đọc (cần tick để chỉ copy lưu).",
    "PermissionError": "Không có quyền đọc/ghi (file đang bị chương trình khác giữ?).",
    "FileNotFoundError": "Không tìm thấy file/thư mục.",
    "OSError": "Lỗi hệ điều hành khi copy.",
}
DEST_TEXT = {
    "new": "tạo thư mục mới",
    "present": "đã có cùng file — bỏ qua, không copy lại",
    "DEST_EXISTS": "thư mục đích đã có với nội dung khác — không ghi đè",
    "SLIDE_ID_COLLISION": "trùng slide_id với file WSI đang nằm trực tiếp ở root — 01 sẽ từ chối cả hai",
    "DEST_IS_LINK": "thư mục đích là liên kết — không ghi qua liên kết",
    "ROOT_NOT_PLAIN_FOLDER": "root đích không phải thư mục thường",
    "INVALID_NAME": "tên không hợp lệ",
}


# --------------------------------------------------------------------------- helpers
def _code_text(code: str, table: Mapping[str, str]) -> dict[str, str]:
    head, _, detail = str(code).partition(":")
    head = head if _CODE.fullmatch(head) else "UNKNOWN"
    detail = detail if _CODE.fullmatch(detail or "-") else "?"
    text = table.get(head)
    if text is None:
        text = f"Mã {head}"
    return {"code": head, "text": text.replace("{detail}", detail or "?")}


def _no_window() -> dict[str, Any]:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"})
    return env


@lru_cache(maxsize=1)
def tk_available() -> bool:
    """A native dialog can be shown by a separate tkinter process of this interpreter."""
    return importlib.util.find_spec("tkinter") is not None


def _remove_work(path: Path) -> None:
    try:
        input_import._remove_tree(path)
    except OSError:
        pass


def _clean_path(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Đường dẫn không hợp lệ.")
    text = value.strip().strip('"').strip("'").strip()
    if not text or "\x00" in text or len(text) > 4096:
        raise ValueError("Đường dẫn không hợp lệ.")
    return text


def unique_paths(values: Sequence[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = _clean_path(value)
        key = os.path.normcase(os.path.abspath(text))
        if key not in seen:
            seen.add(key)
            out.append(text)
    if len(out) > MAX_PATHS:
        raise ValueError(f"Tối đa {MAX_PATHS} input mỗi lần quét — dùng CLI 00c với --sources-from cho lô lớn hơn.")
    return out


# --------------------------------------------------------------------------- dialogs (raw paths stay server-side)
def read_handoff(token: Any, *, directory: Path = HANDOFF_DIR) -> tuple[str, list[str]]:
    """Redeem a one-shot selection written by the desktop launcher (then delete it)."""
    if not isinstance(token, str) or not _TOKEN.fullmatch(token):
        raise ValueError("Mã lựa chọn từ hộp thoại không hợp lệ.")
    path = directory / f"{token}.json"
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise ValueError("Lựa chọn từ hộp thoại đã hết hạn — chọn lại.") from exc
    try:
        if input_import.is_reparse(info) or not stat.S_ISREG(info.st_mode) or info.st_size > HANDOFF_MAX_BYTES:
            raise ValueError("File lựa chọn từ hộp thoại không hợp lệ.")
        payload = json.loads(path.read_text(encoding="utf-8"))
    finally:
        try:
            path.unlink()
        except OSError:
            pass
    created = payload.get("created") if isinstance(payload, dict) else None
    mode = payload.get("mode") if isinstance(payload, dict) else None
    paths = payload.get("paths") if isinstance(payload, dict) else None
    if (payload.get("v") != 1 or mode not in {"files", "folder", "dest"} or not isinstance(paths, list)
            or not isinstance(created, (int, float)) or not 0 <= time.time() - float(created) <= HANDOFF_MAX_AGE_S):
        raise ValueError("Lựa chọn từ hộp thoại đã hết hạn hoặc sai định dạng — chọn lại.")
    return mode, [_clean_path(item) for item in paths]


def run_dialog(mode: str, title: str) -> list[str]:
    """Native dialog in a separate tkinter process (browser mode); returns [] when cancelled."""
    if mode not in {"files", "folder"}:
        raise ValueError("Loại hộp thoại không hỗ trợ.")
    if not tk_available():
        raise ValueError("Python của GUI không có tkinter để mở hộp thoại — dán đường dẫn thay thế.")
    command = [sys.executable, "-I", "-c", _DIALOG_CODE, mode, title, json.dumps(_DIALOG_TYPES, ensure_ascii=True)]
    try:
        completed = subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True,
                                   timeout=DIALOG_TIMEOUT_S, **_no_window())
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Hộp thoại mở quá lâu và đã bị đóng.") from exc
    try:
        payload = json.loads(completed.stdout[: 8 * 1024 * 1024].decode("utf-8") or "{}")
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("Không đọc được kết quả hộp thoại.") from exc
    if not payload.get("ok"):
        raise ValueError("Không mở được hộp thoại hệ thống (" + str(payload.get("error") or "lỗi")[:40]
                         + ") — dán đường dẫn thay thế.")
    return [_clean_path(item) for item in payload.get("paths") or []]


def selection(action: Mapping[str, Any], *, purpose: str) -> tuple[str, list[str]]:
    """(mode, raw paths) from a desktop handoff token, a server dialog, or paths the user typed."""
    if action.get("handoff"):
        return read_handoff(action.get("handoff"))
    dialog = action.get("dialog")
    if dialog in {"files", "folder"}:
        title = "Chọn input để nạp" if purpose == "import" else "Chọn thư mục lưu file .h5"
        return str(dialog), run_dialog(str(dialog), title)
    typed = action.get("paths")
    if isinstance(typed, list):
        return "paths", unique_paths(typed)
    raise ValueError("Chưa chọn file hay thư mục.")


# --------------------------------------------------------------------------- import scan (dry run of 00c)
@dataclass
class ImportScan:
    """Server-only result of one dry run (raw paths never leave this object)."""

    id: str
    units: list[dict[str, Any]]
    tokens: dict[str, int]
    roots: dict[str, dict[str, Any]]
    small_max: int
    shared: dict[str, str]
    created: float = field(default_factory=time.time)


def _roots_values(shared: Mapping[str, str]) -> dict[str, str]:
    return {route: shared[key] for route, key in ROUTE_ROOT_KEYS.items()}


def _read_partial(path: Path) -> tuple[list[dict[str, Any]], int | None]:
    records: dict[int, dict[str, Any]] = {}
    probing: int | None = None
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(item, dict) or not isinstance(item.get("index"), int):
                    continue
                if "record" in item and isinstance(item["record"], dict):
                    records[item["index"]] = item["record"]
                elif item.get("state") == "probing":
                    probing = item["index"]
    except OSError:
        return [], None
    aborted = probing if probing is not None and probing not in records else None
    return [records[key] for key in sorted(records)], aborted


def _failed_record(index: int, source: str, code: str) -> dict[str, Any]:
    return {"index": index, "source": source, "origin": "file", "name": "", "ext": "", "family": "unknown",
            "files": 0, "bytes": 0, "ignored": {}, "suggested": None, "allowed": [], "unsupported": False,
            "warnings": [], "errors": [code], "destinations": {}}


def scan(paths: Sequence[str], shared: Mapping[str, str], previous: ImportScan | None = None) -> ImportScan:
    """Run the 00c dry run in its own process (header-only probe) and keep the plan server-side."""
    combined = unique_paths([*(unit["source"] for unit in (previous.units if previous else [])), *paths])
    if not combined:
        raise ValueError("Chưa chọn input nào.")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    work = WORK_DIR / f"scan-{secrets.token_hex(8)}"
    work.mkdir()
    try:
        sources = work / "sources.txt"
        sources.write_text("\n".join(combined) + "\n", encoding="utf-8")
        plan_path = work / "plan.json"
        roots = _roots_values(shared)
        command = build_command("00c", {"sources_from": str(sources), "slides_root": roots["wsi"],
                                        "small_root": roots["patch_small"], "large_root": roots["patch_large"],
                                        "dry_run": True, "plan_out": str(plan_path)})
        try:
            completed = subprocess.run(command, cwd=ROOT, env=_child_env(), stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       timeout=SCAN_TIMEOUT_S, **_no_window())
            returncode = completed.returncode
        except subprocess.TimeoutExpired:
            returncode = None
        plan: dict[str, Any] | None = None
        if plan_path.is_file():
            try:
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                plan = None
        if plan is None:
            records, aborted = _read_partial(work / "plan.json.partial")
            if not records and aborted is None:
                reason = "quá thời gian" if returncode is None else f"mã thoát {returncode}"
                raise ValueError(f"Không quét được input ({reason}).")
            done = {record["index"] for record in records}
            for index, source in enumerate(combined):
                if index not in done:
                    records.append(_failed_record(index, source, "PROBE_ABORTED" if index == aborted else "NOT_SCANNED"))
            records.sort(key=lambda record: record["index"])
            roots_info = {route: {"path": str(input_import.absolute(value)), "exists": None,
                                  "free_bytes": input_import.free_bytes(input_import.absolute(value))}
                          for route, value in roots.items()}
            plan = {"version": input_import.PLAN_VERSION, "small_max_px": input_import.SMALL_MAX_PX,
                    "roots": roots_info, "units": records}
    finally:
        _remove_work(work)
    if plan.get("version") != input_import.PLAN_VERSION or not isinstance(plan.get("units"), list):
        raise ValueError("Kế hoạch nạp không đúng phiên bản.")
    units = [unit for unit in plan["units"] if isinstance(unit, dict) and isinstance(unit.get("source"), str)]
    tokens = {model.new_token(): index for index in range(len(units))}
    small_max = plan.get("small_max_px") if isinstance(plan.get("small_max_px"), int) else input_import.SMALL_MAX_PX
    return ImportScan(secrets.token_hex(8), units, tokens, dict(plan.get("roots") or {}), small_max, dict(shared))


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _pair_or_none(value: Any) -> list[int] | None:
    if isinstance(value, list) and len(value) == 2 and all(_int_or_none(item) is not None for item in value):
        return [int(item) for item in value]
    return None


def import_view(scan_state: ImportScan | None, rev: int) -> dict[str, Any] | None:
    """Sanitized scan for the shell: pseudonyms, numbers and fixed texts only."""
    if scan_state is None:
        return None
    allow = model.configured_names(_roots_values(scan_state.shared))
    units: list[dict[str, Any]] = []
    for token, index in scan_state.tokens.items():
        unit = scan_state.units[index]
        ext = str(unit.get("ext") or "")
        allowed = [route for route in unit.get("allowed") or [] if route in input_import.ROUTES]
        destinations = {}
        for route, value in (unit.get("destinations") or {}).items():
            if route not in input_import.ROUTES or not isinstance(value, dict):
                continue
            state = value.get("state") if value.get("state") in {"new", "present", "conflict"} else "conflict"
            code = value.get("code") if isinstance(value.get("code"), str) and _CODE.fullmatch(value["code"]) else None
            destinations[route] = {"state": state, "code": code, "text": DEST_TEXT.get(code or state, DEST_TEXT["DEST_EXISTS"])}
        units.append({
            "tok": token, "name": model.pseudo(unit["name"], "SLIDE") if unit.get("name") else "—",
            "origin": "folder" if unit.get("origin") == "folder" else "file",
            "ext": ext if re.fullmatch(r"\.[a-z0-9]{1,8}(?:\.[a-z0-9]{1,8})?", ext) else "",
            "family": unit.get("family") if unit.get("family") in {"wsi", "wsi_unsupported", "raster", "tiff", "patch_set", "dicom"} else "unknown",
            "files": _int_or_none(unit.get("files")) or 0, "bytes": _int_or_none(unit.get("bytes")) or 0,
            "w": _int_or_none(unit.get("width")), "h": _int_or_none(unit.get("height")),
            "levels": _int_or_none(unit.get("levels")), "channels": _int_or_none(unit.get("channels")),
            "bit_depth": _int_or_none(unit.get("bit_depth")), "probed": _int_or_none(unit.get("probed")) or 0,
            "dims_min": _pair_or_none(unit.get("dims_min")), "dims_max": _pair_or_none(unit.get("dims_max")),
            "suggested": unit.get("suggested") if unit.get("suggested") in input_import.ROUTES else None,
            "allowed": allowed, "unsupported": bool(unit.get("unsupported")),
            "warnings": [_code_text(code, NOTE_TEXT) for code in unit.get("warnings") or [] if isinstance(code, str)],
            "errors": [_code_text(code, ERROR_TEXT) for code in unit.get("errors") or [] if isinstance(code, str)],
            "dest": destinations,
            "ignored": {key: value for key, value in (unit.get("ignored") or {}).items()
                        if key in {"wsi", "other", "folders", "links", "hidden"} and _int_or_none(value)},
        })
    roots = {}
    for route in input_import.ROUTES:
        info = scan_state.roots.get(route) or {}
        path = Path(str(info.get("path") or input_import.absolute(_roots_values(scan_state.shared)[route])))
        roots[route] = {"label": model.display_dir_label(path, None, allow), "free": _int_or_none(info.get("free_bytes")),
                        "exists": bool(info.get("exists")), "need": sum(unit["bytes"] for unit in units if unit["suggested"] == route)}
    return {"rev": rev, "id": scan_state.id, "small_max": scan_state.small_max, "units": units, "roots": roots}


# --------------------------------------------------------------------------- import job (catalog 00c commands)
def _pack(sources: list[str], base: Mapping[str, Any], per_command: int) -> list[tuple[str, ...]]:
    """Greedy packing under the JobManager argument budget; one input per command when few."""
    commands: list[tuple[str, ...]] = []
    chunk: list[str] = []
    for source in sources:
        trial = [*chunk, source]
        if chunk and (len(trial) > per_command or sum(len(token) + 3 for token in build_command("00c", {**base, "source": trial})) > COMMAND_CHAR_BUDGET):
            commands.append(tuple(build_command("00c", {**base, "source": chunk})))
            chunk = [source]
        else:
            chunk = trial
    if chunk:
        commands.append(tuple(build_command("00c", {**base, "source": chunk})))
    return commands


def build_import(scan_state: ImportScan, choices: Any, shared: Mapping[str, str],
                 verify: bool, *, run_dir: str | None = None) -> tuple[PreparedJob, dict[str, Any]]:
    """Validated 00c commands (explicit route per input) plus the Runs preset for the UI.

    ``run_dir`` (ledger/records of 00c) defaults to the CLI default; tests point it elsewhere.
    """
    if not isinstance(choices, list) or not choices:
        raise ValueError("Chưa chọn input nào để nạp.")
    picked: dict[str, list[tuple[str, bool]]] = {route: [] for route in input_import.ROUTES}
    for choice in choices:
        if not isinstance(choice, Mapping):
            raise ValueError("Lựa chọn input không hợp lệ.")
        index = scan_state.tokens.get(str(choice.get("tok") or ""))
        if index is None:
            raise ValueError("Danh sách input đã hết hạn — quét lại.")
        unit = scan_state.units[index]
        route = choice.get("route")
        label = model.pseudo(unit["name"], "SLIDE") if unit.get("name") else "input"
        if unit.get("errors"):
            raise ValueError(f"{label}: {_code_text(unit['errors'][0], ERROR_TEXT)['text']}")
        if route not in (unit.get("allowed") or []):
            raise ValueError(f"{label}: chưa chọn route hợp lệ.")
        destination = (unit.get("destinations") or {}).get(route) or {}
        if destination.get("state") == "conflict":
            raise ValueError(f"{label}: {DEST_TEXT.get(destination.get('code') or '', DEST_TEXT['DEST_EXISTS'])}.")
        picked[route].append((unit["source"], bool(unit.get("unsupported"))))
    total = sum(len(items) for items in picked.values())
    per_command = max(1, math.ceil(total / MAX_IMPORT_COMMANDS))
    roots = _roots_values(shared)
    commands: list[tuple[str, ...]] = []
    notes: list[str] = []
    allow = model.configured_names(roots)
    for route, items in picked.items():
        if not items:
            continue
        base: dict[str, Any] = {"route": route, "slides_root": roots["wsi"], "small_root": roots["patch_small"],
                                "large_root": roots["patch_large"]}
        if verify:
            base["verify"] = True
        if run_dir:
            base["run_dir"] = run_dir
        if any(unsupported for _, unsupported in items):
            base["allow_unsupported"] = True
        commands.extend(_pack([source for source, _ in items], base, per_command))
        root_label = model.display_dir_label(input_import.absolute(roots[route]), None, allow)
        notes.append(f"{len(items)} input → {ROUTE_LABELS[route]}: {root_label}/<tên input>/")
    if len(commands) > MAX_IMPORT_COMMANDS + len(input_import.ROUTES):
        raise ValueError("Quá nhiều lệnh cho một job — chia nhỏ lần nạp.")
    notes.append("File gốc chỉ được đọc: copy stream qua .import_staging rồi đổi tên thư mục một lần; "
                 "thư mục đích đã có với nội dung khác sẽ bị từ chối, không ghi đè.")
    counts = {route: len(items) for route, items in picked.items() if items}
    primary = max(counts, key=lambda route: (counts[route], {"wsi": 2, "patch_large": 1, "patch_small": 0}[route]))
    preset = {"primary": primary, "routes": counts, "roots": dict(roots), "small_max": scan_state.small_max}
    title = get_stage("00c").title
    return PreparedJob(tuple(commands), tuple("00c" for _ in commands), title, tuple(notes)), preset


# --------------------------------------------------------------------------- import job outcome (MỚI)
def _run_dir() -> Path:
    option = next((item for item in get_stage("00c").options if item.dest == "run_dir"), None)
    value = option.default if option is not None and isinstance(option.default, str) else "data/reports/import_inputs"
    return input_import.absolute(value)


def import_failures(since: float, *, run_dir: Path | None = None, limit_bytes: int = 256 * 1024) -> list[dict[str, str]]:
    """Failed 00c records written at or after ``since`` (epoch seconds): alias + fixed code + text only.

    Reads at most the last ``limit_bytes`` of ``imports.jsonl``; records carry pseudonyms, never paths.
    """
    path = (run_dir or _run_dir()) / "imports.jsonl"
    try:
        info = os.lstat(path)
        if input_import.is_reparse(info) or not stat.S_ISREG(info.st_mode):
            return []
        with path.open("rb") as handle:
            handle.seek(max(0, info.st_size - limit_bytes))
            lines = handle.read().decode("utf-8", errors="replace").splitlines()[1 if info.st_size > limit_bytes else 0:]
    except OSError:
        return []
    out: list[dict[str, str]] = []
    for line in lines:
        try:
            record = json.loads(line)
            when = datetime.fromisoformat(str(record.get("time"))).timestamp()
        except (ValueError, TypeError):
            continue
        status = str(record.get("status") or "")
        alias = str(record.get("alias") or "")
        if when + 1 < since or not status.startswith("failed:") or not re.fullmatch(r"SLIDE-[0-9a-f]{10}|SLIDE-INVALID", alias):
            continue
        text = _code_text(status.split(":", 1)[1], ERROR_TEXT)
        out.append({"alias": alias, "code": text["code"], "text": text["text"]})
    return out[-50:]


def staging_dirs(shared: Mapping[str, str]) -> set[Path]:
    return {input_import.absolute(value).parent / input_import.STAGING_DIR_NAME for value in _roots_values(shared).values()}


def cleanup_staging(shared: Mapping[str, str]) -> tuple[int, int]:
    """Remove copies left by stopped imports (dead owner, exact 00c pattern); (folders, bytes)."""
    removed = freed = 0
    for folder in staging_dirs(shared):
        count, size = input_import.cleanup_dead_staging(folder)
        removed, freed = removed + count, freed + size
    return removed, freed


# --------------------------------------------------------------------------- features .h5 export
@dataclass
class ExportJob:
    """One copy process (several files in a row) and its progress file."""

    id: str
    proc: Any
    work: Path
    label: str
    dest_label: str
    count: int
    total: int
    cloud: bool
    targets: tuple[str, ...]
    started: float = field(default_factory=time.time)
    state: str = "running"
    done: int = 0
    outcomes: list[str] = field(default_factory=list)
    finished: float | None = None
    announced: bool = False


def cloud_synced(path: Path) -> bool:
    """Heuristic: destination inside a folder that a cloud client synchronizes."""
    lowered = os.path.normcase(str(path)).lower()
    for variable in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        value = os.environ.get(variable)
        if value and lowered.startswith(os.path.normcase(value).lower()):
            return True
    names = [part.lower() for part in path.parts]
    return any(name == marker or name.startswith((marker + " ", marker + "-")) for name in names for marker in _CLOUD_MARKERS)


def _inside_pipeline_data(path: Path) -> bool:
    """# MỚI (QA/SEC 2026-11-28, SEC-04): data/ (or a folder under it) by file identity, not by spelling.

    ``\\\\?\\X:\\…``, an admin share ``\\\\localhost\\X$\\…`` or an 8.3 short name name the same directory
    with a different string, so the realpath prefix test alone let them through. Any ancestor with the
    (st_dev, st_ino) of data/ means the destination is inside it. Without a file index: string test only.
    """
    try:
        data = os.stat(PIPELINE_DATA)
    except OSError:
        return False
    if not data.st_ino:
        return False
    current = Path(os.path.realpath(path))
    for candidate in (current, *current.parents):
        try:
            info = os.stat(candidate)
        except OSError:
            continue
        if (info.st_dev, info.st_ino) == (data.st_dev, data.st_ino):
            return True
    return False


def check_destination(value: str) -> Path:
    """Existing plain folder outside the pipeline's data/ tree (artifacts are never overwritten)."""
    path = input_import.absolute(_clean_path(value))
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise ValueError("Thư mục đích không tồn tại.") from exc
    if input_import.is_reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError("Đích phải là một thư mục thường (không phải file hay liên kết).")
    resolved = os.path.normcase(os.path.realpath(path))
    data = os.path.normcase(os.path.realpath(PIPELINE_DATA))
    if resolved == data or resolved.startswith(data + os.sep) or _inside_pipeline_data(path):  # SỬA (SEC-04)
        raise ValueError("Không lưu vào thư mục data/ của pipeline — chọn thư mục khác để tránh ghi đè artifact.")
    return path


def start_export(sources: Sequence[Path], destination: Path, label: str, allow: set[str]) -> ExportJob:
    """Spawn one export worker; existing files at the destination are reported, never replaced."""
    if not sources:
        raise ValueError("Không có file .h5 nào để xuất.")
    if len(sources) > MAX_EXPORT_ITEMS:
        raise ValueError(f"Tối đa {MAX_EXPORT_ITEMS} file mỗi lần xuất.")
    total = 0
    items = []
    for source in sources:
        info = os.lstat(source)
        if input_import.is_reparse(info) or not stat.S_ISREG(info.st_mode):
            raise ValueError("File .h5 nguồn không còn là file thường.")
        total += int(info.st_size)
        items.append({"src": str(source), "dst": str(destination / source.name)})
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    identifier = secrets.token_hex(8)
    work = WORK_DIR / f"export-{identifier}"
    work.mkdir()
    request = {"version": 1, "items": items, "progress": str(work / "progress.json")}
    input_import.write_json_atomic(work / "request.json", request)
    proc = subprocess.Popen([sys.executable, "-B", "-m", "src.gui.patchlab.export_worker", str(work / "request.json")],
                            cwd=ROOT, env=_child_env(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, **_no_window())
    return ExportJob(identifier, proc, work, label, model.display_dir_label(destination, None, allow), len(items), total,
                     cloud_synced(destination), tuple(item["dst"] for item in items))


def _read_progress(path: Path) -> dict[str, Any] | None:
    try:
        if os.lstat(path).st_size > 1024 * 1024:
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) and payload.get("version") == 1 else None


def poll_export(job: ExportJob) -> bool:
    """Refresh progress; True exactly once, when the job has just finished."""
    if job.state != "running":
        return False
    exited = job.proc.poll() is not None  # SỬA: decide exit first, then read the progress the worker left
    progress = _read_progress(job.work / "progress.json")
    if progress:
        job.done = _int_or_none(progress.get("done")) or job.done
        job.total = _int_or_none(progress.get("total")) or job.total
        job.outcomes = [str(item)[:48] for item in progress.get("outcomes") or []][: job.count]
    if not exited:
        return False
    # The worker's exit code is authoritative (0 = every file copied or already present); the progress
    # file is advisory and only supplies the counts.
    job.state = "done" if job.proc.returncode == 0 else "failed"
    job.finished = time.time()
    _remove_work(job.work)
    return True


def cancel_export(job: ExportJob) -> None:
    """Stop the worker and remove only its own hidden temporary files."""
    if job.state != "running":
        return
    job.proc.terminate()
    try:
        job.proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        job.proc.kill()
        job.proc.wait(timeout=5)
    for target in job.targets:
        part = Path(target).with_name(f".{Path(target).name}.{job.proc.pid}.part")
        try:
            if part.is_file() and not part.is_symlink():
                part.unlink()
        except OSError:
            pass
    job.state, job.finished = "cancelled", time.time()
    _remove_work(job.work)


def export_view(jobs: Sequence[ExportJob]) -> list[dict[str, Any]]:
    out = []
    for job in jobs[-MAX_EXPORTS:]:
        copied = sum(1 for item in job.outcomes if item == "copied")
        existing = sum(1 for item in job.outcomes if item == "exists")
        failed = sum(1 for item in job.outcomes if item.startswith("failed"))
        out.append({"id": job.id, "label": job.label, "dest": job.dest_label, "state": job.state, "done": job.done,
                    "total": job.total, "count": job.count, "copied": copied, "exists": existing, "failed": failed,
                    "cloud": job.cloud, "elapsed": round((job.finished or time.time()) - job.started, 1)})
    return out


def busy_with_features(snapshots: Sequence[Mapping[str, Any]]) -> bool:
    """A running 04/04b job may atomically replace .h5 files: exporting then could block its os.replace."""
    return any(str(job.get("state") or "").upper() == "RUNNING" and job.get("current_stage") in BUSY_STAGES
               for job in snapshots)
