"""# MỚI (INPUT-IMPORT, 2026-11-26): copy file features .h5 tới thư mục người dùng chọn — một process mỗi lần xuất.

Bất biến:

* Byte-identical: cùng hàm copy stream của ``src.utils.input_import`` (chunk 8 MiB, fsync, so kích thước, nguồn
  không được đổi trong lúc copy). Không đọc dataset HDF5 nào; không sửa file nguồn.
* Không bao giờ ghi đè: đích đã có thì ghi nhận ``exists``; file tạm ẩn ``.<tên>.<pid>.part`` nằm cùng thư mục
  đích rồi đổi tên một lần (Windows ``os.rename`` / POSIX ``os.link`` đều thất bại khi đích đã tồn tại).
* Tiến độ ghi atomic vào ``progress.json`` (chỉ số liệu và mã kết quả, không có đường dẫn).

    python -m src.gui.patchlab.export_worker <request.json>
"""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.input_import import ImportFailed, Member, copy_member, is_link, write_json_atomic  # noqa: E402

PROGRESS_SECONDS = 0.5
FINAL_WRITE_ATTEMPTS = 40


def _progress(path: Path, state: dict[str, Any], *, final: bool = False) -> None:
    """Advisory progress file. On Windows the GUI may hold it open for a read while we replace it
    (PermissionError): an intermediate write is then skipped, the final one retried; the copy itself
    never fails because of progress reporting, and the exit code stays the authoritative result."""
    for attempt in range(FINAL_WRITE_ATTEMPTS if final else 1):
        try:
            write_json_atomic(path, state)
            return
        except OSError:
            for leftover in path.parent.glob(f"{path.name}.{os.getpid()}.*.tmp"):
                try:
                    leftover.unlink()
                except OSError:
                    pass
            if final:
                time.sleep(min(0.25, 0.02 * (attempt + 1)))


def _publish(part: Path, target: Path) -> None:
    """Rename without replacing an existing target."""
    if os.name == "nt":
        os.rename(part, target)
    else:
        os.link(part, target)
        os.unlink(part)


def run(request: dict[str, Any]) -> int:
    items = request.get("items")
    progress_path = Path(str(request.get("progress") or ""))
    if request.get("version") != 1 or not isinstance(items, list) or not progress_path.name:
        return 2
    sizes: list[int] = []
    for item in items:
        try:
            sizes.append(int(os.lstat(str(item["src"])).st_size))
        except (OSError, KeyError, TypeError):
            sizes.append(0)
    state: dict[str, Any] = {"version": 1, "state": "running", "done": 0, "total": sum(sizes), "index": 0,
                             "count": len(items), "outcomes": []}
    _progress(progress_path, state)
    last = time.monotonic()

    def tick(count: int) -> None:
        nonlocal last
        state["done"] += count
        if time.monotonic() - last >= PROGRESS_SECONDS:
            last = time.monotonic()
            _progress(progress_path, state)

    for index, item in enumerate(items):
        state["index"] = index
        before = state["done"]
        try:
            source, target = Path(str(item["src"])), Path(str(item["dst"]))
            if os.path.lexists(target):
                outcome = "exists"
            else:
                info = os.lstat(source)
                if is_link(info):
                    raise ImportFailed("LINK_OR_REPARSE")
                member = Member(source, PurePosixPath(source.name), int(info.st_size), int(info.st_mtime_ns))
                part = target.with_name(f".{target.name}.{os.getpid()}.part")
                try:
                    copy_member(member, part, False, tick)
                    _publish(part, target)
                except BaseException:
                    try:
                        if os.path.lexists(part):
                            os.unlink(part)
                    except OSError:
                        pass
                    raise
                outcome = "copied"
        except ImportFailed as exc:
            outcome = f"failed:{exc.code}"
        except FileExistsError:
            outcome = "exists"
        except (OSError, KeyError, TypeError, ValueError) as exc:
            outcome = f"failed:{type(exc).__name__}"
        state["done"] = before + sizes[index]
        state["outcomes"].append(outcome)
        _progress(progress_path, state)
    ok = all(outcome in {"copied", "exists"} for outcome in state["outcomes"])
    state["state"] = "done" if ok else "failed"
    _progress(progress_path, state, final=True)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        return 2
    try:
        request = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 2
    return run(request if isinstance(request, dict) else {})


if __name__ == "__main__":
    raise SystemExit(main())
