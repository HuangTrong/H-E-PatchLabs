"""# MỚI (INPUT-IMPORT): the PatchLab page — everything ``src/gui/app.py`` used to hold.

Vì sao tách khỏi ``app.py``: Streamlit biên dịch lại script chính mỗi khi mọi tab ngắt kết nối, nhưng giữ
nguyên các module đã import cho tới khi process dừng. Logic nằm trong module này nên một process GUI luôn
chạy MỘT phiên bản code nhất quán; bản cập nhật trên đĩa chỉ có hiệu lực sau khi khởi động lại GUI, và
giao diện báo điều đó thay vì trộn ``app.py`` mới với module cũ (lỗi "Thao tác không được hỗ trợ",
"JobManager không khởi động được").

Bất biến không đổi: Python là nguồn sự thật; form dựng từ catalog, lệnh được xem trước (đã che) rồi mới
gửi JobManager, artifact chỉ đọc có giới hạn và đã pseudonymize. GUI không nạp WSI/feature payload, không
tính lại mask/feature/score và không đổi schema artifact.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time
from typing import Any

import streamlit as st

from src.gui import jobs as jobs_module
from src.gui.patchlab import actions, component, model
from src.gui.patchlab.commands import CORE_OPTIONS, LABELS, safe_command  # noqa: F401 (re-exported)
from src.utils.privacy import sanitize_text as redact_text

ROOT = Path(__file__).resolve().parents[3]
SHELL_KEY = "pl_shell"
FEED_KEY = "pl_feed"
STATE_LABELS = {
    "queued": "Trong hàng đợi", "running": "Đang chạy", "succeeded": "Hoàn thành",
    "completed": "Hoàn thành", "success": "Hoàn thành", "failed": "Thất bại",
    "cancelled": "Đã hủy", "canceled": "Đã hủy", "interrupted": "Gián đoạn",
    "cancelling": "Đang hủy", "pending": "Chờ chạy",
    "done": "Hoàn thành", "blocked": "Cần kiểm tra process",
}
# Variable fonts vendored under src/gui/static/fonts (SIL OFL 1.1); weight = the font's wght axis.
FONT_FILES = (("Space Grotesk", "SpaceGrotesk.woff2", "300 700"), ("Inter", "Inter.woff2", "100 900"),
              ("JetBrains Mono", "JetBrainsMono.woff2", "100 800"))
# Streamlit chrome hidden; the shell itself is a fixed, full-viewport layer.
BASE_STYLE = (
    "html,body{overflow:hidden!important;background:#08070F!important}"
    ".stApp{background:#08070F!important}"
    "[data-testid='stHeader'],[data-testid='stToolbar'],[data-testid='stDecoration'],[data-testid='stStatusWidget'],"
    "[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl'],[data-testid='collapsedControl'],#MainMenu,footer"
    "{display:none!important}"
    "[data-testid='stAppViewContainer'],[data-testid='stMain'],section.main{overflow:hidden!important}"
    "[data-testid='stMainBlockContainer'],.block-container{padding:0!important;max-width:none!important}"
    "[data-testid='stElementContainer'],.stElementContainer,[data-stale]{opacity:1!important;transition:none!important}"
)
# Bridge contract the loaded modules must provide; a process that imported older modules shows a restart
# notice instead of half-working actions.
REQUIRED_HANDLERS = frozenset({"import_scan", "import_submit", "import_clear", "export_h5", "export_cancel"})
CODE_FILES = ("src/utils/input_import.py", "scripts/run_gui.py", "scripts/00c_import_inputs.py")
FINGERPRINT_SECONDS = 30.0
RESTART_TEXT = ("GUI đã được cập nhật nhưng process này vẫn giữ module Python cũ. Hãy khởi động lại GUI: Ctrl+C "
                "trong terminal đang chạy scripts/run_gui.py (hoặc đóng cửa sổ PatchLab) rồi chạy lại lệnh đó. "
                "Hàng đợi job, artifact và tuỳ chọn giao diện không bị mất.")


def sanitize_text(value: str) -> str:
    """Display only the text field of the project's RedactionResult."""
    return redact_text(value).text


def format_bytes(size: int | float) -> str:
    """Human-readable size from the actual artifact stat."""
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return "—"


def _code_paths() -> list[Path]:
    gui = ROOT / "src" / "gui"
    paths = [path for path in gui.rglob("*") if path.suffix in {".py", ".js", ".css"} and "__pycache__" not in path.parts]
    paths += [ROOT / name for name in CODE_FILES]
    return sorted(paths)


def code_fingerprint() -> str:
    """Name, size and mtime of the GUI code (src/gui + the import/launcher scripts); no content read."""
    digest = hashlib.sha256()
    for path in _code_paths():
        try:
            info = path.stat()
        except OSError:
            continue
        digest.update(f"{path.relative_to(ROOT).as_posix()}:{info.st_size}:{info.st_mtime_ns}\n".encode("utf-8"))
    return digest.hexdigest()


BOOT_FINGERPRINT = code_fingerprint()
_LAST_CHECK: dict[str, Any] = {"t": 0.0, "stale": False}


def code_changed_on_disk() -> bool:
    """True once the GUI code on disk differs from what this process loaded (checked every 30 s)."""
    now = time.monotonic()
    if now - float(_LAST_CHECK["t"]) >= FINGERPRINT_SECONDS:
        _LAST_CHECK.update(t=now, stale=_LAST_CHECK["stale"] or code_fingerprint() != BOOT_FINGERPRINT)
    return bool(_LAST_CHECK["stale"])


def modules_compatible() -> bool:
    """The imported bridge modules are the version this page expects (not stale objects of an older run)."""
    handlers = getattr(actions, "HANDLERS", {})
    return (REQUIRED_HANDLERS <= set(handlers) and hasattr(actions, "poll_exports")
            and hasattr(actions, "exports_payload"))


@st.cache_resource
def get_manager() -> Any:
    """Keep one bounded job service across Streamlit reruns/sessions.

    Optional ``PATCHLAB_JOB_STORAGE`` gives a second local instance (demo/test) its own job store; the
    default stays data/gui/jobs, whose owner lock admits one GUI process only.
    """
    storage = os.environ.get("PATCHLAB_JOB_STORAGE", "").strip()
    return jobs_module.JobManager(root=ROOT, storage=Path(storage) if storage else None)


def global_style() -> str:
    """Chrome overrides plus @font-face rules for locally vendored fonts only."""
    fonts = ROOT / "src" / "gui" / "static" / "fonts"
    faces = "".join(
        f"@font-face{{font-family:'{family}';src:url('/app/static/fonts/{name}') format('woff2');"
        f"font-weight:{weights};font-style:normal;font-display:swap}}"
        for family, name, weights in FONT_FILES if (fonts / name).is_file()
    )
    return f"<style>{faces}{BASE_STYLE}</style>"


def _on_action() -> None:
    """Shell trigger callback: runs before the script body of the next run."""
    value = st.session_state.get(SHELL_KEY)
    try:
        action = value["action"] if value is not None else None
    except (KeyError, TypeError):
        action = None
    actions.dispatch(st.session_state, action, get_manager)


@st.fragment(run_every=2.0)
def job_feed() -> None:
    """Poll bounded JobManager snapshots and .h5 export progress; refresh views after a change."""
    state = st.session_state
    try:
        jobs = model.jobs_payload(get_manager().snapshots(limit=50))
    except Exception:  # noqa: BLE001 - reported once by build_payload
        jobs = {"t": time.time(), "items": [], "active": False}
    changed = actions.observe_jobs(state, jobs["items"])
    exported = actions.poll_exports(state)
    component.mount_feed({"jobs": jobs, "events": list(state.get("pl_events") or []),
                          "exports": actions.exports_payload(state)}, key=FEED_KEY)
    if changed:
        state["pl_refresh"] = True
    if changed or exported:
        st.rerun()


def main() -> None:
    """Application entry point; no pipeline starts until a reviewed command is submitted."""
    st.set_page_config(page_title="H&E PatchLab", page_icon="🔬", layout="wide", initial_sidebar_state="collapsed")
    if not modules_compatible():
        # Old bridge modules are still loaded in this process: say so instead of failing per action.
        st.error(RESTART_TEXT)
        return
    st.html(global_style())
    payload = actions.build_payload(st.session_state, get_manager)
    payload["env"] = {**payload.get("env", {}), "stale_code": code_changed_on_disk()}
    component.mount_shell(payload, key=SHELL_KEY, on_action=_on_action)
    job_feed()
