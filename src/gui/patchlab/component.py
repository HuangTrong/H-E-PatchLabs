"""# MỚI: register and mount the PatchLab shell (Streamlit custom component v2).

HTML/CSS/JS là tài sản tĩnh trong ``assets/`` (không tải tài nguyên từ mạng).
Shell được mount trong shadow root; JS chỉ hiển thị dữ liệu Python gửi xuống và
gửi thao tác lên qua trigger ``action``. Feed job là component thứ hai, rerun
theo fragment để cập nhật trạng thái mà không dựng lại cả shell.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"
SHELL_NAME = "patchlab_shell"
FEED_NAME = "patchlab_feed"
FEED_JS = """export default function (component) {
  const detail = component.data || {};
  try { window.dispatchEvent(new CustomEvent("patchlab:feed", {detail})); } catch (e) { /* page unloading */ }
}"""


@lru_cache(maxsize=8)
def asset(name: str) -> str:
    """Asset text, read once per process.

    # SỬA (INPUT-IMPORT): no longer re-read on mtime change. The browser must run the JS that matches the
    Python bridge loaded in this process; an update on disk takes effect after a GUI restart (the page
    shows a restart notice), never as new JS talking to old handlers.
    """
    return (ASSETS / name).read_text(encoding="utf-8")


def mount_shell(data: dict[str, Any], *, key: str, on_action: Callable[[], None]) -> Any:
    """Mount (or update) the shell; ``on_action`` runs before the next script run."""
    renderer = st.components.v2.component(SHELL_NAME, css=asset("shell.css"), js=asset("shell.js"), isolate_styles=True)
    return renderer(key=key, data=data, on_action_change=on_action)


def mount_feed(data: dict[str, Any], *, key: str) -> Any:
    """Push a job/event snapshot to the shell through a window event."""
    renderer = st.components.v2.component(FEED_NAME, js=FEED_JS)
    return renderer(key=key, data=data)
