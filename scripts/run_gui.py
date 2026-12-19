"""Run the local-only Streamlit GUI in a pywebview desktop shell or browser."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
STARTUP_TIMEOUT_SECONDS = 45.0
# MỚI (QA/SEC 2026-11-28, SEC-02/SEC-09): exit code of src.gui.server_boot when the installed Streamlit
# lacks its hardening hooks (literal copy: this launcher imports nothing from src; a test locks both).
HARDENING_UNAVAILABLE_EXIT = 3
SHUTDOWN_GRACE_SECONDS = 5.0
# MỚI (INPUT-IMPORT): one-shot dialog selections for the local server (raw paths never reach the page).
HANDOFF_DIR = ROOT / "data" / "gui" / "handoff"
HANDOFF_MAX_AGE_SECONDS = 900.0
MAX_DIALOG_PATHS = 1000
DIALOG_FILE_TYPES = (
    "WSI và ảnh (*.svs;*.ndpi;*.mrxs;*.tif;*.tiff;*.btf;*.qptiff;*.bif;*.vms;*.vmu;*.scn;*.svslide;*.isyntax;*.czi;*.dcm;*.png;*.jpg;*.jpeg)",
    "Tất cả (*.*)",
)
# MỚI (SHUTDOWN 2026-11-29): "Tắt hệ thống" in the page. This launcher hands the server it starts a one-shot request
# path (env PATCHLAB_SHUTDOWN_FILE, fresh random name per launch). When the user confirms in the page, the server
# cancels its jobs (JobManager.close) and writes that file; the launcher then stops the whole server process tree
# and exits, which frees the port. Names are a literal copy of src/gui/patchlab/actions.py (a test locks both).
SHUTDOWN_ENV = "PATCHLAB_SHUTDOWN_FILE"
SHUTDOWN_DIR = ROOT / "data" / "gui"
SHUTDOWN_POLL_SECONDS = 0.25
SHUTDOWN_REPLY_GRACE_SECONDS = 1.5  # the page receives its "đang tắt" reply before the server goes away
SHUTDOWN_REQUEST_MAX_AGE_SECONDS = 600.0
# MỚI (SHUTDOWN): the desktop window asks before closing (pywebview confirm_close: WinForms OK/Cancel box).
DESKTOP_LOCALIZATION = {
    "global.quitConfirmation": ("Tắt H&E PatchLab?\n\nServer GUI và mọi job đang chạy sẽ dừng, cổng được giải phóng. "
                                "Muốn huỷ job có ghi nhận trong TaskLedger: chọn không đóng, rồi dùng nút "
                                "\"Tắt hệ thống\" trong cửa sổ."),
}


def write_handoff(directory: Path, mode: str, paths: list[str]) -> str:
    """Atomically store one dialog selection; the server redeems (and deletes) it by token."""
    if mode not in {"files", "folder", "dest"}:
        raise ValueError("unknown dialog mode")
    directory.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(16)
    target = directory / f"{token}.json"
    temporary = directory / f".{token}.json.tmp"
    payload = {"v": 1, "mode": mode, "paths": [str(path) for path in paths][:MAX_DIALOG_PATHS], "created": time.time()}
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    return token


def prune_handoff(directory: Path, max_age_s: float = HANDOFF_MAX_AGE_SECONDS) -> int:
    """Drop unredeemed selections older than ``max_age_s`` (only this launcher's own file pattern)."""
    removed = 0
    try:
        entries = list(directory.iterdir())
    except OSError:
        return 0
    for entry in entries:
        name = entry.name.lstrip(".")
        if len(name) < 37 or not name.endswith((".json", ".json.tmp")) or not all(c in "0123456789abcdef" for c in name[:32]):
            continue
        try:
            if entry.is_file() and not entry.is_symlink() and time.time() - entry.stat().st_mtime > max_age_s:
                entry.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def new_shutdown_request(directory: Path = SHUTDOWN_DIR) -> Path:
    """# MỚI (SHUTDOWN): fresh, unguessable request path for the server this launcher starts (file not created)."""
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f".shutdown-{secrets.token_hex(16)}.json"


def prune_shutdown_requests(directory: Path = SHUTDOWN_DIR,
                            max_age_s: float = SHUTDOWN_REQUEST_MAX_AGE_SECONDS) -> int:
    """# MỚI (SHUTDOWN): drop request files left by launchers that died (only this launcher's own file pattern)."""
    removed = 0
    try:
        entries = list(directory.iterdir())
    except OSError:
        return 0
    for entry in entries:
        name = entry.name
        if not name.startswith(".shutdown-") or not name.endswith((".json", ".json.tmp")):
            continue
        token = name[len(".shutdown-"):].split(".", 1)[0]
        if len(token) != 32 or not all(c in "0123456789abcdef" for c in token):
            continue
        try:
            if entry.is_file() and not entry.is_symlink() and time.time() - entry.stat().st_mtime > max_age_s:
                entry.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def _discard(path: Path | None) -> None:
    """# MỚI (SHUTDOWN): remove this launcher's request file and its temporary once the server is stopped."""
    if path is None:
        return
    for candidate in (path, path.with_name(path.name + ".tmp")):
        try:
            candidate.unlink()
        except OSError:
            pass


class DesktopBridge:
    """# MỚI (INPUT-IMPORT): native file/folder dialogs for the page through pywebview ``js_api``.

    ``window.pywebview.api.pick(mode)`` opens the dialog of this window and returns only an opaque token
    plus a count; the chosen paths go to a one-shot handoff file that the local server reads and deletes.
    """

    def __init__(self, handoff_dir: Path = HANDOFF_DIR) -> None:
        self._dir = handoff_dir
        self._window: Any = None
        self._lock = threading.Lock()

    def pick(self, mode: str) -> dict[str, Any]:
        """mode: files (several inputs) | folder (one input folder) | dest (folder to save into)."""
        if mode not in {"files", "folder", "dest"}:
            return {"token": None, "count": 0, "error": "mode"}
        import webview

        window = self._window or (webview.windows[0] if webview.windows else None)
        if window is None:
            return {"token": None, "count": 0, "error": "window"}
        dialogs = getattr(webview, "FileDialog", None)
        open_type = dialogs.OPEN if dialogs is not None else webview.OPEN_DIALOG
        folder_type = dialogs.FOLDER if dialogs is not None else webview.FOLDER_DIALOG
        if not self._lock.acquire(blocking=False):
            return {"token": None, "count": 0, "error": "busy"}
        try:
            if mode == "files":
                result = window.create_file_dialog(open_type, allow_multiple=True, file_types=DIALOG_FILE_TYPES)
            else:
                result = window.create_file_dialog(folder_type)
        finally:
            self._lock.release()
        if isinstance(result, str):
            result = [result]
        paths = [str(item) for item in (result or ()) if isinstance(item, str) and item][:MAX_DIALOG_PATHS]
        if not paths:
            return {"token": None, "count": 0}
        return {"token": write_handoff(self._dir, mode, paths), "count": len(paths)}


def build_server_command(port: int, headless: bool = True) -> list[str]:
    """Bind the app to loopback, disable telemetry, and apply the PatchLab dark theme."""
    if isinstance(port, bool) or not isinstance(port, int) or not 1024 <= port <= 65535:
        raise ValueError("Port must be in 1024..65535")
    if type(headless) is not bool:
        raise ValueError("headless must be boolean")
    return [
        # SỬA (QA/SEC 2026-11-28, SEC-02/SEC-09): the unchanged `streamlit run` CLI behind src.gui.server_boot,
        # which answers Streamlit's IP lookups from loopback (no egress on cross-origin WebSocket attempts)
        # and adds X-Frame-Options/CSP frame-ancestors to every HTTP response.
        sys.executable, "-m", "src.gui.server_boot", "run", str(ROOT / "src" / "gui" / "app.py"),
        "--server.address=127.0.0.1", f"--server.port={port}",
        # MỚI (QA/SEC 2026-11-28, SEC-01): chống DNS rebinding. Với allowedHosts rỗng Streamlit nhận WebSocket
        # của mọi Host; GUI chỉ được mở qua loopback nên chỉ nhận hai tên loopback (cổng không xét).
        "--server.allowedHosts=127.0.0.1", "--server.allowedHosts=localhost",
        f"--server.headless={'true' if headless else 'false'}",
        "--browser.gatherUsageStats=false", "--server.fileWatcherType=none",
        "--client.toolbarMode=minimal", "--server.maxUploadSize=16",
        # SỬA (PatchLab): palette of the reference design; static serving only for
        # locally vendored fonts in src/gui/static (no remote assets).
        "--server.enableStaticServing=true",
        "--theme.base=dark", "--theme.primaryColor=#E8437F",
        "--theme.backgroundColor=#08070F", "--theme.secondaryBackgroundColor=#141126",
        "--theme.textColor=#F1EDFB", "--theme.font=sans serif",
    ]


def local_url(port: int) -> str:
    """Return the only permitted GUI server origin."""
    if isinstance(port, bool) or not isinstance(port, int) or not 1024 <= port <= 65535:
        raise ValueError("Port must be in 1024..65535")
    return f"http://127.0.0.1:{port}"


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """# MỚI: True when something already listens on host:port.

    Without this check a second launch would let its health probe reach the GUI that already owns the
    port, open the browser on that old server and exit silently while the new server failed to bind.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        try:
            if probe.connect_ex((host, port)) == 0:
                return True
        except OSError:
            pass
    # A listener that does not accept (full backlog) refuses connections: an exclusive bind still tells.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name == "nt":
            probe.setsockopt(socket.SOL_SOCKET, getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR), 1)
        try:
            probe.bind((host, port))
        except OSError:
            return True
    return False


def _health_check(url: str) -> bool:
    """Probe Streamlit health directly, without consulting external proxies."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{url.rstrip('/')}/_stcore/health", timeout=1.0) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def wait_for_server(process: Any, url: str, timeout_s: float = STARTUP_TIMEOUT_SECONDS) -> None:
    """Wait for this child process to serve a successful loopback health check."""
    if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Startup timeout must be finite and positive")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            if process.poll() == HARDENING_UNAVAILABLE_EXIT:  # MỚI (SEC-02/SEC-09): fail closed, say why
                raise RuntimeError("The installed Streamlit lacks the loopback hardening hooks (SEC-02/SEC-09); "
                                   "install the version pinned in requirements.txt.")
            raise RuntimeError("Streamlit server exited before it became ready.")
        if _health_check(url):
            return
        time.sleep(0.2)
    raise RuntimeError("Local Streamlit server did not become ready in time.")


def _windows_descendants(process: subprocess.Popen[Any]) -> list[Any]:
    """Snapshot child handles before shutdown; ignore unavailable process data."""
    if process.poll() is not None:
        return []
    try:
        import psutil
    except ImportError:
        return []
    try:
        return psutil.Process(process.pid).children(recursive=True)
    except (OSError, psutil.Error):
        return []


def shutdown_server_tree(process: subprocess.Popen[Any], grace_s: float = SHUTDOWN_GRACE_SECONDS) -> None:
    """Stop the local server and captured descendants before the launcher exits."""
    if isinstance(grace_s, bool) or not math.isfinite(grace_s) or not 0 <= grace_s <= 60:
        raise ValueError("Shutdown wait must be 0 to 60 seconds")

    descendants = _windows_descendants(process) if os.name == "nt" else []
    if os.name == "nt":
        if process.poll() is None:
            try:
                process.send_signal(signal.CTRL_BREAK_EVENT)
            except (OSError, ValueError):
                pass
            try:
                process.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                pass
        # The server's stage supervisor also owns kill-on-close process jobs.
        # These captured handles cover any ordinary child outside that boundary.
        if process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
        if descendants:
            try:
                import psutil
                for child in reversed(descendants):
                    try:
                        if child.is_running():
                            child.terminate()
                    except (psutil.Error, OSError):
                        continue
                _, alive = psutil.wait_procs(descendants, timeout=grace_s)
                for child in reversed(alive):
                    try:
                        child.kill()
                    except (psutil.Error, OSError):
                        continue
                psutil.wait_procs(alive, timeout=grace_s)
            except (ImportError, OSError):
                pass
        if process.poll() is None:
            try:
                process.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=grace_s)
        return

    # A new session gives the server a process group that can be shut down as
    # one unit, including children that outlive the direct Popen process.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if process.poll() is None:
        process.wait(timeout=grace_s)


def _server_process(command: list[str], shutdown_file: Path | None = None) -> subprocess.Popen[Any]:
    """Start the headless local server with no raw output forwarded to UI/console.

    # SỬA (SHUTDOWN): ``shutdown_file`` is this launcher's one-shot request path; only that server receives it.
    """
    env = dict(os.environ)
    env.update({
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
        "STREAMLIT_SERVER_HEADLESS": "true",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    })
    env.pop(SHUTDOWN_ENV, None)  # never inherit the request path of another launcher
    if shutdown_file is not None:
        env[SHUTDOWN_ENV] = str(shutdown_file)
    options: dict[str, Any] = {}
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    return subprocess.Popen(
        command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **options,
    )


def _wait_for_exit(process: subprocess.Popen[Any], shutdown_file: Path | None = None) -> str:
    """Keep browser and server-only modes alive until exit, Ctrl+C or a confirmed shutdown from the page.

    # SỬA (SHUTDOWN): returns "shutdown" once the server wrote this launcher's request file, else "exited".
    """
    while process.poll() is None:
        if shutdown_file is not None and shutdown_file.exists():
            time.sleep(SHUTDOWN_REPLY_GRACE_SECONDS)
            return "shutdown"
        time.sleep(SHUTDOWN_POLL_SECONDS)
    return "exited"


def desktop_window_options(url: str, bridge: Any) -> dict[str, Any]:
    """pywebview window of the desktop mode. # SỬA (SHUTDOWN): closing it asks first (``confirm_close``)."""
    return {"title": "H&E PatchLab", "url": url, "width": 1440, "height": 960, "min_size": (900, 640),
            "background_color": "#08070F", "text_select": True, "js_api": bridge, "confirm_close": True}


def _watch_desktop_shutdown(process: Any, shutdown_file: Path, window: Any) -> None:
    """# MỚI (SHUTDOWN): close the desktop window once the page's confirmed shutdown arrives.

    The user already confirmed in the page, so the window's own close prompt is switched off first. A server that
    exits on its own leaves the window as before (no behaviour change for crashes).
    """
    if _wait_for_exit(process, shutdown_file) != "shutdown":
        return
    try:
        window.confirm_close = False
        window.destroy()
    except Exception:  # noqa: BLE001 - the window may already be gone
        pass


def main() -> int:
    """Start Streamlit and optionally host it in a native pywebview window."""
    parser = argparse.ArgumentParser(description="Local H&E pipeline GUI")
    parser.add_argument("--port", type=int, default=8501)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--browser", action="store_true", help="Open the loopback URL in the default browser")
    modes.add_argument("--headless", action="store_true", help="Start only the local server")
    args = parser.parse_args()
    try:
        command = build_server_command(args.port, headless=True)
        url = local_url(args.port)
    except ValueError as exc:
        parser.error(str(exc))
    if importlib.util.find_spec("streamlit") is None:
        parser.error("Streamlit is missing. Install requirements-gui.txt in this Python environment.")
    if not args.browser and not args.headless and importlib.util.find_spec("webview") is None:
        parser.error("pywebview is missing. Install requirements-gui.txt or run with --browser.")
    if port_in_use(args.port):  # MỚI: never "start" by reaching another server on the same port
        parser.error(f"Port {args.port} is already in use, most likely by a PatchLab GUI that is still running. "
                     "Stop it with Ctrl+C in its terminal (or close its window), or pass --port with another port.")

    # MỚI (SHUTDOWN): a fresh request path per launch; stale ones of dead launchers are dropped first.
    prune_shutdown_requests()
    shutdown_file = new_shutdown_request()
    try:
        server = _server_process(command, shutdown_file)
    except OSError:
        parser.error("The local Streamlit server could not be started.")
    try:
        wait_for_server(server, url)
        if args.headless or args.browser:
            # ASCII only: the consoles of this project may be cp1252.
            print(f"PatchLab GUI: {url}  (stop: 'Tat he thong' power button in the page, or Ctrl+C here)", flush=True)
            if args.browser:
                webbrowser.open(url)
            _wait_for_exit(server, shutdown_file)
        else:
            import webview
            # SỬA (PatchLab): exports need downloads; a local profile keeps UI
            # preferences (localStorage) between launches, inside data/gui only.
            webview.settings["ALLOW_DOWNLOADS"] = True
            storage = ROOT / "data" / "gui" / "webview"
            storage.mkdir(parents=True, exist_ok=True)
            prune_handoff(HANDOFF_DIR)
            bridge = DesktopBridge()  # MỚI (INPUT-IMPORT): native dialogs → handoff token
            # SỬA (SHUTDOWN): closing the window asks first; a confirmed shutdown from the page closes it.
            window = webview.create_window(**desktop_window_options(url, bridge))
            bridge._window = window
            threading.Thread(target=_watch_desktop_shutdown, args=(server, shutdown_file, window),
                             name="patchlab-shutdown-watch", daemon=True).start()
            webview.start(private_mode=False, storage_path=str(storage), localization=DESKTOP_LOCALIZATION)
    except KeyboardInterrupt:
        return 0
    except RuntimeError as exc:
        parser.error(str(exc))
    except Exception:
        parser.error("The local GUI window failed to start.")
    finally:
        shutdown_server_tree(server)
        _discard(shutdown_file)  # MỚI (SHUTDOWN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
