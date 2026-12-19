"""# MỚI: Bounded local GUI orchestration; scientific formulas stay unchanged.

Only catalog scripts execute, through the existing OS process-tree supervisor.
Commands are private local metadata; public status contains categories/numbers,
never free-text stage logs or patient identifiers. No artifacts are rewritten.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import atexit
from copy import deepcopy
import heapq
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import threading
import time
from typing import Any
import uuid

import psutil

from src.kernel.process_supervisor import supervise
from src.kernel.task_ledger import record
from src.utils import privacy
from src.utils.logger import get_logger

ROOT = Path(__file__).resolve().parents[2]
LOGGER = get_logger("gui.jobs")
MAX_PENDING = 16
MAX_COMMANDS = 128
MAX_RECORD_BYTES = 1024 * 1024
TERMINAL = frozenset({"DONE", "FAILED", "CANCELLED", "INTERRUPTED", "BLOCKED"})
PUBLIC_ERRORS = frozenset({"CANCELLED", "TIMEOUT", "RSS_BUDGET", "CHILD_FAILED",
                           "UNCONFIRMED_TERMINATION", "SUPERVISOR_ERROR",
                           "OWNER_INTERRUPTED", "OWNER_UNVERIFIED", "PERSISTENCE_ERROR",
                           "COMMAND_VALIDATION", "COMMAND_PREPARATION", "LEDGER_FINALIZATION",
                           "CONTAINMENT_UNVERIFIED", "RUN_LOCATOR_UNAVAILABLE"})
WINDOWS_CONTAINMENT = "windows-job-list-kill-on-close-v1"
ENV_PACKAGES = frozenset({"torch", "torchvision", "openslide", "PIL", "numpy", "pandas",
                          "sklearn", "h5py", "faiss", "matplotlib",
                          # SỬA (stage-00 routes): route packages printed since PB-012/PB-013.
                          "tifffile", "imagecodecs", "yaml", "psutil", "conch", "transformers", "open_clip"})
# MỚI (stage-00 routes): fixed vocabulary of the [NATIVE LIBRARIES / TIFF CODECS], [ROUTES] and
# RESULT lines of scripts/00_check_env.py (ROUTE_CHOICES minus the "all" alias, ROUTE_STAGES,
# TIFF_CODECS, _PACKAGE_LABEL, _CODEC_LABEL). tests/test_gui_jobs.py compares it with the script.
ENV_ROUTES = ("core", "wsi", "prepped", "features")
ENV_ROUTE_STAGES = {"core": "numpy + Pillow", "wsi": "01 -> 02 -> 03", "prepped": "03b", "features": "04, 04b"}
ENV_TIFF_CODECS = ("LZW", "JPEG")
ENV_PACKAGE_PROBLEMS = ("not installed", "installed; native library missing", "installed; import failed")
ENV_CODEC_PROBLEMS = ("imagecodecs not installed", "imagecodecs installed; decode failed",
                      "not testable: numpy/tifffile unavailable")
_SUPERVISOR_TAIL_BYTES = 2048  # src/kernel/process_supervisor._Tail keeps the last 2048 stdout bytes
_ENV_MAX_ITEMS = 32


def _one_of(values: Any) -> str:
    """Regex alternation of fixed literals, longest first."""
    return "|".join(re.escape(value) for value in sorted(values, key=len, reverse=True))


_PACKAGE_VERSION = re.compile(r"[0-9][0-9A-Za-z.+-]{0,60}|unknown")
_NATIVE_VERSION = re.compile(r"[0-9][0-9A-Za-z.+-]{0,31}|loaded")
_ENV_ITEM = re.compile(rf"(?:{_one_of(ENV_PACKAGES)}) \((?:{_one_of(ENV_PACKAGE_PROBLEMS)})\)"
                       rf"|TIFF codec (?:{_one_of(ENV_TIFF_CODECS)}) \((?:{_one_of(ENV_CODEC_PROBLEMS)})\)")
_ROUTE, _CHOICE = _one_of(ENV_ROUTES), _one_of(ENV_ROUTES + ("all",))  # ROUTE_CHOICES = routes + "all"
_ENV_ROUTE = re.compile(rf"(READY {{4}}|NOT READY) ({_ROUTE}) \(([^()]{{1,40}})\)(.*)")  # 'READY    ' + ' '
_ENV_RESULT = re.compile(rf"RESULT: (READY \(exit 0\)|NOT READY \(exit 1\)) - route\(s\) ((?:{_ROUTE})(?:, (?:{_ROUTE}))*)"
                         rf" \(selected: (?:all \(default\)|(?:{_CHOICE})(?:, (?:{_CHOICE}))*)\)(.*)")
_ENV_NATIVE_OK = re.compile(rf"OK {{3}}openslide native library: ({_NATIVE_VERSION.pattern})")
_ENV_NATIVE_PROBLEM = re.compile(rf"(NATIVE_MISSING|IMPORT_ERROR) ({_one_of(ENV_PACKAGES)}): ")  # detail never read
_ENV_CODEC = re.compile(rf"(OK {{3}}|CODEC_MISSING |CODEC_BROKEN |CODEC_UNTESTABLE )TIFF codec ({_one_of(ENV_TIFF_CODECS)}): ")
_REQUIRED_MARK, _OPTIONAL_MARK, _RESULT_MARK = ": required unavailable: ", "; optional missing: ", "; required unavailable: "


def _env_items(text: str) -> tuple[list[str], bool]:
    """# MỚI: fixed-vocabulary items of one '; '-joined list -> (items, complete).

Items contain '; ' themselves, so they are matched, never split. Parsing stops at
the first unknown or cut ('...') item, which is never copied; complete is False.
"""
    items: list[str] = []
    position = 0
    while len(items) < _ENV_MAX_ITEMS:
        found = _ENV_ITEM.match(text, position)
        if found is None:
            break
        items.append(found[0])
        position = found.end()
        if position == len(text):
            return items, True
        if not text.startswith("; ", position):
            break
        position += 2
    return items, False


def _env_route(status: str, route: str, stages: str, rest: str) -> dict[str, Any] | None:
    """# MỚI: one [ROUTES] line; None when its frame is not the stage-00 format."""
    if stages != ENV_ROUTE_STAGES[route]:
        return None
    entry: dict[str, Any] = {"status": "READY" if status.startswith("READY") else "NOT READY",
                             "unavailable": [], "optional_missing": [], "complete": True}
    if entry["status"] == "NOT READY":
        if not rest.startswith(_REQUIRED_MARK):
            return None
        required, marker, rest = rest[len(_REQUIRED_MARK):].partition(_OPTIONAL_MARK)
        entry["unavailable"], entry["complete"] = _env_items(required)
        rest = marker + rest
    if rest:
        if not rest.startswith(_OPTIONAL_MARK):
            return None
        entry["optional_missing"], complete = _env_items(rest[len(_OPTIONAL_MARK):])
        entry["complete"] = entry["complete"] and complete
    return entry


def _env_result(status: str, routes: str, rest: str) -> dict[str, Any] | None:
    """# MỚI: the final RESULT line (verdict of the selected routes, i.e. the exit code)."""
    entry: dict[str, Any] = {"status": "READY" if status.startswith("READY") else "NOT READY",
                             "routes": routes.split(", "), "unavailable": [], "complete": True}
    if entry["status"] == "READY":
        return None if rest else entry
    if not rest.startswith(_RESULT_MARK):
        return None
    entry["unavailable"], entry["complete"] = _env_items(rest[len(_RESULT_MARK):])
    return entry


def _observe_readiness(line: str, observed: dict[str, Any]) -> None:
    """# MỚI: stage-00 route/native/codec/RESULT line -> statuses and fixed names only."""
    found = _ENV_ROUTE.fullmatch(line)
    if found:
        entry = _env_route(*found.groups())
        if entry is not None:
            observed.setdefault("routes", {})[found[2]] = entry
    elif found := _ENV_RESULT.fullmatch(line):
        entry = _env_result(*found.groups())
        if entry is not None:
            observed["result"] = entry
    elif found := _ENV_NATIVE_OK.fullmatch(line):
        observed.setdefault("native", {})["openslide"] = {"status": "OK", "version": found[1]}
    elif found := _ENV_NATIVE_PROBLEM.match(line):
        observed.setdefault("native", {})[found[2]] = {"status": found[1], "version": None}
    elif found := _ENV_CODEC.match(line):
        observed.setdefault("codecs", {})[found[2]] = {"status": found[1].strip()}


def _environment_summary(tail: str) -> dict[str, Any]:
    """Allow only observed package status/version and CUDA numeric/boolean data.

The supervisor tail can omit earlier lines. Missing observations never imply
missing packages. No exception text, executable paths, or device names escape.
# MỚI (stage-00 routes): also per-route readiness, native-library/codec status and
the RESULT verdict, reduced to fixed route names, statuses and vocabulary items;
an unobserved route stays absent. A first line that may be the cut end of a
longer line (tail at its byte cap, or sliced here) is ignored.
"""
    observed: dict[str, Any] = {}
    packages: dict[str, Any] = {}
    window = tail[-4096:]
    lines = window.splitlines()
    # MỚI: text at the supervisor's byte cap (or sliced to 4096 characters here, which is
    # always over that cap) may start mid-line; that first line is possibly a fragment.
    if len(window.encode("utf-8", "replace")) >= _SUPERVISOR_TAIL_BYTES:
        lines = lines[1:]
    for line in lines:
        found = re.fullmatch(r"(OK|MISSING)\s+([A-Za-z0-9_]+)(?:: ([0-9][0-9A-Za-z.+-]{0,60}|unknown))?", line)
        if found and found[2] in ENV_PACKAGES:
            packages[found[2]] = {"status": found[1], "version": found[3]}
        elif line in {"torch.cuda.is_available(): True", "torch.cuda.is_available(): False"}:
            observed["cuda_available"] = line.endswith("True")
        else:
            count = re.fullmatch(r"torch\.cuda\.device_count\(\): ([0-9]{1,4})", line)
            if count:
                observed["cuda_device_count"] = int(count[1])
            else:
                _observe_readiness(line, observed)  # MỚI
    if packages:
        observed["packages"] = packages
    if "routes" in observed:  # MỚI: report order, independent of line order
        observed["routes"] = {route: observed["routes"][route] for route in ENV_ROUTES if route in observed["routes"]}
    return observed


def _env_item_list(value: Any) -> tuple[list[str], bool]:
    """# MỚI: stored item list -> (vocabulary items, nothing was dropped)."""
    if not isinstance(value, list):
        return [], False
    items = [item for item in value[:_ENV_MAX_ITEMS] if isinstance(item, str) and _ENV_ITEM.fullmatch(item)]
    return items, len(items) == len(value)


def _env_statuses(value: Any, names: Any, statuses: Any, version: re.Pattern[str] | None) -> dict[str, Any]:
    """# MỚI: stored {name: {"status"[, "version"]}} entries with whitelisted names/statuses."""
    kept: dict[str, Any] = {}
    if not isinstance(value, Mapping):
        return kept
    for name, entry in value.items():
        if not (isinstance(name, str) and name in names and isinstance(entry, Mapping)
                and isinstance(entry.get("status"), str) and entry["status"] in statuses):
            continue
        if version is None:
            kept[name] = {"status": entry["status"]}
        elif entry.get("version") is None or (isinstance(entry["version"], str) and version.fullmatch(entry["version"])):
            kept[name] = {"status": entry["status"], "version": entry.get("version")}
    return kept


def public_environment(value: Any) -> dict[str, Any]:
    """# MỚI: re-check a stored environment summary against the same whitelist.

Job records are read back from disk, so unknown keys, names, statuses, versions
and items are dropped instead of trusted, and a dropped item clears "complete".
Older records (packages and CUDA only) pass unchanged; an absent key stays
absent, never inferred.
"""
    if not isinstance(value, Mapping):
        return {}
    clean: dict[str, Any] = {}
    sections = (("packages", ENV_PACKAGES, ("OK", "MISSING"), _PACKAGE_VERSION),
                ("native", ENV_PACKAGES, ("OK", "NATIVE_MISSING", "IMPORT_ERROR"), _NATIVE_VERSION),
                ("codecs", ENV_TIFF_CODECS, ("OK", "CODEC_MISSING", "CODEC_BROKEN", "CODEC_UNTESTABLE"), None))
    for key, names, statuses, version in sections:
        kept = _env_statuses(value.get(key), names, statuses, version)
        if kept:
            clean[key] = kept
    if isinstance(value.get("cuda_available"), bool):
        clean["cuda_available"] = value["cuda_available"]
    count = value.get("cuda_device_count")
    if type(count) is int and 0 <= count <= 9999:
        clean["cuda_device_count"] = count
    routes = value.get("routes")
    if isinstance(routes, Mapping):
        kept_routes: dict[str, Any] = {}
        for route in ENV_ROUTES:
            entry = routes.get(route)
            if isinstance(entry, Mapping) and entry.get("status") in ("READY", "NOT READY"):
                unavailable, whole = _env_item_list(entry.get("unavailable"))
                optional, whole_optional = _env_item_list(entry.get("optional_missing"))
                kept_routes[route] = {"status": entry["status"], "unavailable": unavailable, "optional_missing": optional,
                                      "complete": entry.get("complete") is True and whole and whole_optional}
        if kept_routes:
            clean["routes"] = kept_routes
    result = value.get("result")
    if isinstance(result, Mapping) and result.get("status") in ("READY", "NOT READY"):
        evaluated = result.get("routes")
        if (isinstance(evaluated, list) and 1 <= len(evaluated) <= len(ENV_ROUTES)
                and all(isinstance(route, str) and route in ENV_ROUTES for route in evaluated)):
            unavailable, whole = _env_item_list(result.get("unavailable"))
            clean["result"] = {"status": result["status"], "routes": list(evaluated), "unavailable": unavailable,
                               "complete": result.get("complete") is True and whole}
    return clean


def _reject_reparse(path: Path) -> None:
    """Reject existing symlink/junction components before resolving output paths."""
    for candidate in (path, *path.parents):
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
            raise PermissionError("GUI metadata paths cannot contain symbolic links or reparse points")


class QueueFullError(RuntimeError):
    """Bounded admission rejected the request without starting a process."""


class _OwnerLock:
    """One manager owns a storage directory; the OS releases a crashed owner."""

    def __init__(self, path: Path) -> None:
        _reject_reparse(path)
        self.fd: int | None = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.close()
            raise RuntimeError("Another GUI manager owns this storage directory") from None

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def _owner_alive(owner: dict[str, Any]) -> bool | None:
    """Creation time prevents treating PID reuse as a live prior owner."""
    try:
        return psutil.Process(int(owner["pid"])).create_time() == float(owner["create_time"])
    except psutil.NoSuchProcess:
        return False
    except (KeyError, TypeError, ValueError, psutil.AccessDenied, OSError):
        return None


def _read_metadata(path: Path) -> dict[str, Any] | None:
    """Read one bounded record; corrupt evidence is retained on disk."""
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_RECORD_BYTES + 1)
        if len(raw) > MAX_RECORD_BYTES:
            return None
        value = json.loads(raw)
        return value if isinstance(value, dict) and value.get("id") == path.stem else None
    except (OSError, UnicodeError, ValueError):
        return None


def _public_label(label: str, identifier: str) -> str:
    """Allow known operation labels; arbitrary free text can contain PHI."""
    from src.gui.catalog import get_stages
    allowed = {stage.title for stage in get_stages()} | {"Pipeline", "GUI run"}
    return privacy.sanitize_text(label).text if label in allowed else f"Job {identifier[:8]}"


class JobManager:
    """Serial bounded queue; each command receives its own supervised OS job.

The GUI thread never runs pipeline computation. Atomic per-job metadata and a
separate TaskLedger survive reruns/restarts. Interrupted work is never replayed
automatically. A missing termination proof stops further process admission.
"""

    def __init__(self, root: Path = ROOT, storage: Path | None = None) -> None:
        self.root = Path(root).resolve()
        candidate = Path(storage or self.root / "data/gui/jobs").absolute()
        _reject_reparse(candidate)
        self.storage = candidate.resolve()
        self.storage.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.storage.parent / "task_ledger.jsonl"
        self._check_storage()
        self._owner_lock = _OwnerLock(self.storage / ".manager.lock")
        self._owner = {"pid": os.getpid(), "create_time": psutil.Process().create_time()}
        self._condition = threading.Condition(threading.RLock())
        self._pending: deque[str] = deque()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._events: dict[str, threading.Event] = {}
        self._current: str | None = None
        self._stage_started: float | None = None
        self._stopping = False
        self._halted = False
        try:
            self._recover()
            self._thread = threading.Thread(target=self._work, name="gui-job-manager", daemon=True)
            self._thread.start()
            atexit.register(self.close)
        except BaseException:
            self._owner_lock.close()
            raise

    def _metadata_paths(self) -> Any:
        # scandir streams a potentially large history without materializing it.
        with os.scandir(self.storage) as entries:
            for entry in entries:
                if entry.name.endswith(".json") and entry.is_file(follow_symlinks=False):
                    _reject_reparse(Path(entry.path))
                    yield Path(entry.path)

    def _check_storage(self) -> None:
        _reject_reparse(self.storage)
        with os.scandir(self.storage.parent) as entries:
            for entry in entries:
                if entry.name.startswith(self.ledger_path.name):
                    _reject_reparse(Path(entry.path))

    def _recover(self) -> None:
        for path in self._metadata_paths():
            job = _read_metadata(path)
            if job is None or (job.get("state") in TERMINAL and job.get("state") != "BLOCKED"):
                continue
            alive = _owner_alive(job.get("owner", {}))
            # The directory lock prevents another active GUI manager from owning
            # these records. Nevertheless a live/unknown recorded PID is not
            # evidence that its process tree has terminated.
            reconciled = alive is False and self._recover_execution(job)
            job["state"] = "INTERRUPTED" if reconciled else "BLOCKED"
            job["error"] = "OWNER_INTERRUPTED" if reconciled else job.get("error") or "OWNER_UNVERIFIED"
            job["updated_at"] = time.time()
            job["log_tail"] = privacy.sanitize_text(job["error"]).text
            self._persist(job, "FAILED" if reconciled else "BLOCKED")
            if not reconciled:
                self._halted = True

    def _recover_execution(self, job: dict[str, Any]) -> bool:
        """Reconcile only the recorded private run, after a containment proof.

The existing Windows supervisor creates every process with atomic JOB_LIST
assignment and owns a noninherited KILL_ON_CLOSE handle. A verified dead owner
therefore triggers OS cleanup of its assigned tree, including descendants.
This recovery never selects a process for killing by an unowned/reused PID.
"""
        command = job.get("execution_command")
        if command is None:
            if job.get("state") != "PENDING" and job.get("current_stage") in {
                    "02_tissue_mask", "03_extract_patches", "03b_ingest_prepped_patches"}:
                job["error"] = "RUN_LOCATOR_UNAVAILABLE"
                return False
            return True  # Queued requests/legacy nonadapter commands own no nested ledger.
        if not isinstance(command, list) or not all(isinstance(token, str) for token in command):
            job["error"] = "CONTAINMENT_UNVERIFIED"
            return False
        contract = job.get("containment") or {}
        confirmed = job.get("termination_confirmed") is True or (
            os.name == "nt" and isinstance(contract, dict)
            and contract.get("backend") == WINDOWS_CONTAINMENT
            and contract.get("owner") == job.get("owner"))
        if not confirmed:
            job["error"] = "CONTAINMENT_UNVERIFIED"
            return False
        if len(command) >= 4 and command[1:4] == ["-B", "-m", "src.gui.isolated_stage"]:
            boundary = command.index("--") if "--" in command else len(command)
            flags = command[4:boundary]
            if "--run-dir" not in flags or flags.index("--run-dir") + 1 >= len(flags):
                job["error"] = "RUN_LOCATOR_UNAVAILABLE"
                return False
            run = Path(flags[flags.index("--run-dir") + 1]).absolute()
            expected = self.storage.parent / "isolated_runs/run"
            if (run.parent != expected or len(run.name) != 32
                    or any(character not in "0123456789abcdef" for character in run.name)):
                job["error"] = "RUN_LOCATOR_UNAVAILABLE"
                return False
            _reject_reparse(run)
            try:
                from src.gui.isolated_stage import finalize_command
                finalize_command(command, "FAILED")
            except Exception:
                job["error"] = "LEDGER_FINALIZATION"
                return False
        job["termination_confirmed"] = True
        return True

    def _validate_commands(self, commands: Sequence[list[str]]) -> list[list[str]]:
        from src.gui.catalog import get_stages
        if isinstance(commands, (str, bytes)) or not 1 <= len(commands) <= MAX_COMMANDS:
            raise ValueError("A job requires 1 to 128 catalog commands")
        stages = {Path(stage.script).resolve(): stage for stage in get_stages()}
        validated: list[list[str]] = []
        for raw in commands:
            if not isinstance(raw, (list, tuple)) or not 2 <= len(raw) <= 512:
                raise ValueError("Invalid catalog command")
            command = list(raw)
            if any(not isinstance(token, str) or "\0" in token or len(token) > 8192 for token in command):
                raise ValueError("Invalid command argument")
            if Path(command[0]).resolve() != Path(sys.executable).resolve():
                raise ValueError("Only the current Python interpreter is allowed")
            index = 2 if command[1] == "-B" else 1
            if index >= len(command):
                raise ValueError("A catalog script is required")
            script = Path(command[index])
            script = (self.root / script).resolve() if not script.is_absolute() else script.resolve()
            stage = stages.get(script)
            if stage is None:
                raise ValueError("Only catalog scripts are allowed")
            allowed_flags = {flag for option in stage.options for flag in option.flags}
            for token in command[index + 1:]:
                flag = token.partition("=")[0]
                if (flag.startswith("--") or (flag.startswith("-") and len(flag) > 1 and flag[1].isalpha())) and flag not in allowed_flags:
                    raise ValueError("An argument is outside the public stage catalog")
            command[0], command[index] = sys.executable, str(script)
            if sum(len(token) + 3 for token in command) > 30000:
                raise ValueError("Command exceeds the bounded Windows argument budget")
            validated.append(command)
        if len(json.dumps(validated).encode("utf-8")) > MAX_RECORD_BYTES // 2:
            raise ValueError("Commands exceed the bounded metadata budget")
        return validated

    def _persist(self, job: dict[str, Any], ledger_state: str | None = None) -> None:
        path = self.storage / f"{job['id']}.json"
        temporary = path.with_suffix(".json.tmp")
        self._check_storage()
        _reject_reparse(path)
        _reject_reparse(temporary)
        encoded = json.dumps(job, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(encoded) > MAX_RECORD_BYTES:
            raise ValueError("Job metadata exceeds its byte budget")
        with temporary.open("wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        if ledger_state:
            record(f"gui:{job['id']}", ledger_state, ledger_path=self.ledger_path,
                   stage=job.get("current_stage"), completed_count=job["completed_count"],
                   commands_count=job["commands_count"], error=job.get("error"),
                   peak_rss=job.get("peak_rss", 0))

    def submit(self, commands: Sequence[list[str]], label: str, ram_gb: float = 16.0,
               timeout_s: float = 86400.0) -> str:
        """Persist/admit a validated request; reject excess queue pressure."""
        validated = self._validate_commands(commands)
        if isinstance(ram_gb, bool) or not math.isfinite(ram_gb) or ram_gb <= 0:
            raise ValueError("A finite positive RAM budget is required")
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("A finite positive timeout is required")
        rss_limit = int(ram_gb * 1024 ** 3)
        if not 1 <= rss_limit < 2 ** 63:
            raise ValueError("RAM budget is outside the OS job range")
        identifier = uuid.uuid4().hex
        now = time.time()
        job: dict[str, Any] = {"id": identifier, "label": _public_label(str(label), identifier),
                              "state": "PENDING", "created_at": now, "updated_at": now,
                              "owner": self._owner, "commands": validated,
                              "commands_count": len(validated), "completed_count": 0,
                              "current_stage": None, "stage": None, "elapsed_s": 0.0,
                              "returncode": None, "error": None, "log_tail": "",
                              "peak_rss": 0, "environment": {},
                              "rss_limit": rss_limit, "timeout_s": timeout_s}
        with self._condition:
            if self._stopping or self._halted:
                raise RuntimeError("GUI job admission is stopped")
            if len(self._pending) >= MAX_PENDING:
                raise QueueFullError("GUI queue is full (16 pending jobs)")
            self._persist(job, "PENDING")
            self._jobs[identifier], self._events[identifier] = job, threading.Event()
            self._pending.append(identifier)
            self._condition.notify()
        return identifier

    @property
    def active(self) -> bool:
        with self._condition:
            return bool(self._current or self._pending or self._halted)

    def running_stages(self) -> list[str]:
        """# MỚI (QA/SEC 2026-11-29, U-07): stage of the job the worker is executing now (RUNNING or CANCELLING).

        Read from memory, not from the bounded history, so any number of newer queued/cancelled/finished records
        cannot hide it. Read-only; admission and execution are unchanged.
        """
        with self._condition:
            job = self._jobs.get(self._current) if self._current else None
            if job is None or job.get("state") not in {"RUNNING", "CANCELLING"} or not job.get("current_stage"):
                return []
            return [str(job["current_stage"])]

    def _public(self, job: dict[str, Any]) -> dict[str, Any]:
        keys = ("id", "label", "state", "created_at", "updated_at", "commands_count",
                "completed_count", "stage", "current_stage", "elapsed_s", "returncode",
                "error", "log_tail", "peak_rss", "environment")
        result = {key: job.get(key) for key in keys}
        result["environment"] = deepcopy(job.get("environment") or {})
        if job["id"] == self._current and self._stage_started is not None:
            result["elapsed_s"] = job.get("elapsed_s", 0.0) + time.monotonic() - self._stage_started
        return result

    def snapshots(self, limit: int = 50) -> list[dict[str, Any]]:
        """At most 200 recent public statuses; history reads stay bounded."""
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError("Snapshot limit must be 1 to 200")
        with self._condition:
            def entries() -> Any:
                for path in self._metadata_paths():
                    job = self._jobs.get(path.stem) or _read_metadata(path)
                    if job is not None:
                        yield self._public(job)
            return heapq.nlargest(limit, entries(), key=lambda value: float(value.get("created_at") or 0))

    def cancel(self, job_id: str) -> bool:
        """Cancel queued admission or request supervised process-tree shutdown."""
        with self._condition:
            job, event = self._jobs.get(job_id), self._events.get(job_id)
            if job is None or event is None or job["state"] in TERMINAL:
                return False
            event.set()
            job["updated_at"] = time.time()
            if job_id in self._pending:
                self._pending.remove(job_id)
                job.update(state="CANCELLED", error="CANCELLED", log_tail="CANCELLED")
                self._persist(job, "CANCELLED")
                self._jobs.pop(job_id)
                self._events.pop(job_id)
            else:
                job["state"] = "CANCELLING"
                self._persist(job)
            self._condition.notify_all()
            return True

    def retry(self, job_id: str) -> str:
        """Explicit retry starts at the first unfinished stage, preserving order."""
        if not isinstance(job_id, str) or len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
            raise ValueError("Invalid job identifier")
        with self._condition:
            old = _read_metadata(self.storage / f"{job_id}.json")
            if old is None or old.get("state") not in {"FAILED", "CANCELLED", "INTERRUPTED"}:
                raise ValueError("Only failed, cancelled, or interrupted jobs can be retried")
            commands = old["commands"][old["completed_count"]:]
            return self.submit(commands, old["label"], old["rss_limit"] / 1024 ** 3, old["timeout_s"])

    def _finish(self, job: dict[str, Any], state: str, error: str | None = None) -> None:
        job.update(state=state, error=error, updated_at=time.time())
        self._persist(job, state)

    def _run(self, job: dict[str, Any], event: threading.Event) -> None:
        for command in job["commands"]:
            with self._condition:
                if event.is_set():
                    self._finish(job, "CANCELLED", "CANCELLED")
                    return
                remaining = job["timeout_s"]
                index = 2 if command[1] == "-B" else 1
                stage = Path(command[index]).stem
                job.update(state="RUNNING", current_stage=stage, stage=stage, updated_at=time.time())
                self._persist(job, "RUNNING")
                self._stage_started = time.monotonic()
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONPATH"] = str(self.root) + os.pathsep + env.get("PYTHONPATH", "")
            try:
                from src.gui.isolated_stage import wrap_command
                _reject_reparse(self.storage.parent / "isolated_runs")
                execution_command = wrap_command(
                    command, storage=self.storage.parent / "isolated_runs",
                    ram_gb=job["rss_limit"] / 1024 ** 3, timeout_s=remaining)
            except (ValueError, PermissionError):
                # Validation failed before a supervisor or OS process existed.
                with self._condition:
                    self._stage_started = None
                    self._finish(job, "FAILED", "COMMAND_VALIDATION")
                return
            except Exception:
                with self._condition:
                    self._stage_started = None
                    self._finish(job, "FAILED", "COMMAND_PREPARATION")
                return
            with self._condition:
                # Persist the derived owned run locator before any OS process
                # can start, so a hard owner crash cannot strand nested ledgers.
                job["execution_command"] = execution_command
                job["containment"] = {"backend": WINDOWS_CONTAINMENT if os.name == "nt" else "unsupported",
                                      "owner": self._owner}
                job["termination_confirmed"] = False
                self._persist(job)
            # supervise drains bounded pipes, contains descendants, and confirms
            # an empty OS job before returning. No shell is used at any point.
            result = supervise(execution_command, rss_limit=job["rss_limit"], timeout=remaining,
                               cancel_event=event, cwd=self.root, env=env)
            with self._condition:
                self._stage_started = None
                job["elapsed_s"] += float(result.get("duration_s") or 0.0)
                job["peak_rss"] = max(job["peak_rss"], int(result.get("peak_tree_rss_bytes") or 0))
                job["returncode"] = result.get("exitcode")
                if stage == "00_check_env":
                    job["environment"] = _environment_summary(str(result.get("stdout_tail") or ""))
                category = result.get("error")
                error = category if category in PUBLIC_ERRORS else ("SUPERVISOR_ERROR" if category else None)
                job["log_tail"] = privacy.sanitize_text(
                    f"stage={stage}; outcome={error or 'EXIT'}; returncode={job['returncode']}; "
                    f"duration_s={float(result.get('duration_s') or 0):.3f}; peak_rss_bytes={job['peak_rss']}"
                ).text[-2048:]
                if result.get("termination_confirmed") is not True:
                    self._halted = True
                    self._finish(job, "BLOCKED", "UNCONFIRMED_TERMINATION")
                    return
                job["termination_confirmed"] = True
                if error or result.get("exitcode") != 0:
                    state = "CANCELLED" if error == "CANCELLED" else "FAILED"
                    try:
                        from src.gui.isolated_stage import finalize_command
                        finalize_command(execution_command, state)
                    except Exception:
                        self._finish(job, "FAILED", "LEDGER_FINALIZATION")
                        return
                    self._finish(job, state, error or "CHILD_FAILED")
                    return
                job["completed_count"] += 1
                self._persist(job, "RUNNING")
        with self._condition:
            self._finish(job, "DONE")

    def _work(self) -> None:
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._stopping or (self._pending and not self._halted))
                    if self._stopping:
                        return
                    identifier = self._pending.popleft()
                    self._current = identifier
                    job, event = self._jobs[identifier], self._events[identifier]
                try:
                    self._run(job, event)
                except Exception:
                    # No returned termination proof: stop admission, do not
                    # speculate that an exception implies an empty process tree.
                    with self._condition:
                        self._halted = True
                        self._stage_started = None
                        try:
                            self._finish(job, "BLOCKED", "SUPERVISOR_ERROR")
                        except Exception:
                            LOGGER.error("GUI persistence failed; process admission stopped")
                finally:
                    with self._condition:
                        self._current = None
                        self._jobs.pop(identifier, None)
                        self._events.pop(identifier, None)
                        self._condition.notify_all()
        finally:
            # Release cross-process admission only when the worker has stopped.
            # An unknown live tree retains its admission lock until this OS
            # process exits; a second manager must not turn uncertainty into
            # permission to spawn another memory-consuming job.
            if not self._halted:
                self._owner_lock.close()

    def close(self, timeout_s: float = 5.0) -> bool:
        """Cancel queued/running work and wait a bounded time for the worker."""
        if not math.isfinite(timeout_s) or not 0 <= timeout_s <= 60:
            raise ValueError("Shutdown wait must be 0 to 60 seconds")
        with self._condition:
            for identifier in tuple(self._jobs):
                self.cancel(identifier)
            self._stopping = True
            self._condition.notify_all()
        self._thread.join(timeout_s)
        stopped = not self._thread.is_alive()
        if stopped:
            atexit.unregister(self.close)
        return stopped
