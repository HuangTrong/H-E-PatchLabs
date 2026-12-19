"""# MỚI: Python side of the PatchLab bridge (UI action → catalog/JobManager).

Mỗi thao tác từ giao diện là một dict ``{"type", "nonce", …}``. Dispatcher chỉ
gọi API có sẵn: ``build_command`` (qua ``commands.build_job``), ``JobManager``
(submit/cancel/retry), bộ đọc manifest/artifact có giới hạn và helper YAML
canonical. Lệnh luôn đi qua bước xem trước đã che; chỉ ``submit`` với id bản xem
mới gửi job. Không có thao tác nào sửa manifest, artifact hay công thức.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from datetime import datetime
import json  # MỚI (SHUTDOWN)
import os  # MỚI (SHUTDOWN)
from pathlib import Path
import re  # MỚI (SHUTDOWN)
import secrets
import time
from typing import Any

import yaml

from src.gui import artifacts as gui_artifacts
from src.gui.patchlab import commands, intake, model
from src.utils.logger import get_logger

LOGGER = get_logger("gui.patchlab")
MAX_EVENTS = 400
MAX_TOASTS = 12
MAX_PREVIEWS = 6
MAX_TOKENS = 4000
TERMINAL = frozenset({"DONE", "FAILED", "CANCELLED", "INTERRUPTED", "BLOCKED"})
State = MutableMapping[str, Any]
ManagerGetter = Callable[[], Any]


class ActionError(ValueError):
    """User-facing validation problem; shown after redaction."""


# --------------------------------------------------------------------------- event log / toasts
def _stamp() -> str:
    now = datetime.now()
    return now.strftime("%H:%M:%S.") + f"{now.microsecond // 1000:03d}"


def _next_id(state: State) -> int:
    state["pl_seq"] = int(state.get("pl_seq", 0)) + 1
    return state["pl_seq"]


def log(state: State, level: str, message: str) -> None:
    events = list(state.get("pl_events") or [])
    events.append({"id": _next_id(state), "t": _stamp(), "lv": level, "m": model.clean_text(message, 600)})
    state["pl_events"] = events[-MAX_EVENTS:]


def toast(state: State, message: str, kind: str = "info", *, view: str | None = None, sound: str | None = None) -> None:
    toasts = list(state.get("pl_toasts") or [])
    toasts.append({"id": _next_id(state), "kind": kind, "msg": model.clean_text(message, 300), "view": view,
                   "sound": sound, "at": time.time() * 1000})
    state["pl_toasts"] = toasts[-MAX_TOASTS:]


def _reply(state: State, nonce: str, payload: Mapping[str, Any]) -> None:
    state["pl_reply"] = {"nonce": nonce, **payload}


def _rev(state: State) -> int:
    state["pl_rev"] = int(state.get("pl_rev", 0)) + 1
    return state["pl_rev"]


def _tokens(state: State) -> dict[str, Path]:
    tokens = state.get("pl_tokens")
    if not isinstance(tokens, dict):
        tokens = {}
    while len(tokens) > MAX_TOKENS:
        tokens.pop(next(iter(tokens)))
    state["pl_tokens"] = tokens
    return tokens


def _slide_names(state: State) -> dict[str, str]:
    cohort = state.get("pl_cohort_state")
    return dict(cohort.slide_names) if isinstance(cohort, model.CohortState) else {}


def _allow_names(shared: Mapping[str, str]) -> set[str]:
    """Names the user configured (shared paths) are shown; anything else is pseudonymized."""
    return model.configured_names(shared)


def shared_of(state: State, action: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Shared paths last sent by the UI (validated) over the catalog defaults."""
    incoming = action.get("shared") if action is not None and isinstance(action.get("shared"), Mapping) else None
    if incoming is not None:
        merged = commands.merged_shared(incoming)
        state["pl_shared_in"] = dict(merged)
        return merged
    return commands.merged_shared(state.get("pl_shared_in"))


# --------------------------------------------------------------------------- session lifecycle
def ensure_session(state: State) -> None:
    """Initialize once per browser session; auto-load the default manifest if present."""
    if state.get("pl_init"):
        return
    state["pl_init"] = True
    state["pl_t0"] = time.time()
    state.setdefault("pl_events", [])
    state.setdefault("pl_toasts", [])
    shared = commands.merged_shared(None)
    path = shared["slide_manifest"]
    if model.resolve_user_path(path).is_file():
        load_manifest(state, path, shared, announce=False)
    else:
        state["pl_cohort"] = model.empty_cohort(path, _rev(state))
    refresh_artifacts(state, shared)
    log(state, "INFO", f"PatchLab sẵn sàng · catalog {len(commands.catalog_payload()['stages'])} stage · JobManager cục bộ")


def load_manifest(state: State, path: str, shared: Mapping[str, str], *, announce: bool = True) -> None:
    path = str(path or "").strip()
    if not path or "\x00" in path or len(path) > 4096:
        raise ActionError("Đường dẫn manifest không hợp lệ.")
    try:
        payload, cohort = model.cohort_payload(path, shared, _rev(state))
    except ValueError as exc:
        state["pl_cohort"] = model.empty_cohort(path, _rev(state), status="error", error=model.clean_text(exc))
        for key in ("pl_cohort_state", "pl_studio", "pl_studio_cache", "pl_active"):
            state.pop(key, None)
        if announce:
            raise ActionError(f"Không tải được manifest: {exc}") from exc
        return
    state["pl_cohort"] = payload
    state["pl_cohort_state"] = cohort
    active = state.get("pl_active")
    if active not in cohort.rows:
        active = next(iter(cohort.rows), None)
    if active:
        select_slide(state, active, shared)
    else:
        for key in ("pl_studio", "pl_studio_cache", "pl_active"):
            state.pop(key, None)
    if announce:
        log(state, "INFO", f"Manifest đã tải: {payload['total']} slide ({payload['scanned']} dòng quét).")
        toast(state, f"Đã tải manifest · {payload['total']} slide", "ok", sound="ok")


def select_slide(state: State, token: str, shared: Mapping[str, str]) -> None:
    cohort = state.get("pl_cohort_state")
    row = cohort.rows.get(token) if isinstance(cohort, model.CohortState) else None
    if row is None:
        raise ActionError("Slide không còn trong manifest đã tải.")
    hits = state.get("pl_hits")
    scores = state.get("pl_scores") if isinstance(hits, Mapping) and hits.get("tok") == token else None
    payload, cache = model.studio_payload(row, shared, _rev(state), scores=scores)
    state["pl_studio"] = payload
    state["pl_studio_cache"] = cache
    state["pl_active"] = token
    for message in payload.get("errors") or []:
        log(state, "WARN", f"{payload['sid']}: {message}")


def refresh_artifacts(state: State, shared: Mapping[str, str]) -> None:
    state["pl_artifacts"] = model.artifact_groups(shared, _slide_names(state), _tokens(state), _rev(state))


def refresh_after_job(state: State) -> None:
    """A job reached a terminal state: re-read artifact-derived views."""
    shared = shared_of(state)
    cohort = state.get("pl_cohort_state")
    if isinstance(cohort, model.CohortState):
        try:
            load_manifest(state, cohort.path, shared, announce=False)
        except ActionError:
            pass
    refresh_artifacts(state, shared)


def _explain_import(state: State, job: Mapping[str, Any]) -> None:
    """# MỚI (INPUT-IMPORT): a 00c job ended without success — say why per input and reclaim its copies.

    00c's stdout is not kept by JobManager; its records (alias + fixed code) are read instead. Leftover
    copies of a killed/cancelled import (pattern-matched, owner process gone) are removed from .import_staging.
    """
    failures = intake.import_failures(float(job.get("created") or 0.0))
    for item in failures[-8:]:
        log(state, "WARN", f"00c · {item['alias']}: {item['code']} — {item['text']}")
    if failures:
        toast(state, f"Nạp input lỗi ({failures[-1]['alias']}): {failures[-1]['text']}", "err", view="runs")
    try:
        removed, freed = intake.cleanup_staging(shared_of(state))
    except OSError:
        removed = freed = 0
    if removed:
        log(state, "INFO", f"Đã dọn {removed} bản copy dở trong .import_staging ({freed / 1024 ** 3:.2f} GiB); file nguồn không bị đụng tới")


def observe_jobs(state: State, items: list[dict[str, Any]]) -> bool:
    """Log observed job transitions; True when a job newly reached a terminal state."""
    seen = state.get("pl_job_states")
    if not isinstance(seen, dict):
        seen = {}
    started = float(state.get("pl_t0") or time.time())
    terminal = False
    for job in reversed(items):
        current = (job["state"], job.get("stage"), job["done"])
        previous = seen.get(job["id"])
        seen[job["id"]] = current
        if previous is None:
            if (job.get("created") or 0) < started - 2:
                continue  # history from before this session: shown in the list, not re-logged
            previous = ("", None, 0)
        if previous == current:
            continue
        short, stage = job["short"], job.get("stage")
        if stage and stage != previous[1]:
            log(state, "INFO", f"── job {short} · {stage} ──")
        if job["state"] != previous[0]:
            if job["state"] == "DONE":
                rss = f" · peak RSS {job['rss'] / 1024 ** 3:.2f} GiB" if job.get("rss") else ""
                elapsed = f" · {job['elapsed']:.1f}s" if job.get("elapsed") is not None else ""
                log(state, "OK", f"job {short} · {job['label']} hoàn tất · {job['done']}/{job['total']} lệnh{elapsed}{rss}")
                toast(state, f"Job {job['label']} hoàn tất", "ok", view="runs", sound="ok")
            elif job["state"] in {"FAILED", "BLOCKED", "INTERRUPTED"}:
                log(state, "ERROR", f"job {short} {job['state']} · {job.get('error') or '—'} · returncode {job.get('rc')}")
                if job.get("rc") == 2 and stage == "01_build_manifest":
                    log(state, "QC", "01 thoát mã 2: manifest đã ghi nhưng có input bị từ chối — xem registry events.csv.")
                toast(state, f"Job {job['label']} {job['state']} · {job.get('error') or ''}", "err", view="runs", sound="err")
            elif job["state"] == "CANCELLED":
                log(state, "WARN", f"job {short} đã huỷ")
            elif job["state"] in {"RUNNING", "CANCELLING", "PENDING"}:
                log(state, "INFO", f"job {short} {job['state']}")
            if job["state"] in TERMINAL and previous[0] not in TERMINAL:
                terminal = True
                if job["state"] != "DONE" and job.get("stage") == "00c_import_inputs":
                    try:
                        _explain_import(state, job)
                    except Exception:  # noqa: BLE001 - an explanation must never break the job feed
                        LOGGER.exception("Could not explain a failed import job")
        elif job["done"] != previous[2]:
            log(state, "OK", f"job {short} · {job['done']}/{job['total']} lệnh xong")
    state["pl_job_states"] = seen
    return terminal


# --------------------------------------------------------------------------- handlers
def _h_load_manifest(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    shared = shared_of(state, action)
    load_manifest(state, str(action.get("path") or ""), shared)
    refresh_artifacts(state, shared)


def _h_select(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    shared = shared_of(state, action)
    token = str(action.get("tok") or "")
    cohort = state.get("pl_cohort_state")
    if action.get("refresh") and isinstance(cohort, model.CohortState):
        state["pl_active"] = token
        load_manifest(state, cohort.path, shared, announce=False)
        refresh_artifacts(state, shared)
        toast(state, "Đã đọc lại artifact từ đĩa", "ok")
        return
    select_slide(state, token, shared)


def _active_cache(state: State, token: Any) -> model.StudioCache:
    cache = state.get("pl_studio_cache")
    if not isinstance(cache, model.StudioCache) or cache.tok != token:
        raise ActionError("Slide này không còn là slide đang mở trong Studio.")
    return cache


def _h_patch(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    cache = _active_cache(state, action.get("tok"))
    index = action.get("i")
    if type(index) is not int:
        raise ActionError("Chỉ số patch không hợp lệ.")
    _reply(state, nonce, model.patch_detail(cache, index))


def _h_download(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    cache = _active_cache(state, action.get("tok"))
    exporters = {"mask": model.export_mask, "sidecar": model.export_sidecar,
                 "manifest": model.export_manifest, "contact": model.export_contact_sheet}
    exporter = exporters.get(str(action.get("what")))
    if exporter is None:
        raise ActionError("Loại xuất không hỗ trợ.")
    _reply(state, nonce, exporter(cache))


def _limits(action: Mapping[str, Any]) -> tuple[float, float]:
    limits = action.get("limits") if isinstance(action.get("limits"), Mapping) else {}
    try:
        ram = float(limits.get("ram_gb", 16.0))
        timeout = float(limits.get("timeout_s", 86400.0))
    except (TypeError, ValueError) as exc:
        raise ActionError("Giới hạn RAM/timeout phải là số.") from exc
    if not (0 < ram <= 1024) or not (0 < timeout <= 30 * 86400) or ram != ram or timeout != timeout:
        raise ActionError("Giới hạn RAM (0–1024 GB) hoặc timeout không hợp lệ.")
    return ram, timeout


def _h_preview(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    cohort = state.get("pl_cohort_state")
    rows = cohort.rows if isinstance(cohort, model.CohortState) else {}
    request = dict(action)
    request["shared"] = shared_of(state, action)
    job = commands.build_job(request, rows_by_token=rows, cohort_manifest=cohort.path if isinstance(cohort, model.CohortState) else None)
    ram, timeout = _limits(action)
    identifier = secrets.token_hex(8)
    previews = dict(state.get("pl_previews") or {})
    previews[identifier] = {"commands": [list(command) for command in job.commands], "steps": list(job.steps),
                            "label": job.label, "ram_gb": ram, "timeout_s": timeout}
    while len(previews) > MAX_PREVIEWS:
        previews.pop(next(iter(previews)))
    state["pl_previews"] = previews
    _reply(state, nonce, {"kind": "preview", "id": identifier, "label": job.label, "steps": list(job.steps),
                          "commands": [commands.safe_command(command) for command in job.commands],
                          "ram_gb": ram, "timeout_s": timeout, "notes": list(job.notes), "title": "Xem lệnh trước khi chạy"})


def _h_submit(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    previews = dict(state.get("pl_previews") or {})
    prepared = previews.pop(str(action.get("preview") or ""), None)
    if prepared is None:
        raise ActionError("Bản xem lệnh đã hết hạn — bấm tạo lệnh lại.")
    identifier = manager().submit(prepared["commands"], label=prepared["label"],
                                  ram_gb=prepared["ram_gb"], timeout_s=prepared["timeout_s"])
    state["pl_previews"] = previews
    for command in prepared["commands"][:40]:
        log(state, "CMD", "$ " + commands.safe_command(command))
    if len(prepared["commands"]) > 40:
        log(state, "CMD", f"… và {len(prepared['commands']) - 40} lệnh nữa")
    log(state, "INFO", f"job {str(identifier)[:8]} · {prepared['label']} · {len(prepared['commands'])} lệnh vào hàng đợi")
    toast(state, f"Đã tạo job {str(identifier)[:8]} — theo dõi ở Runs", "ok", view="runs", sound="sweep")
    preset = prepared.get("preset")
    if preset:  # MỚI (INPUT-IMPORT): the import scan is consumed; the shell selects the matching Runs stages
        state.pop("pl_import", None)
        state.pop("pl_import_view", None)
    _reply(state, nonce, {"kind": "submitted", "id": str(identifier), "preset": preset})


def _job_id(action: Mapping[str, Any]) -> str:
    identifier = str(action.get("id") or "")
    if len(identifier) != 32 or any(character not in "0123456789abcdef" for character in identifier):
        raise ActionError("Mã job không hợp lệ.")
    return identifier


def _h_cancel(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    identifier = _job_id(action)
    if manager().cancel(identifier):
        log(state, "WARN", f"Yêu cầu huỷ job {identifier[:8]} — supervisor dừng process tree")
        toast(state, f"Đã gửi yêu cầu huỷ job {identifier[:8]}", "info", sound="err")
    else:
        toast(state, "Job không còn chạy hoặc đã kết thúc", "info")


def _h_retry(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    identifier = _job_id(action)
    new_id = str(manager().retry(identifier))
    log(state, "INFO", f"Chạy lại job {identifier[:8]} từ bước chưa hoàn tất → job {new_id[:8]}")
    toast(state, f"Đã tạo job {new_id[:8]} (chạy lại)", "ok", view="runs", sound="sweep")


def _h_artifacts(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    refresh_artifacts(state, shared_of(state, action))


def _h_browse(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    tokens = _tokens(state)
    if action.get("tok"):
        target = tokens.get(str(action["tok"]))
        if target is None:
            raise ActionError("Mục đã hết hạn — đọc lại thư mục.")
    elif action.get("up"):
        current = state.get("pl_browse_dir")
        target = Path(current).parent if isinstance(current, Path) else model.resolve_user_path("data")
    else:
        text = str(action.get("dir") or "").strip()
        if not text or "\x00" in text:
            raise ActionError("Nhập thư mục cần đọc.")
        target = model.resolve_user_path(text)
        state["pl_browse_allow"] = sorted(model.configured_names({"dir": text}))  # names the user typed
    page = action.get("page") if type(action.get("page")) is int else 1
    state["pl_browse_dir"] = target
    allow = _allow_names(shared_of(state)) | set(state.get("pl_browse_allow") or ())
    state["pl_browser"] = model.browse_listing(target, max(1, min(page, 1000)), _slide_names(state), tokens,
                                               _rev(state), allow=allow)


def _h_inspect(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    target = _tokens(state).get(str(action.get("tok") or ""))
    if target is None:
        raise ActionError("Artifact đã hết hạn — đọc lại thư mục.")
    _reply(state, nonce, model.inspect_payload(target, _slide_names(state), _allow_names(shared_of(state))))


def _h_features(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    text = str(action.get("dir") or "").strip()
    if not text or "\x00" in text:
        raise ActionError("Nhập thư mục feature.")
    allow = _allow_names(shared_of(state)) | model.configured_names({"dir": text})
    state["pl_features"] = model.features_payload(model.resolve_user_path(text), _slide_names(state), _rev(state), allow=allow,
                                                  tokens=_tokens(state))  # SỬA (INPUT-IMPORT): row tokens for export


def _h_score(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    text = str(action.get("path") or "").strip()
    if not text or "\x00" in text:
        raise ActionError("Nhập đường dẫn score .npz.")
    k = action.get("k") if type(action.get("k")) is int else 10
    cache = state.get("pl_studio_cache")
    cache = cache if isinstance(cache, model.StudioCache) and cache.tok == action.get("tok") else None
    hits, scores = model.score_hits(model.resolve_user_path(text), k, cache, _slide_names(state), _rev(state))
    state["pl_hits"] = hits
    state["pl_scores"] = scores
    if cache is not None:
        select_slide(state, cache.tok, shared_of(state))
    matched = f" · khớp {scores['matched']} patch của slide đang mở (lớp phủ Score)" if scores else ""
    toast(state, f"Top-{k} từ {hits['label']}: {len(hits['items'])} patch{matched}", "ok", sound="ok")


def _h_config_load(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    path = str(action.get("path") or "configs/default.yaml").strip()
    previous = state.get("pl_config") or {}
    try:
        config = gui_artifacts.load_gui_config(path)
    except (ValueError, TypeError, OSError, yaml.YAMLError) as exc:
        state["pl_config"] = {"rev": _rev(state), "path": path, "text": previous.get("text", ""),
                              "error": model.clean_text(exc), "saved": None}
        raise ActionError(f"Không mở được cấu hình: {exc}") from exc
    state["pl_config"] = {"rev": _rev(state), "path": path, "error": None, "saved": None,
                          "text": yaml.safe_dump(config, allow_unicode=True, sort_keys=False)}


def _h_config_save(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    destination = str(action.get("dest") or "gui.yaml").strip()
    text = action.get("text")
    if not isinstance(text, str):
        raise ActionError("Nội dung YAML không hợp lệ.")
    previous = state.get("pl_config") or {}
    try:
        gui_artifacts.save_gui_config(destination, text)
    except (ValueError, TypeError, OSError, yaml.YAMLError) as exc:
        state["pl_config"] = {"rev": _rev(state), "path": previous.get("path", ""), "text": text,
                              "error": model.clean_text(exc), "saved": None}
        raise ActionError(f"Không lưu được YAML: {exc}") from exc
    state["pl_config"] = {"rev": _rev(state), "path": previous.get("path", ""), "text": text, "error": None,
                          "saved": model.clean_text(Path(destination).name, 80)}
    log(state, "OK", f"Đã lưu bản cấu hình GUI {Path(destination).name} (validate + atomic write)")
    toast(state, "Đã kiểm tra và lưu cấu hình bằng atomic write", "ok", sound="ok")


def _h_reset(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    for key in ("pl_previews", "pl_hits", "pl_scores", "pl_features", "pl_browser", "pl_browse_dir", "pl_shared_in",
                "pl_config", "pl_active", "pl_import", "pl_import_view"):
        state.pop(key, None)
    state["pl_tokens"] = {}
    shared = commands.merged_shared(None)
    path = shared["slide_manifest"]
    if model.resolve_user_path(path).is_file():
        load_manifest(state, path, shared, announce=False)
    else:
        for key in ("pl_cohort_state", "pl_studio", "pl_studio_cache"):
            state.pop(key, None)
        state["pl_cohort"] = model.empty_cohort(path, _rev(state))
    refresh_artifacts(state, shared)
    log(state, "INFO", "Đã đặt lại workspace giao diện (không xoá artifact hay job)")


# --------------------------------------------------------------------------- import / export (MỚI: INPUT-IMPORT)
def _h_import_scan(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    """Selection (desktop handoff, server dialog or typed paths) → 00c dry run in its own process."""
    shared = shared_of(state, action)
    mode, paths = intake.selection(action, purpose="import")
    if mode == "dest":
        raise ActionError("Lựa chọn này dành cho thư mục lưu, không phải input.")
    if not paths:
        _reply(state, nonce, {"kind": "import_cancel"})
        return
    previous = state.get("pl_import") if action.get("append") else None
    scan = intake.scan(paths, shared, previous if isinstance(previous, intake.ImportScan) else None)
    state["pl_import"] = scan
    state["pl_import_view"] = intake.import_view(scan, _rev(state))
    valid = sum(1 for unit in scan.units if not unit.get("errors"))
    log(state, "INFO", f"Quét input: {len(scan.units)} mục, {valid} hợp lệ (chỉ đọc header, chưa copy)")
    _reply(state, nonce, {"kind": "import", "id": scan.id})


def _h_import_submit(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    """Explicit route per input → catalog 00c commands → the usual masked preview (submit stays separate)."""
    scan = state.get("pl_import")
    if not isinstance(scan, intake.ImportScan) or action.get("id") != scan.id:
        raise ActionError("Danh sách input đã hết hạn — quét lại.")
    job, preset = intake.build_import(scan, action.get("units"), shared_of(state, action), bool(action.get("verify")))
    ram, timeout = _limits(action)
    identifier = secrets.token_hex(8)
    previews = dict(state.get("pl_previews") or {})
    previews[identifier] = {"commands": [list(command) for command in job.commands], "steps": list(job.steps),
                            "label": job.label, "ram_gb": ram, "timeout_s": timeout, "preset": preset}
    while len(previews) > MAX_PREVIEWS:
        previews.pop(next(iter(previews)))
    state["pl_previews"] = previews
    shown = job.commands[:12]
    _reply(state, nonce, {"kind": "preview", "id": identifier, "label": job.label, "steps": list(job.steps[:12]),
                          "commands": [commands.safe_command(command) for command in shown],
                          "more": max(0, len(job.commands) - len(shown)), "ram_gb": ram, "timeout_s": timeout,
                          "notes": list(job.notes), "title": "Xem lệnh nạp input", "preset": preset})


def _h_import_clear(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    state.pop("pl_import", None)
    state.pop("pl_import_view", None)


def _exports(state: State) -> list[intake.ExportJob]:
    return [job for job in state.get("pl_exports") or [] if isinstance(job, intake.ExportJob)]


def _export_sources(state: State, action: Mapping[str, Any], shared: Mapping[str, str]) -> tuple[list[Path], str]:
    """Server-side .h5 paths from listing tokens or a cohort row; the label is a pseudonym."""
    names, allow = _slide_names(state), _allow_names(shared)
    if action.get("row"):
        cohort = state.get("pl_cohort_state")
        row = cohort.rows.get(str(action["row"])) if isinstance(cohort, model.CohortState) else None
        if row is None:
            raise ActionError("Slide không còn trong manifest đã tải.")
        paths = model.slide_paths(row.raw_slide_id, model.shared_dirs(shared))
        if paths is None or not model.is_file(paths.h5):
            raise ActionError("Slide này chưa có file features .h5.")
        return [paths.h5], model.safe_name(paths.h5.name, names, allow)
    raw = action.get("toks") if isinstance(action.get("toks"), list) else [action.get("tok")]
    tokens = _tokens(state)
    sources: list[Path] = []
    for token in raw[: intake.MAX_EXPORT_ITEMS]:
        path = tokens.get(str(token or ""))
        if path is None:
            raise ActionError("Danh sách file đã hết hạn — đọc lại thư mục feature.")
        if path.suffix.lower() not in {".h5", ".hdf5"} or not model.is_file(path):
            raise ActionError("Chỉ xuất được file .h5/.hdf5 còn trên đĩa.")
        sources.append(path)
    if not sources:
        raise ActionError("Chưa chọn file .h5.")
    label = model.safe_name(sources[0].name, names, allow) if len(sources) == 1 else f"{len(sources)} file .h5"
    return sources, label


def _h_export_h5(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    """Byte-identical copy of features .h5 into a folder the user picked (own process, never overwrites)."""
    shared = shared_of(state, action)
    sources, label = _export_sources(state, action, shared)
    try:
        snapshots = manager().snapshots(limit=20)
    except Exception:  # noqa: BLE001 - an unreadable job store must not block a read-only copy
        snapshots = []
    # SỬA (QA/SEC 2026-11-29, U-07): the 20 newest records can hide an older RUNNING 04/04b job (e.g. behind 20
    # queued-then-cancelled jobs); the manager's in-memory current stage cannot be hidden that way. Obtaining the
    # manager stays inside the try: an unavailable manager must not block a read-only copy (REG-38).
    try:
        running = getattr(manager(), "running_stages", None)
        current = list(running()) if callable(running) else []
    except Exception:  # noqa: BLE001 - same rule as an unreadable job store
        current = []
    if intake.busy_with_features(snapshots) or any(stage in intake.BUSY_STAGES for stage in current):
        raise ActionError("Đang chạy 04/04b — chờ job xong rồi xuất .h5 (tránh chặn bước ghi atomic của stage).")
    picked = {"handoff": action.get("handoff"), "dialog": "folder" if action.get("dialog") else None,
              "paths": action.get("paths")}
    mode, chosen = intake.selection(picked, purpose="export")
    if not chosen:
        _reply(state, nonce, {"kind": "export_cancel"})
        return
    if mode == "files" or len(chosen) != 1:
        raise ActionError("Chọn đúng một thư mục đích.")
    destination = intake.check_destination(chosen[0])
    exports = _exports(state)
    if sum(1 for job in exports if job.state == "running") >= 2:
        raise ActionError("Đang có 2 lượt xuất chạy — chờ một lượt xong.")
    allow = _allow_names(shared) | model.configured_names({"dest": str(destination)})
    job = intake.start_export(sources, destination, label, allow)
    state["pl_exports"] = [*exports, job][-intake.MAX_EXPORTS:]
    log(state, "INFO", f"Xuất {label} → {job.dest_label} · {job.count} file · {job.total / 1024 ** 3:.2f} GiB (process riêng)")
    if job.cloud:
        log(state, "WARN", "Thư mục đích có vẻ được đồng bộ đám mây: bản sao sẽ rời máy theo cấu hình đồng bộ của bạn.")
        toast(state, "Thư mục đích có vẻ được đồng bộ đám mây (OneDrive/Dropbox…) — dữ liệu sẽ rời máy theo đồng bộ đó", "err")
    toast(state, f"Đang xuất {label} → {job.dest_label}", "info", view="features")
    _reply(state, nonce, {"kind": "export_started", "id": job.id})


def _h_export_cancel(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    job = next((item for item in _exports(state) if item.id == action.get("id")), None)
    if job is None or job.state != "running":
        toast(state, "Lượt xuất đã kết thúc", "info")
        return
    intake.cancel_export(job)
    log(state, "WARN", f"Đã huỷ xuất {job.label}; file tạm đã xoá, file đã copy xong được giữ")
    toast(state, f"Đã huỷ xuất {job.label}", "info", sound="err")


def poll_exports(state: State) -> bool:
    """Refresh export progress; True when an export just finished (toast + console line)."""
    finished = False
    for job in _exports(state):
        if not intake.poll_export(job):
            continue
        finished = True
        view = intake.export_view([job])[0]
        kept = f" · {view['exists']} file đã có sẵn ở đích (giữ nguyên)" if view["exists"] else ""
        if job.state == "done":
            log(state, "OK", f"Đã xuất {job.label} → {job.dest_label}: {view['copied']} file copy byte-identical{kept}")
            toast(state, f"Đã lưu {job.label} vào {job.dest_label}{kept}", "ok", sound="ok")
        else:
            log(state, "ERROR", f"Xuất {job.label} lỗi: {view['failed']} file thất bại{kept}")
            toast(state, f"Xuất {job.label} không hoàn tất ({view['failed']} file lỗi)", "err", sound="err")
    return finished


def exports_payload(state: State) -> list[dict[str, Any]]:
    return intake.export_view(_exports(state))


# --------------------------------------------------------------------------- shutdown (MỚI: SHUTDOWN 2026-11-29)
# scripts/run_gui.py gives the server it starts a one-shot request path (fresh random name per launch). Writing it
# asks that launcher to stop the whole server process tree and exit, which frees the port. Literal copy of the
# launcher's names (the launcher imports nothing from src); tests/test_gui_launcher.py locks both copies.
SHUTDOWN_ENV = "PATCHLAB_SHUTDOWN_FILE"
SHUTDOWN_NAME = re.compile(r"\.shutdown-[0-9a-f]{32}\.json")
SHUTDOWN_JOB_WAIT_S = 30.0


def shutdown_target() -> Path | None:
    """Request file of the launcher that started this server; None without a launcher or for an unexpected value."""
    raw = os.environ.get(SHUTDOWN_ENV, "").strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute() or not SHUTDOWN_NAME.fullmatch(path.name) or not path.parent.is_dir():
        return None
    return path


def _h_shutdown(state: State, action: Mapping[str, Any], nonce: str, manager: ManagerGetter) -> None:
    """Stop this GUI after the user confirmed "Tắt hệ thống" in the page.

    Bất biến: job đang chạy/chờ chỉ dừng khi người dùng đã chọn huỷ (``cancel_jobs`` là True) và chỉ qua
    ``JobManager.close`` (supervisor dừng process tree của từng job, TaskLedger ghi CANCELLED). Server và cổng do
    launcher dừng. Không đọc/ghi artifact, manifest hay công thức nào; file yêu cầu được ghi atomic (.tmp → replace)
    và ghi thử trước khi dừng bất cứ thứ gì, nên thư mục không ghi được thì không có gì bị dừng.
    """
    target = shutdown_target()
    if target is None:
        raise ActionError("GUI này không được mở bằng scripts/run_gui.py nên không tự tắt được — dừng server bằng "
                          "Ctrl+C trong terminal đang chạy nó.")
    try:
        jobs = manager()
    except Exception:  # noqa: BLE001 - a job store owned by another GUI holds no job of this server
        jobs = None
    active = bool(jobs is not None and getattr(jobs, "active", False))
    if active and action.get("cancel_jobs") is not True:
        raise ActionError("Đang có job chạy hoặc chờ — xác nhận huỷ job rồi mới tắt được.")
    cancelled = 0
    if active:
        try:
            cancelled = sum(1 for job in jobs.snapshots(limit=200) if str(job.get("state") or "") not in TERMINAL)
        except Exception:  # noqa: BLE001 - the count is informative only
            cancelled = 0
    temporary = target.with_name(target.name + ".tmp")
    record: dict[str, Any] = {"v": 1, "pid": os.getpid(), "requested_at": time.time(), "jobs_cancelled": cancelled}
    temporary.write_text(json.dumps(record), encoding="utf-8")
    stopped = True
    if jobs is not None:
        stopped = bool(jobs.close(timeout_s=SHUTDOWN_JOB_WAIT_S))
    record["jobs_stopped"] = stopped
    temporary.write_text(json.dumps(record), encoding="utf-8")
    os.replace(temporary, target)
    log(state, "WARN", f"Tắt GUI theo yêu cầu: huỷ {cancelled} job; launcher dừng server và giải phóng cổng"
        + ("" if stopped else " (worker job chưa dừng trong thời hạn — launcher dừng cả process tree)"))
    _reply(state, nonce, {"kind": "shutdown", "jobs_cancelled": cancelled, "jobs_stopped": stopped})


HANDLERS: dict[str, Callable[[State, Mapping[str, Any], str, ManagerGetter], None]] = {
    "load_manifest": _h_load_manifest, "select": _h_select, "patch": _h_patch, "download": _h_download,
    "preview": _h_preview, "submit": _h_submit, "cancel": _h_cancel, "retry": _h_retry,
    "artifacts": _h_artifacts, "browse": _h_browse, "inspect": _h_inspect, "features": _h_features,
    "score": _h_score, "config_load": _h_config_load, "config_save": _h_config_save, "reset": _h_reset,
    # MỚI (INPUT-IMPORT)
    "import_scan": _h_import_scan, "import_submit": _h_import_submit, "import_clear": _h_import_clear,
    "export_h5": _h_export_h5, "export_cancel": _h_export_cancel,
    "shutdown": _h_shutdown,  # MỚI (SHUTDOWN 2026-11-29)
}


def dispatch(state: State, action: Any, manager: ManagerGetter) -> None:
    """Run one UI action; always acknowledge it so the UI can send the next one."""
    if not isinstance(action, Mapping):
        return
    nonce = str(action.get("nonce") or "")[:64]
    if nonce and nonce == state.get("pl_ack"):
        return  # already handled (duplicate trigger delivery)
    ensure_session(state)
    kind = str(action.get("type") or "")
    try:
        handler = HANDLERS.get(kind)
        if handler is None:
            raise ActionError("Thao tác không được hỗ trợ.")
        handler(state, action, nonce, manager)
    except ActionError as exc:
        message = model.clean_text(exc)
        log(state, "WARN", message)
        toast(state, message, "err", sound="err")
        _reply(state, nonce, {"kind": "error", "error": message})
    except (ValueError, TypeError, OSError, RuntimeError, KeyError, yaml.YAMLError) as exc:
        message = model.clean_text(exc)
        log(state, "ERROR", message)
        toast(state, message, "err", sound="err")
        _reply(state, nonce, {"kind": "error", "error": message})
    except Exception:  # noqa: BLE001 - the shell must stay responsive
        LOGGER.exception("PatchLab action failed")
        log(state, "ERROR", f"Thao tác {kind} lỗi ngoài dự kiến")
        toast(state, "Thao tác lỗi ngoài dự kiến — xem log server", "err", sound="err")
        _reply(state, nonce, {"kind": "error", "error": "Lỗi ngoài dự kiến"})
    finally:
        state["pl_ack"] = nonce


def build_payload(state: State, manager: ManagerGetter) -> dict[str, Any]:
    """Everything the shell renders on this run (privacy-safe, bounded)."""
    ensure_session(state)
    try:
        jobs = model.jobs_payload(manager().snapshots(limit=50))
    except Exception as exc:  # noqa: BLE001 - a locked/broken job store must not hide the UI
        jobs = {"t": time.time(), "items": [], "active": False}
        if not state.get("pl_manager_warned"):
            state["pl_manager_warned"] = True
            log(state, "ERROR", f"JobManager không khởi động được: {exc}")
            if "owns this storage directory" in str(exc):  # SỬA (INPUT-IMPORT): owner lock held elsewhere
                log(state, "WARN", "Hàng đợi job data/gui/jobs đang thuộc một GUI khác. Đóng GUI đó rồi khởi động lại "
                                   "GUI này; muốn chạy song song thì đặt PATCHLAB_JOB_STORAGE tới thư mục job riêng.")
                toast(state, "Một GUI khác đang giữ hàng đợi job — đóng GUI đó rồi khởi động lại (xem Console)", "err")
            else:
                toast(state, "JobManager không khởi động được — xem Console", "err")
    observe_jobs(state, jobs["items"])
    if state.pop("pl_refresh", False):
        refresh_after_job(state)
    poll_exports(state)  # MỚI (INPUT-IMPORT)
    return {
        "schema": "patchlab.v1",
        "actions": sorted(HANDLERS),  # MỚI (INPUT-IMPORT): the shell only sends action types listed here
        "ack": state.get("pl_ack"),
        "reply": state.get("pl_reply"),
        "toasts": list(state.get("pl_toasts") or []),
        "events": list(state.get("pl_events") or []),
        # SỬA (SHUTDOWN): "shutdown" = a launcher can stop this server (scripts/run_gui.py set the request path).
        "env": {**model.env_info(), "tk": intake.tk_available(), "shutdown": shutdown_target() is not None},
        "taxonomy": model.status_taxonomy(),
        "catalog": commands.catalog_payload(),
        "shared": {"defaults": commands.shared_defaults(), "labels": commands.SHARED_LABELS},
        "limits": {"ram_gb": 16.0, "timeout_s": 86400.0},
        "cohort": state.get("pl_cohort"),
        "studio": state.get("pl_studio"),
        "jobs": jobs,
        "artifacts": state.get("pl_artifacts"),
        "browser": state.get("pl_browser"),
        "features": state.get("pl_features"),
        "hits": state.get("pl_hits"),
        "config": state.get("pl_config"),
        "import": state.get("pl_import_view"),  # MỚI (INPUT-IMPORT): sanitized scan (pseudonyms, numbers)
        "exports": exports_payload(state),  # MỚI (INPUT-IMPORT): .h5 copy progress
    }
