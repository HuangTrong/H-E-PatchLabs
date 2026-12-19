"""Microkernel control plane + event plane (backpressure) + process-isolated
worker supervision.

Bất biến bắt buộc (PROJECT INSTRUCTIONS mục 2, 3)
--------------------------------------------------
* **Process isolation**: mỗi task (slide/job) chạy trong MỘT OS PROCESS
  riêng, mở bằng ``multiprocessing.Process`` (spawn context).
  ``ThreadPoolExecutor``/``ProcessPoolExecutor`` dùng chung worker cho
  nhiều task KHÔNG được dùng ở đây và KHÔNG thoả điều kiện isolation --
  ``WorkerSupervisor.run_task`` luôn spawn một process mới cho một
  task_id, join/terminate process đó, rồi mới xử lý task tiếp theo (hoặc
  restart CHÍNH task đó trong một process MỚI, không tái sử dụng process
  cũ).
* **Backpressure**: mọi hàng đợi (``BackpressureController``) đều bounded
  (``maxsize`` bắt buộc); ``put()`` block khi đầy -- producer KHÔNG được
  tiếp tục cấp phát dữ liệu vô hạn khi consumer chậm.
* **GPU token thật**: ``GpuTokenPool`` dùng ``multiprocessing.BoundedSemaphore``
  thật; một task không acquire được token trong ``timeout`` thì KHÔNG chạy
  (không có đường vòng "log GPU busy rồi chạy tiếp").
* **Baseline trước khi sửa engine**: ``BaselineGuard.verify_baseline_precedes``
  raise ``BaselineOrderViolation`` nếu chưa có
  ``data/reports/benchmark_baseline.json`` hoặc nếu baseline được ghi SAU
  mốc thời gian modification -- không có baseline hợp lệ thì không được
  coi là đã tối ưu hoá đúng quy trình.
* **Không thay đổi công thức**: module này KHÔNG chứa bất kỳ phép tính
  khoa học nào của pipeline (Otsu, ECDF, MIL, KM, ...). Nó chỉ điều phối
  việc GỌI ``TaskNode.fn`` do caller cung cấp, trong một process riêng, và
  ghi lại kết quả/trạng thái. Nếu ``fn`` tính đúng thì kernel không làm gì
  thay đổi con số đó.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import queue as _queue_module
import re
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Full
from threading import BoundedSemaphore
from typing import Any, Callable, Iterable

from src.kernel import task_ledger
from src.utils import privacy

LOGGER = logging.getLogger("kernel.pipeline_kernel")
# MỚI (PB-015, P15 review F2): workspace salt, as the P13 ledger; never the current directory.
_SALT_ROOT = Path(__file__).resolve().parents[2]


def _alias(task_id: str) -> str:
    """# MỚI (PB-015): keyed alias of a task id for logs/errors (prefix of its P13 ledger key)."""
    return privacy.pseudonymize(task_id, salt=privacy.get_salt(_SALT_ROOT), prefix="TASK", length=12)

DEFAULT_BASELINE_PATH = Path("data/reports/benchmark_baseline.json")


# ============================================================= task model


@dataclass
class TaskNode:
    """Một đơn vị công việc: thường là "chạy stage X cho slide Y".

    ``fn`` PHẢI picklable (hàm cấp module, không phải lambda/closure) vì
    nó được gửi sang tiến trình con qua ``multiprocessing``. ``kwargs``
    cũng phải picklable với cùng lý do.
    """

    task_id: str
    stage: str
    slide_id: str
    fn: Callable[..., Any]
    inputs: list[Path] = field(default_factory=list)
    outputs: list[Path] = field(default_factory=list)
    ram_estimate_mb: float = 0.0
    vram_estimate_mb: float = 0.0  # S10: GPU VRAM estimate per task
    gpu_required: bool = False
    can_split_flag: bool = False
    split_fn: Callable[["TaskNode"], tuple["TaskNode", "TaskNode"]] | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)
    # MỚI (P14): Explicit generation-local predecessors and P13 resume proof.
    depends_on: tuple[str, ...] = ()
    resume_proof: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.ram_estimate_mb < 0:
            raise ValueError(f"ram_estimate_mb must be >= 0, got {self.ram_estimate_mb}")
        if self.vram_estimate_mb < 0:
            raise ValueError(f"vram_estimate_mb must be >= 0, got {self.vram_estimate_mb}")

    def inputs_ready(self) -> bool:
        return all(Path(p).exists() for p in self.inputs)


@dataclass
class ResourceBudget:
    """Trần tài nguyên host/cluster dùng cho binary admission + backpressure."""

    ram_mb: float = 8192.0
    vram_mb: float = 8192.0
    max_workers: int = 4
    max_concurrent_slides: int = 4
    max_concurrent_gpu_tasks: int = 1
    queue_maxsize: int = 8
    ram_safety_margin_mb: float = 512.0
    vram_safety_margin_mb: float = 256.0


class TaskTooLargeError(RuntimeError):
    """Task vượt ngân sách và không thể tách thêm."""


# ============================================================= backpressure


class BackpressureController:
    """Hàng đợi producer/consumer BOUNDED: producer bị block (không tích
    trữ dữ liệu vô hạn trong RAM) khi hàng đợi đầy tới ``maxsize``.

    Mặc định dùng ``multiprocessing.Queue`` để hoạt động xuyên qua ranh
    giới OS-process mà module này yêu cầu; ``use_process_queue=False``
    dùng ``queue.Queue`` trong-process cho các trường hợp không cần vượt
    ranh giới process.
    """

    def __init__(self, maxsize: int, use_process_queue: bool = True) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self._queue: Any = mp.Queue(maxsize=maxsize) if use_process_queue else _queue_module.Queue(maxsize=maxsize)

    def put(self, item: Any, timeout: float | None = None) -> None:
        """Block (hoặc raise ``queue.Full`` sau ``timeout``) khi đầy -- ĐÂY
        CHÍNH LÀ backpressure: producer không được tiếp tục cấp phát."""
        self._queue.put(item, block=True, timeout=timeout)

    def get(self, timeout: float | None = None) -> Any:
        return self._queue.get(block=True, timeout=timeout)

    def try_put(self, item: Any) -> bool:
        try:
            self._queue.put_nowait(item)
            return True
        except Full:
            return False

    def qsize(self) -> int:
        try:
            return self._queue.qsize()
        except NotImplementedError:  # pragma: no cover - macOS thiếu qsize() cho mp.Queue
            return -1


class GpuTokenPool:
    """Semaphore acquire/release THẬT, giới hạn số task GPU chạy đồng thời.

    Task không acquire được token trong ``timeout`` sẽ raise ``TimeoutError``
    và KHÔNG được chạy -- không có nhánh nào bỏ qua việc chờ token.
    """

    def __init__(self, max_concurrent_gpu_tasks: int) -> None:
        if max_concurrent_gpu_tasks < 1:
            raise ValueError("max_concurrent_gpu_tasks must be >= 1")
        self._semaphore = mp.BoundedSemaphore(max_concurrent_gpu_tasks)
        self.max_concurrent_gpu_tasks = max_concurrent_gpu_tasks

    def acquire(self, timeout: float | None = None) -> bool:
        return self._semaphore.acquire(block=True, timeout=timeout)

    def release(self) -> None:
        self._semaphore.release()

    class _Token:
        def __init__(self, pool: "GpuTokenPool", timeout: float | None) -> None:
            self._pool = pool
            self._timeout = timeout
            self._acquired = False

        def __enter__(self) -> "GpuTokenPool._Token":
            self._acquired = self._pool.acquire(timeout=self._timeout)
            if not self._acquired:
                raise TimeoutError("Could not acquire a GPU token within the timeout")
            return self

        def __exit__(self, *exc_info: Any) -> None:
            if self._acquired:
                self._pool.release()

    def token(self, timeout: float | None = None) -> "GpuTokenPool._Token":
        return GpuTokenPool._Token(self, timeout)


# ============================================================= device detection


def detect_available_device() -> str:
    """Trả về thiết bị compute khả dụng theo ưu tiên ``"cuda" → "mps" → "cpu"``.

    An toàn khi ``torch`` vắng mặt: trả ``"cpu"`` mà KHÔNG raise. Không sửa
    ``src/utils/gpu.py`` — đây là chính sách device riêng của control-plane
    kernel (C07), dùng để quyết định có gán GPU token hay chạy CPU-only.
    """
    try:
        import torch  # lazy import: môi trường CPU-only không cần torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ============================================================= process-isolated worker


def _worker_entrypoint(fn: Callable[..., Any], kwargs: dict[str, Any], result_queue: Any) -> None:
    """Chạy BÊN TRONG tiến trình con. Xử lý đúng MỘT task rồi thoát -- không
    có vòng lặp nhận thêm việc, nên một process không bao giờ xử lý 2 slide."""
    try:
        result = fn(**kwargs)
        result_queue.put({"ok": True, "result": result, "pid": os.getpid()})
    except MemoryError as exc:
        result_queue.put({"ok": False, "error": "MemoryError", "detail": str(exc), "pid": os.getpid()})
    except Exception as exc:  # noqa: BLE001 - phải báo cáo MỌI lỗi, không chỉ loại đã biết
        result_queue.put({
            "ok": False,
            "error": type(exc).__name__,
            "detail": str(exc),
            "traceback": traceback.format_exc(),
            "pid": os.getpid(),
        })


@dataclass
class WorkerResult:
    task_id: str
    ok: bool
    pid: int | None
    exitcode: int | None
    duration_s: float
    error: str | None = None
    detail: str | None = None
    result: Any = None


class WorkerSupervisor:
    """Chạy mỗi task trong TIẾN TRÌNH OS RIÊNG (``multiprocessing.Process``,
    spawn context) -- một process cho một slide/job, không bao giờ dùng
    chung giữa các slide và không phải thread pool.

    Crash/timeout/OOM của một task bị CÔ LẬP: không thể làm hỏng hay chặn
    process của task khác, và luôn được ghi vào ``task_ledger`` (RUNNING ->
    FAILED -> RESTARTED -> DONE), để một slide lỗi không kéo sập cả cohort.
    """

    def __init__(
        self,
        budget: ResourceBudget,
        ledger_path: str | Path = task_ledger.DEFAULT_LEDGER_PATH,
        max_restarts: int = 1,
        timeout_s: float | None = None,
    ) -> None:
        self.budget = budget
        self.ledger_path = ledger_path
        self.max_restarts = max_restarts
        self.timeout_s = timeout_s
        self._ctx = mp.get_context("spawn")

    def run_task(self, task: TaskNode, attempt: int = 0) -> WorkerResult:
        """Spawn ĐÚNG MỘT process cho task này, đợi, ghi ledger, và restart
        (tối đa ``max_restarts`` lần) khi crash/OOM -- KHÔNG đụng tới các
        task khác đang/đã chạy."""
        task_ledger.record(task.task_id, "RUNNING", self.ledger_path, stage=task.stage,
                           slide_id=task.slide_id, attempt=attempt)

        result_queue = self._ctx.Queue(maxsize=1)
        process = self._ctx.Process(
            target=_worker_entrypoint,
            args=(task.fn, task.kwargs, result_queue),
            name=f"kernel-worker-{task.task_id}",
        )
        started = time.time()
        process.start()
        process.join(self.timeout_s)
        duration = time.time() - started

        timed_out = process.is_alive()
        if timed_out:
            process.terminate()
            process.join(5.0)

        payload: dict[str, Any] | None = None
        try:
            payload = result_queue.get_nowait()
        except Empty:
            payload = None
        finally:
            result_queue.close()
            result_queue.join_thread()

        exitcode = process.exitcode
        pid = process.pid

        if timed_out:
            outcome = WorkerResult(task.task_id, False, pid, exitcode, duration,
                                   error="Timeout", detail=f"exceeded {self.timeout_s}s")
        elif payload is not None and payload.get("ok"):
            outcome = WorkerResult(task.task_id, True, pid, exitcode, duration,
                                   result=payload.get("result"))
        elif payload is not None:
            outcome = WorkerResult(task.task_id, False, pid, exitcode, duration,
                                   error=payload.get("error"), detail=payload.get("detail"))
        else:
            # Process chết mà không kịp put() kết quả -- OOM-killed bởi OS,
            # segfault, hoặc bị terminate(). exitcode != 0 (hoặc âm trên
            # POSIX = bị kill bởi signal) là bằng chứng, không phải đoán.
            outcome = WorkerResult(task.task_id, False, pid, exitcode, duration,
                                   error="ProcessDiedNoResult",
                                   detail=f"exitcode={exitcode} (likely OOM-killed, signalled, or crashed)")

        if outcome.ok:
            task_ledger.record(task.task_id, "DONE", self.ledger_path, stage=task.stage,
                               slide_id=task.slide_id, attempt=attempt, duration_s=round(duration, 3),
                               worker_pid=pid)
            return outcome

        task_ledger.record(task.task_id, "FAILED", self.ledger_path, stage=task.stage,
                           slide_id=task.slide_id, attempt=attempt, duration_s=round(duration, 3),
                           worker_pid=pid, exitcode=exitcode, error=outcome.error, detail=outcome.detail)

        if attempt < self.max_restarts:
            task_ledger.record(task.task_id, "RESTARTED", self.ledger_path, stage=task.stage,
                               slide_id=task.slide_id, attempt=attempt + 1)
            LOGGER.warning("Task %s failed (%s); restarting in a FRESH process (attempt %d/%d)",
                          _alias(task.task_id), outcome.error, attempt + 1, self.max_restarts)  # SỬA (PB-015)
            return self.run_task(task, attempt=attempt + 1)

        LOGGER.error("Task %s failed permanently after %d attempt(s): %s",
                     _alias(task.task_id), attempt + 1, outcome.error)  # SỬA (PB-015)
        return outcome


# ============================================================= binary admission kernel


class PipelineKernel:
    """Microkernel control plane: binary admission (tách task quá tải),
    thực thi idempotent (bỏ qua task đã DONE trong ledger), dispatch qua
    process cô lập.

    S10 extensions:
    * admit() kiểm tra CẢ ram_estimate_mb VÀ vram_estimate_mb.
    * TaskTooLargeError raised khi ValueError từ split_fn (wrap rõ ràng).
    * Unsplittable task vượt budget → reject immediately.
    * Dispatcher: N worker threads + 3 tầng semaphore (slide, GPU, internal).
    * Idempotent: done + outputs exist → SKIP; done + output missing → RE-RUN.
    * Retry semantics: stage failure retryable; infra error (StageWrapperError) NOT.
    """

    def __init__(
        self,
        budget: ResourceBudget,
        ledger_path: str | Path = task_ledger.DEFAULT_LEDGER_PATH,
        timeout_s: float | None = None,
        max_retries: int = 1,
        stage_wrapper_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.budget = budget
        self.ledger_path = ledger_path
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.supervisor = WorkerSupervisor(budget, ledger_path=ledger_path, timeout_s=timeout_s)
        self.gpu_pool = GpuTokenPool(budget.max_concurrent_gpu_tasks)
        # stage_wrapper_fn: if set, only run_concurrent()/Dispatcher use it;
        # run() raises RuntimeError (legacy sequential path requires None).
        self.stage_wrapper_fn = stage_wrapper_fn
        # MỚI (P14): Concurrent caller receives an explicit reconciled exit status.
        self.last_run_summary: dict[str, Any] | None = None

    # ------------------------------------------------------------------ admission

    def admit(self, task: TaskNode) -> list[TaskNode]:
        """Binary admission: kiểm tra CẢ ram_estimate_mb VÀ vram_estimate_mb.

        Nếu task vượt ngân sách AN TOÀN và khai báo tách được, đệ quy gọi
        ``task.split_fn`` để bisect cho tới khi mọi leaf vừa ngân sách
        (hoặc hết khả năng tách). split_fn MUST make strictly smaller work
        units; nếu n_rows=1 vẫn vượt budget → raise TaskTooLargeError rõ ràng,
        KHÔNG đệ quy vô hạn.

        Nếu can_split_flag=False → split_fn MUST NOT be called.
        ValueError từ split_fn → TaskTooLargeError (wrap rõ ràng).
        """
        safe_ram = self.budget.ram_mb - self.budget.ram_safety_margin_mb
        safe_vram = self.budget.vram_mb - self.budget.vram_safety_margin_mb

        # Check both RAM and VRAM
        exceeds_ram = task.ram_estimate_mb > safe_ram
        # SỬA (P15 review F5): only a task that needs the GPU competes for VRAM. On a
        # CPU-only host (vram_mb=0) the margin makes safe_vram negative; a CPU task is
        # still admitted, a GPU task is rejected. Unchanged whenever vram_mb >= margin.
        exceeds_vram = (task.gpu_required or task.vram_estimate_mb > 0) and task.vram_estimate_mb > safe_vram

        if not exceeds_ram and not exceeds_vram:
            return [task]

        # At least one resource is over budget
        if not task.can_split_flag or task.split_fn is None:
            raise TaskTooLargeError(  # SỬA (PB-015): alias, never the raw task id
                f"Task {_alias(task.task_id)} exceeds safe budget "
                f"(RAM: {task.ram_estimate_mb:.1f} vs safe {safe_ram:.1f} MB, "
                f"VRAM: {task.vram_estimate_mb:.1f} vs safe {safe_vram:.1f} MB) "
                f"and cannot be split (can_split_flag={task.can_split_flag})."
            )

        # can_split_flag is True and split_fn exists — call it
        try:
            left, right = task.split_fn(task)
        except ValueError as exc:
            raise TaskTooLargeError(  # SỬA (PB-015): alias; the cause stays chained
                f"split_fn({_alias(task.task_id)}) raised ValueError. "
                "This task cannot be further split."
            ) from exc

        LOGGER.info(
            "Admission: splitting %s (RAM=%.1f, VRAM=%.1f) -> %s + %s",
            _alias(task.task_id), task.ram_estimate_mb, task.vram_estimate_mb,  # SỬA (PB-015)
            _alias(left.task_id), _alias(right.task_id),
        )
        return self.admit(left) + self.admit(right)

    # ------------------------------------------------------------------ legacy sequential run

    def run(self, tasks: Iterable[TaskNode]) -> list[WorkerResult]:
        """Admit + thực thi từng task, bỏ qua task đã DONE trong ledger."""
        if self.stage_wrapper_fn is not None:
            raise RuntimeError(
                "stage_wrapper_fn is set on PipelineKernel: run() is the legacy "
                "sequential path and requires stage_wrapper_fn=None. Use "
                "run_concurrent() or the Dispatcher instead."
            )
        # MỚI (PB-011): bounded close of RUNNING entries whose writer process is provably dead,
        # as Dispatcher.start does; live/unknown owners stay untouched and nothing is terminated.
        task_ledger.reconcile_stale_leases(self.ledger_path)
        results: list[WorkerResult] = []
        for task in tasks:
            for leaf in self.admit(task):
                if task_ledger.is_done(leaf.task_id, self.ledger_path, outputs=[str(p) for p in leaf.outputs]):
                    LOGGER.info("Skipping %s: already DONE in the ledger (outputs verified)", _alias(leaf.task_id))
                    continue
                if not leaf.inputs_ready():
                    missing = [str(p) for p in leaf.inputs if not Path(p).exists()]
                    # SỬA (PB-015): alias + count only; the redacted P13 record keeps the detail.
                    LOGGER.error("Task %s: %d missing input(s); skipping", _alias(leaf.task_id), len(missing))
                    task_ledger.record(leaf.task_id, "FAILED", self.ledger_path, stage=leaf.stage,
                                       slide_id=leaf.slide_id, error="MissingInputs", detail=str(missing))
                    continue

                if leaf.gpu_required:
                    with self.gpu_pool.token(timeout=None):
                        result = self.supervisor.run_task(leaf)
                else:
                    result = self.supervisor.run_task(leaf)
                results.append(result)
        return results

    # ------------------------------------------------------------------ concurrent run (S10)

    def run_concurrent(self, tasks: Iterable[TaskNode]) -> Iterable[dict[str, Any]]:
        """Run tasks using the Dispatcher with 3-tier semaphore concurrency.

        Uses the same Dispatcher + worker-thread pattern as the CLI orchestrator.
        stage_wrapper_fn must be set at construction time.
        """
        if self.stage_wrapper_fn is None:
            raise RuntimeError(
                "stage_wrapper_fn must be set on PipelineKernel for concurrent run. "
                "Use PipelineKernel(budget, stage_wrapper_fn=...) or call run() sequentially."
            )

        disp = Dispatcher(
            budget=self.budget,
            ledger_path=self.ledger_path,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            stage_wrapper_fn=self.stage_wrapper_fn,
        )
        # SỬA (P14): Durable iterable ingestion, full DAG barrier, paged results.
        disp.start()
        try:
            disp.enqueue_many(tasks)
            disp.wait()
        finally:
            disp.shutdown(wait_s=120.0)
            self.last_run_summary = disp.summary()
        return disp.get_results()

    # ------------------------------------------------------------------ concurrent Dispatcher (S10)


# SỬA (P14): Keep the public import path; disk-backed dispatcher is isolated.
from src.kernel.scheduler import Dispatcher


# ============================================================= baseline ordering guard


class BaselineOrderViolation(RuntimeError):
    """Raise khi engine bị sửa/thay thế mà chưa có baseline hợp lệ đứng trước."""


# MỚI: One explicit grammar on every supported runtime (3.10 fromisoformat is narrower
# than 3.11+). RFC 3339 / ISO 8601 extended or basic date-time, 'T'/'t'/space
# separator, minutes and seconds optional, any fraction digits (truncated to
# microseconds), mandatory zone Z/z, +-HH, +-HHMM or +-HH:MM. Naive times are refused.
_ISO_TIMESTAMP = re.compile(
    r"(?P<Y>\d{4})(?P<ds>-?)(?P<M>\d{2})(?P=ds)(?P<D>\d{2})[Tt ]"
    r"(?P<h>\d{2})(?:(?P<ts>:?)(?P<m>\d{2})(?:(?P=ts)(?P<s>\d{2})(?:[.,](?P<f>\d+))?)?)?"
    r"(?P<tz>[Zz]|(?P<sign>[+-])(?P<oh>\d{2})(?::?(?P<om>\d{2}))?)", re.ASCII)


def _parse_iso_timestamp(text: str) -> float:
    """# MỚI: Timezone-aware ISO text -> Unix seconds; ValueError otherwise."""
    from datetime import datetime, timedelta, timezone
    match = _ISO_TIMESTAMP.fullmatch(text)
    if match is None:
        raise ValueError("Timestamp must be ISO-8601 with an explicit timezone")
    g = match.groupdict()
    offset = timedelta(0)
    if g["sign"]:
        hours, minutes = int(g["oh"]), int(g["om"] or 0)
        if hours > 23 or minutes > 59:
            raise ValueError("Invalid timezone offset")
        offset = timedelta(hours=hours, minutes=minutes) * (-1 if g["sign"] == "-" else 1)
    micro = int((g["f"] or "")[:6].ljust(6, "0"))
    return datetime(int(g["Y"]), int(g["M"]), int(g["D"]), int(g["h"]), int(g["m"] or 0),
                    int(g["s"] or 0), micro, tzinfo=timezone(offset)).timestamp()


@dataclass
class BaselineGuard:
    """Ép buộc: ``benchmark_baseline.json`` (đo bằng engine CŨ) PHẢI tồn
    tại và được ghi TRƯỚC bất kỳ lần sửa/thay thế engine nào.
    """

    baseline_path: Path | str | None = DEFAULT_BASELINE_PATH

    def __post_init__(self) -> None:
        """# SỬA: None selects the legacy default; never discover another baseline."""
        self.baseline_path = Path(DEFAULT_BASELINE_PATH if self.baseline_path is None else self.baseline_path).expanduser()

    @staticmethod
    def _timestamp(value: Any) -> float:
        """# MỚI: Accept finite Unix seconds or timezone-aware ISO timestamps."""
        import math
        if isinstance(value, bool) or value is None:
            raise ValueError("Timestamp required")
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                value = _parse_iso_timestamp(value)  # SỬA: same grammar on 3.10 and 3.14
        stamp = float(value)
        if not math.isfinite(stamp) or stamp < 0:
            raise ValueError("Invalid timestamp")
        return stamp

    @staticmethod
    def _valid_record(value: Any) -> bool:
        """# SỬA: Metrics must be nonnegative finite numbers, or explicit unknown."""
        import math
        if not isinstance(value, dict) or not isinstance(value.get("bottleneck"), str):
            return False
        def number(raw: Any, allow_none: bool = True) -> bool:
            if raw is None:
                return allow_none
            return type(raw) in (int, float) and math.isfinite(raw) and raw >= 0
        if not number(value.get("wall_time_s"), allow_none=False):
            return False
        for alternatives in (("peak_rss_mb", "peak_tree_rss_bytes"), ("peak_vram_mb", "peak_vram_bytes")):
            present = [key for key in alternatives if key in value]
            if not present or not all(number(value[key]) for key in present):
                return False
        if "throughput_items_per_s" in value:
            if not number(value["throughput_items_per_s"]):
                return False
        elif "throughput" not in value:
            return False
        if "throughput" in value:
            throughput = value["throughput"]
            if isinstance(throughput, dict):
                if "value" not in throughput or not isinstance(throughput.get("unit"), str):
                    return False
                throughput = throughput["value"]
            if not number(throughput):
                return False
        return True

    def record_baseline(
        self,
        wall_time_s: float,
        peak_rss_mb: float,
        peak_vram_mb: float | None,
        throughput_items_per_s: float,
        bottleneck: str,
        engine_name: str,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Lưu số đo hiệu năng của engine CŨ. Phải gọi TRƯỚC khi sửa code
        của engine đó."""
        payload = {
            "engine_name": engine_name,
            "wall_time_s": wall_time_s,
            "peak_rss_mb": peak_rss_mb,
            "peak_vram_mb": peak_vram_mb,
            "throughput_items_per_s": throughput_items_per_s,
            "bottleneck": bottleneck,
            "recorded_at": time.time(),
            "extra": extra or {},
        }
        # SỬA: Ownership + create-only atomic publication preserves old evidence.
        from src.utils.artifact_transactions import atomic_write_json
        if not self._valid_record(payload):
            raise ValueError("Invalid baseline metrics")
        atomic_write_json(self.baseline_path, payload)
        return self.baseline_path

    def load_baseline(self) -> dict[str, Any] | None:
        if not self.baseline_path.exists():
            return None
        try:
            value = json.loads(self.baseline_path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                return None
            self._timestamp(value.get("recorded_at"))
            records = value.get("records", [value])
            if not isinstance(records, list) or not records or not all(self._valid_record(r) for r in records):
                return None
            return value
        except (OSError, ValueError, TypeError, OverflowError):
            return None

    def verify_baseline_precedes(self, modification_timestamp: float | None = None) -> None:
        """Raise ``BaselineOrderViolation`` trừ khi baseline tồn tại VÀ được
        ghi (``recorded_at``) trước ``modification_timestamp`` một cách
        nghiêm ngặt.

        Caller nên gọi hàm này ở ĐẦU bất kỳ phiên sửa engine nào, truyền
        vào thời điểm bắt đầu sửa (hoặc để mặc định "now" chỉ để kiểm tra
        baseline đã tồn tại).
        """
        baseline = self.load_baseline()
        if baseline is None:
            raise BaselineOrderViolation(
                f"No baseline at {self.baseline_path}. Run the OLD engine and call "
                "record_baseline(...) BEFORE modifying or replacing it."
            )
        try:
            marker = self._timestamp(modification_timestamp if modification_timestamp is not None else time.time())
            recorded_at = self._timestamp(baseline.get("recorded_at"))
        except (ValueError, TypeError, OverflowError) as exc:
            raise BaselineOrderViolation("Invalid baseline/modification timestamp") from exc
        # SỬA: a baseline from the future (clock skew/fabrication) never authorizes a
        # change, whatever marker the caller passes. Tolerance: none (same-host clock).
        if recorded_at > time.time():
            raise BaselineOrderViolation(
                f"Baseline at {self.baseline_path} has recorded_at {recorded_at} in the future."
            )
        if recorded_at >= marker:
            raise BaselineOrderViolation(
                f"Baseline at {self.baseline_path} was recorded at {recorded_at}, which is AFTER "
                f"the modification marker {marker}. The baseline must be recorded using the OLD "
                "engine before it is changed."
            )
