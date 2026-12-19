"""# SỬA (P15): stage execution and explicit technical registry dispatch.

Each real job uses the shared Windows Job Object supervisor and a fresh
process tree, including loader descendants. Cleanup confirms an empty job
before returning. Raw bounded capture tails are discarded at the wrapper
boundary; public results contain only categories and numeric telemetry.

Legacy P14 stub declarations remain available. Registry dispatch uses explicit
per-job parameters and measured admission budgets; production stays gated
pending dependencies and independent review. No scientific computation here.
"""

from __future__ import annotations

import argparse
from itertools import islice
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, TYPE_CHECKING

if TYPE_CHECKING:
    from src.kernel.pipeline_kernel import TaskNode

from src.utils import privacy

# --------------------------------------------------------------------------- errors


class StageWrapperError(RuntimeError):
    """Infrastructure failure of stage wrapper.

    MUST NOT be confused with a stage execution failure.
    Examples: executable missing, permission error, Popen error, python executable missing.
    Raised, not returned.
    """

    pass


# --------------------------------------------------------------------------- privacy helper (delegates to privacy.py — single source of truth)


def _sanitize_for_ledger(raw: str) -> str:
    """Scrub identifiers from text going into the ledger.

    Delegates to ``privacy.sanitize_text`` (single source of truth for the
    redaction pattern list) instead of duplicating a weaker regex set.
    """
    if not isinstance(raw, str):
        return str(raw)
    return privacy.sanitize_text(raw).text


def _truncate_utf8_or_safe_string(raw: str, max_chars: int = 500) -> str:
    """Truncate to max_chars characters."""
    if len(raw) <= max_chars:
        return raw
    return raw[:max_chars] + "…"


def _safe_record_value(raw: Any, max_chars: int = 500) -> str:
    """Convert a value to string, sanitize it, then truncate."""
    return _truncate_utf8_or_safe_string(
        _sanitize_for_ledger(str(raw) if raw is not None else ""),
        max_chars=max_chars,
    )


# --------------------------------------------------------------------------- bounded capture


def _read_stream_tail(stream: Any, max_bytes: int, result: list[str]) -> None:
    """Continuously drain ``stream`` to EOF, keeping the last ``max_bytes`` chars.

    Runs as a daemon reader thread so the pipe is drained *while* the child
    process is still running (avoids pipe-full deadlock and false timeouts on
    noisy stages). Never raises — appends the final tail to ``result``.
    """
    parts: list[str] = []
    total = 0
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            parts.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                combined = "".join(parts)
                if len(combined) > max_bytes:
                    combined = combined[-max_bytes:]
                parts = [combined]
                total = len(combined)
    except Exception:
        pass
    finally:
        result.append("".join(parts))


def _start_reader_threads(
    proc: subprocess.Popen, max_bytes: int
) -> tuple[list[threading.Thread], list[str], list[str]]:
    """Start two daemon reader threads (stdout + stderr) BEFORE ``proc.wait()``.

    Returns (threads, stdout_result, stderr_result). Callers MUST ``join`` the
    threads (with a bounded timeout) after the child exits or is killed.
    """
    stdout_result: list[str] = []
    stderr_result: list[str] = []
    threads: list[threading.Thread] = []
    for stream, result in ((proc.stdout, stdout_result), (proc.stderr, stderr_result)):
        if stream is None:
            result.append("")
            continue
        thread = threading.Thread(
            target=_read_stream_tail, args=(stream, max_bytes, result), daemon=True
        )
        thread.start()
        threads.append(thread)
    return threads, stdout_result, stderr_result


def _bounded_capture(proc: subprocess.Popen, max_bytes: int = 1000) -> tuple[str, str]:
    """Read stdout/stderr with bounded memory via daemon reader threads.

    Does NOT use communicate() — that buffers the ENTIRE output which can
    cause OOM on noisy stages. Instead, two daemon reader threads drain each
    stream in 4KB chunks and keep only the last ``max_bytes`` characters.

    Returns (stdout_tail, stderr_tail) — each at most ``max_bytes`` chars.
    """
    threads, stdout_result, stderr_result = _start_reader_threads(proc, max_bytes)
    for thread in threads:
        thread.join()
    return (
        stdout_result[0] if stdout_result else "",
        stderr_result[0] if stderr_result else "",
    )


# --------------------------------------------------------------------------- core wrapper


def run_stage_with_isolation(
    stage: str,
    slide_id: str | None,
    task_id: str,
    script_path: str,
    cli_args: list[str],
    timeout_s: int = 3600,
    ram_limit_mb: int | None = None,
    feature_dir: str | None = None,
) -> dict[str, Any]:
    """# SỬA (P15): shared Job Object supervisor with confirmed tree cleanup."""
    from src.kernel.process_supervisor import supervise
    if not Path(script_path).is_file():
        raise StageWrapperError("Stage script missing")
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    try:
        result = supervise([sys.executable, '-B', str(Path(script_path).resolve()), *cli_args],
                           rss_limit=int((8192 if ram_limit_mb is None else ram_limit_mb)*1024**2),
                           timeout=timeout_s, env=env)
    except OSError as exc:
        raise StageWrapperError(type(exc).__name__) from exc
    result.pop('stdout_tail', None)
    result.pop('stderr_tail', None)
    return dict(result, task_id=task_id, status='failed' if result['error'] else 'done', detail='')


# --------------------------------------------------------------------------- stage -> script mapping

_ROOT_DIR = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _ROOT_DIR / "scripts"

SCRIPT_MAP: dict[str, str] = {
    "01": str(_SCRIPTS_DIR / "01_build_manifest.py"),
    "02": str(_SCRIPTS_DIR / "02_tissue_mask.py"),
    "03": str(_SCRIPTS_DIR / "03_extract_patches.py"),
    "03b": str(_SCRIPTS_DIR / "03b_ingest_prepped_patches.py"),
    "04": str(_SCRIPTS_DIR / "04_extract_features.py"),
    "04b": str(_SCRIPTS_DIR / "04b_extract_vlm_from_coords.py"),

}


# SỬA (P14): Source-route declarations are importable and production stays gated.
FRONTEND_STAGES = frozenset(SCRIPT_MAP)


def build_route_tasks(stages: Iterable[str], jobs: Iterable[Mapping[str, Any]]) -> Iterator[TaskNode]:
    """Yield bounded declarations; edges use declared source routes, never files.

    P14 validates orchestration with stubs. Real stage CLI arguments and
    artifact validators are deliberately gated until P15.
    """
    from src.kernel.pipeline_kernel import TaskNode
    from src.kernel.scheduler import SchedulerConfigurationError
    stages = tuple(islice(stages, 7))
    if not stages or len(stages) > 6 or len(set(stages)) != len(stages):
        raise SchedulerConfigurationError('Declare 1..6 distinct frontend stages')
    if any(stage not in FRONTEND_STAGES or not Path(SCRIPT_MAP[stage]).is_file() for stage in stages):
        raise SchedulerConfigurationError('Unknown or unavailable frontend stage')
    for job in jobs:
        route = job.get('route')
        chains = {'wsi': ('01', '02', '03', '04'), 'prepped': ('03b', '04'), 'external_h5': ()}
        if route not in chains:
            raise SchedulerConfigurationError('Explicit source route required')
        chain = chains[route]
        if any(s not in (*chain, '04b') for s in stages):
            raise SchedulerConfigurationError('Stage incompatible with source route')
        source = job.get('input')
        if not source:
            raise SchedulerConfigurationError('Source input must be declared explicitly')
        image = job.get('image_input')
        if '04b' in stages and (not image or not job.get('image_provenance')):
            raise SchedulerConfigurationError('04b requires explicit image provenance')
        if route == 'external_h5' and job.get('feature_image_provenance') != job.get('image_provenance'):
            raise SchedulerConfigurationError('External feature/image provenance mismatch')
        job_id = str(job['job_id'])
        for stage in stages:
            parents = ()
            if stage in chain and chain.index(stage):
                parents = (chain[chain.index(stage)-1],)
            elif stage == '04b' and chain:
                parents = ('04', '03' if route == 'wsi' else '03b')
            if any(parent not in stages for parent in parents):
                raise SchedulerConfigurationError('Missing source-route predecessor')
            inputs = [Path(source)] if stage == (chain[0] if chain else '04b') else []
            if stage == '04b':
                inputs.append(Path(image))
            yield TaskNode(task_id=f'{job_id}:{stage}', stage=stage, slide_id=job_id,
                           fn=stub_task, inputs=inputs, gpu_required=stage in ('04', '04b'),
                           depends_on=tuple(f'{job_id}:{parent}' for parent in parents))


def stub_task(**kwargs: Any) -> dict[str, Any]:
    """Deterministic no-op, with no scientific data or child process."""
    return {'status': 'done'}


class DeterministicStageStub:
    """Importable direct-wrapper factory result; no nested multiprocessing."""
    def __call__(self, *, stage: str, slide_id: str | None, task_id: str,
                 timeout_s: float, ram_limit_mb: int,
                 cancel_event: threading.Event, deadline: float) -> dict[str, Any]:
        return {'status': 'cancelled' if cancel_event.is_set() or time.monotonic() >= deadline else 'done'}


def _make_stage_wrapper_fn(feature_dir: str, *, stub: bool = False) -> DeterministicStageStub:
    """P14 must not silently enable real stages with incomplete CLI contracts."""
    if not stub:
        raise StageWrapperError('Production dispatcher is gated until P15; select --stub for P14')
    return DeterministicStageStub()


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Frontend DAG scheduler (P14 deterministic stubs)')
    parser.add_argument('--stages')
    parser.add_argument('--slide-ids')
    parser.add_argument('--feature-dir')
    parser.add_argument('--ram-budget-mb', type=int, required=True)
    parser.add_argument('--vram-budget-mb', type=int, required=True)
    parser.add_argument('--max-concurrent-slides', type=int, required=True)
    parser.add_argument('--timeout-s', type=float, default=3600)
    parser.add_argument('--ledger-path', required=True)
    parser.add_argument('--max-workers', type=int)
    parser.add_argument('--gpu-tokens', type=int, default=1)
    parser.add_argument('--queue-maxsize', type=int, default=8)
    parser.add_argument('--stub', action='store_true')
    # MỚI: registry fixture execution is explicit; production remains gated.
    parser.add_argument('--job-registry')
    parser.add_argument('--technical-fixture', action='store_true')
    parser.add_argument('--source-route', choices=('wsi', 'prepped', 'external_h5'))
    parser.add_argument('--input-path')
    parser.add_argument('--image-input')
    parser.add_argument('--image-provenance')
    parser.add_argument('--feature-image-provenance')
    return parser


def main(argv: list[str] | None = None) -> int:
    """Exit 0 full success, 1 partial, 2 configuration/infrastructure failure."""
    import json
    from src.kernel.pipeline_kernel import Dispatcher, ResourceBudget
    args = _build_cli_parser().parse_args(argv)
    dispatcher = None
    try:
        budget = ResourceBudget(ram_mb=args.ram_budget_mb, vram_mb=args.vram_budget_mb,
                                max_workers=args.max_workers if args.max_workers is not None else args.max_concurrent_slides,
                                max_concurrent_slides=args.max_concurrent_slides,
                                max_concurrent_gpu_tasks=args.gpu_tokens, queue_maxsize=args.queue_maxsize)
        if args.job_registry:
            from src.kernel.registry_dispatch import RegistryStageRunner, registry_tasks
            if args.stub or args.slide_ids or args.stages:
                raise StageWrapperError('Registry dispatch cannot mix ID lists or stubs')
            wrapper = RegistryStageRunner(args.job_registry, technical_fixture=args.technical_fixture)
        else:
            if not args.stages or not args.slide_ids:
                raise StageWrapperError('Legacy stub stage/slide declarations required')
            wrapper = _make_stage_wrapper_fn(args.feature_dir, stub=args.stub)
        dispatcher = Dispatcher(budget, ledger_path=args.ledger_path, timeout_s=args.timeout_s,
                                stage_wrapper_fn=wrapper)
        dispatcher.start()
        jobs = (dict(job_id=sid, route=args.source_route, input=args.input_path,
                     image_input=args.image_input, image_provenance=args.image_provenance,
                     feature_image_provenance=args.feature_image_provenance)
                for sid in (args.slide_ids or '').split(',') if sid)
        declarations = registry_tasks(args.job_registry) if args.job_registry else build_route_tasks(args.stages.split(','), jobs)
        dispatcher.enqueue_many(declarations)
        dispatcher.wait()
        dispatcher.shutdown()
        summary = dispatcher.summary()
        print(json.dumps(summary))
        return summary['exit_code']
    except KeyboardInterrupt:
        if dispatcher is not None:
            dispatcher.cancel()
        return 130
    except Exception as exc:
        # Identifiers/paths from exception text must not enter the public CLI.
        print(f'Orchestration failure: {type(exc).__name__}', file=sys.stderr)
        return 2
    finally:
        if dispatcher is not None:
            dispatcher.shutdown()


if __name__ == '__main__':
    sys.exit(main())
