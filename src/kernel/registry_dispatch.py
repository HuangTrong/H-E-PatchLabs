"""# MỚI (P15): explicit fixture dispatch through real stages and bounded jobs.

Production activation still requires dependency and independent-review gates.
No inference or scientific policy is implemented in this control plane.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any, Iterator

from src.kernel.job_selector import JobRegistry, output_claims, SelectorError
from src.kernel.process_supervisor import supervise

ROOT = Path(__file__).resolve().parents[2]


def registry_tasks(path: str | Path) -> Iterator[Any]:
    """Stream declarations, never place a cohort's identifiers in argv or RAM."""
    from src.kernel.pipeline_kernel import TaskNode
    from src.kernel.stage_wrapper import stub_task
    registry = JobRegistry(path)
    try:
        for key, record in registry.items():
            yield TaskNode(task_id=key, stage=record['stage'], slide_id=record['slide_id'] or key,
                           fn=stub_task, inputs=[], outputs=list(output_claims(record)),
                           ram_estimate_mb=record['ram_mb'], vram_estimate_mb=record['vram_mb'],
                           gpu_required=record['vram_mb'] > 0, depends_on=tuple(record['depends_on']))
    finally:
        registry.close()


class RegistryStageRunner:
    """Each invocation owns a fresh OS job; resources stay held through cleanup."""

    def __init__(self, path: str | Path, *, technical_fixture: bool = False) -> None:
        if not technical_fixture:
            raise SelectorError('Production gate closed: dependency/review acceptance pending')
        self.path = Path(path).resolve()

    def __call__(self, *, stage: str, slide_id: str | None, task_id: str, timeout_s: float,
                 ram_limit_mb: float, cancel_event: threading.Event, deadline: float,
                 vram_limit_mb: float = 0) -> dict[str, Any]:
        from src.kernel.stage_wrapper import SCRIPT_MAP
        registry = JobRegistry(self.path)
        try:
            record = registry.get(task_id)
        finally:
            registry.close()
        if record['stage'] != stage or (stage != '01' and record['slide_id'] != slide_id):
            raise SelectorError('Dispatcher selector mismatch')
        if ram_limit_mb != record['ram_mb'] or vram_limit_mb != record['vram_mb']:
            raise SelectorError('Reservation differs from selected job budget')
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        # Keep result path out of the immutable registry. Every attempt has its
        # own temporary directory and can remove only that directory's report.
        with tempfile.TemporaryDirectory(prefix='.p15-report-', dir=self.path.parent) as work:
            report_path = Path(work)/'result.json'
            env['HE_P15_REPORT'] = str(report_path)
            command = [sys.executable, '-B', SCRIPT_MAP[stage], '--job-registry', str(self.path), '--job-key', task_id]
            if stage == '01':
                command = [sys.executable, '-B', '-m', 'src.kernel.discovery_job', '--job-registry', str(self.path), '--job-key', task_id]
            result = supervise(command, rss_limit=int(ram_limit_mb*1024**2), timeout=timeout_s,
                               cancel_event=cancel_event, deadline=deadline, env=env, cwd=ROOT)
            # Raw tails may contain identifiers from legacy stages. Never export them.
            result.pop('stdout_tail', None)
            result.pop('stderr_tail', None)
            report = None
            if report_path.exists() and report_path.stat().st_size <= 4096:
                report = json.loads(report_path.read_text(encoding='utf-8'))
                if report.get('key') != task_id or report.get('stage') != stage:
                    raise SelectorError('Child reported another job')
                if report.get('status') != 'DONE':
                    result['error'] = result['error'] or report.get('reason', 'CHILD_FAILED')
                result.update({k: report[k] for k in ('inference_pid', 'peak_vram_bytes', 'peak_vram_reserved_bytes') if k in report})
                if result['error'] == 'CHILD_FAILED':
                    result['error'] = report.get('reason', 'CHILD_FAILED')
            elif result['error'] is None:
                result['error'] = 'CHILD_RESULT_MISSING'
            result.update(task_id=task_id, status=('cancelled' if result['error'] == 'CANCELLED' else
                                                 'failed' if result['error'] else 'done'))
            return result
