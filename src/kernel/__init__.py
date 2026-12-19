"""Pipeline kernel: process-isolated task orchestration + streaming I/O.

PHIÊN 1 -- chỉ tạo nền tảng dùng chung. KHÔNG import/sửa bất kỳ stage
nghiệp vụ nào (00-14). KHÔNG tái tạo hay thay đổi bất kỳ công thức toán
học nào từ các script hiện có -- package này thuần tuý là orchestration
và I/O plumbing (streaming chunk, task DAG, process isolation, ledger).

Public surface:
    from src.kernel.streaming import (
        RowChunk, get_h5_shape, iter_h5_chunks, stream_h5_to_h5,
    )
    from src.kernel.pipeline_kernel import (
        TaskNode, ResourceBudget, PipelineKernel, WorkerSupervisor,
        BackpressureController, GpuTokenPool, WorkerResult,
        BaselineGuard, BaselineOrderViolation, TaskTooLargeError,
    )
    from src.kernel import task_ledger

Bất biến giữ nguyên (xem PROJECT INSTRUCTIONS mục 2):
    - schema.py không bị sửa, không bị import lại dưới tên khác.
    - gpu.py không bị sửa; pattern OOM-backoff/chunking trong gpu.py chỉ
      được THAM KHẢO, không copy nguyên khối.
    - Không có `handle["features"][:]` hay tải nguyên WSI vào RAM ở đâu
      trong package này.
"""

from __future__ import annotations
