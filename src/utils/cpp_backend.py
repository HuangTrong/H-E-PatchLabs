"""MỚI: Lazy, capability-gated native dispatch with immutable worker generations.

No scientific module is approved by discovery alone. Fallback is allowed only
before native execution; execution failures never replay against Python.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import sysconfig
from threading import RLock
from types import MappingProxyType
from typing import Any, Callable, Mapping

from src.utils.logger import get_logger

LOGGER = get_logger("cpp_backend")
MODULES = ("hdf5_stream", "knn", "heatmap", "wsi_tile", "spatial_index", "memguard",
           "mask_resample")  # SỬA (P09 F-09): + mask_resample (quarantined until a reviewed capability)


class BackendUnavailable(RuntimeError):
    """Requested capability has no approved, compatible native implementation."""


class WorkerRestartRequired(RuntimeError):
    """A loaded native binary was replaced; start a fresh worker process."""


class NativeExecutionError(RuntimeError):
    """Native execution failed and was deliberately not retried in Python."""


@dataclass(frozen=True)
class Capability:
    """An explicit per-binary parity approval, normally supplied by owning stage."""

    functions: frozenset[str]
    sha256: str
    evidence: str


@dataclass(frozen=True)
class LoadedNative:
    module: Any
    sha256: str
    generation: str


_PINNED: dict[str, tuple[Path, str, Any]] = {}
_DLL_HANDLES: list[Any] = []
_LOAD_LOCK = RLock()


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class NativeFileLoader:
    """Load only this interpreter's exact extension suffix, never mutate sys.path."""

    def __init__(self, lib_dir: str | Path) -> None:
        self.lib_dir = Path(lib_dir).resolve()

    def __call__(self, name: str, expected_sha256: str | None = None) -> LoadedNative:
        if name not in MODULES:
            raise BackendUnavailable("unknown native module")
        module_name = f"pipeline_{name}"
        path = self.lib_dir / f"{module_name}{sysconfig.get_config_var('EXT_SUFFIX')}"
        with _LOAD_LOCK:
            pinned = _PINNED.get(module_name)
            if pinned and (pinned[0] != path or not path.is_file() or _digest(path) != pinned[1]):
                raise WorkerRestartRequired(f"{name}: binary generation changed; restart worker")
            if pinned:
                if expected_sha256 is not None and pinned[1] != expected_sha256:
                    raise BackendUnavailable(f"{name}: binary not covered by parity evidence")
                return LoadedNative(pinned[2], pinned[1], pinned[1])
            if not path.is_file():
                raise BackendUnavailable(f"{name}: binary missing for current ABI")
            digest = _digest(path)
            if expected_sha256 is not None and digest != expected_sha256:
                raise BackendUnavailable(f"{name}: binary not covered by parity evidence")
            # An externally loaded extension cannot be safely adopted or reloaded.
            if module_name in sys.modules:
                raise WorkerRestartRequired(f"{name}: already loaded outside this worker generation")
            dll_handle = os.add_dll_directory(str(self.lib_dir)) if sys.platform == "win32" else None
            try:
                spec = importlib.util.spec_from_file_location(module_name, path)
                if spec is None or spec.loader is None:
                    raise BackendUnavailable(f"{name}: no extension loader")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                # Pin even before metadata validation; unsafe native unload is forbidden.
                _PINNED[module_name] = (path, digest, module)
                sys.modules[module_name] = module
                if dll_handle is not None:
                    _DLL_HANDLES.append(dll_handle)
                    dll_handle = None
                if _digest(path) != digest:
                    raise WorkerRestartRequired(f"{name}: binary changed during load; restart worker")
                return LoadedNative(module, digest, digest)
            finally:
                if dll_handle is not None:
                    dll_handle.close()


class BackendRouter:
    """Dispatch one whole call, with bounded provenance (one record per module)."""

    def __init__(self, *, loader: Callable[[str], LoadedNative] | None = None,
                 capabilities: Mapping[str, Capability] | None = None) -> None:
        self.loader = loader if loader is not None else NativeFileLoader(Path(__file__).parents[1] / "cpp/lib")
        # Empty by default until P18-P21 establish each module's scientific parity.
        self.capabilities = MappingProxyType(dict(capabilities or {}))
        self._records: dict[str, dict[str, Any]] = {}
        self._lock = RLock()

    def _record(self, name: str, **values: Any) -> None:
        with self._lock:
            self._records[name] = values

    def resolve(self, name: str, function: str, engine: str) -> Callable[..., Any] | None:
        """Validate before any callable runs; python never discovers/imports native."""
        if engine not in {"auto", "python", "cpp"}:
            raise ValueError("engine must be auto, python, or cpp")
        if name not in MODULES:
            raise ValueError("unknown module")
        if engine == "python":
            self._record(name, backend="python-fallback", reason="python requested", function=function)
            return None
        reason = "parity capability quarantined"
        try:
            capability = self.capabilities.get(name)
            if capability is None or function not in capability.functions or not capability.evidence:
                raise BackendUnavailable(f"{name}.{function}: parity capability is quarantined")
            reason = "native load unavailable"
            loaded = (self.loader(name, capability.sha256) if isinstance(self.loader, NativeFileLoader)
                      else self.loader(name))
            module = loaded.module
            reason = "binary not covered by parity evidence"
            if loaded.sha256 != capability.sha256:
                raise BackendUnavailable(f"{name}: binary not covered by parity evidence")
            reason = "incompatible ABI/API or unavailable dependency"
            if (getattr(module, "cpp_api_version", None) != 1
                    or getattr(module, "binding_contract_version", None) != 2
                    or getattr(module, "python_abi", None) != sysconfig.get_config_var("SOABI")
                    or getattr(module, "available", True) is not True):
                raise BackendUnavailable(f"{name}: incompatible ABI/API or unavailable dependency")
            reason = "callable missing"
            callable_ = getattr(module, function, None)
            if not callable(callable_):
                raise BackendUnavailable(f"{name}.{function}: callable missing")
        except WorkerRestartRequired:
            self._record(name, backend="failed", reason="worker restart required", function=function)
            raise
        except (BackendUnavailable, ImportError, OSError) as error:
            # No exception text: native errors may contain local slide identifiers.
            self._record(name, backend="python-fallback" if engine == "auto" else "failed",
                         reason=reason, error_type=type(error).__name__, function=function)
            if engine == "cpp":
                raise BackendUnavailable(f"{name}.{function}: {reason}") from None
            return None
        self._record(name, backend="cpp", reason="approved capability", function=function,
                     generation=loaded.generation, evidence=capability.evidence)
        return callable_

    def call(self, name: str, function: str, python: Callable[..., Any], *args: Any,
             engine: str = "auto", **kwargs: Any) -> Any:
        """Never replay native execution: arguments/state/output may have changed."""
        native = self.resolve(name, function, engine)
        if native is None:
            return python(*args, **kwargs)
        try:
            return native(*args, **kwargs)
        except Exception as error:
            self._record(name, backend="failed", reason=f"native {type(error).__name__}; no retry", function=function)
            raise NativeExecutionError(f"{name}.{function}: native {type(error).__name__}; no fallback") from None

    def report(self) -> dict[str, dict[str, Any]]:
        """Report route evidence, not mere binary presence; do not import anything."""
        with self._lock:
            return {name: dict(self._records.get(name, {
                "backend": "python-fallback", "reason": "parity capability quarantined" if name not in self.capabilities else "not invoked",
            })) for name in MODULES}


# MỚI (P21-F2, 2026-11-28): production approvals are per route and per binary.
# ``BackendRouter()`` stays fully quarantined; only callers that hold an approval
# use ``production_router()``. Approved so far: the P26 exact normal-bank search
# (``hnsw_bank.BankHandle.search`` -> ``reference_distances`` -> ``calibrate_scores``),
# the route measured on real features in
# docs/remediation_runs_v3/PB008_measurements_20261128/verification.md §2
# (0 threshold-decision changes; ECDF change <= 1/reference_size). Approved by the
# user on 2026-11-28 after that report. Same formula as NumPy, different float32
# summation order (<= 28 ULP measured): artifacts record the effective backend.
# The binary is the cp314-win_amd64 build of P14-P27_fix_20261126/out/build_fix_cp314,
# installed in src/cpp/lib (src/cpp/lib/install_report.json); other ABIs fall back.
APPROVED_KNN_SHA256 = "2476bfd750dca5b0165b43249ba037501d491ac11c27e550e9888103b0f7d064"
APPROVED_CAPABILITIES: Mapping[str, Capability] = MappingProxyType({
    "knn": Capability(frozenset({"cosine_topk"}), APPROVED_KNN_SHA256,
                      "P21-F2 impact study 2026-11-28 (PB008_measurements_20261128 §2); "
                      "user approval 2026-11-28; P26 exact bank search route"),
})


def production_router() -> BackendRouter:
    """Router for approved production routes: default loader, approved capabilities only."""
    return BackendRouter(capabilities=APPROVED_CAPABILITIES)
