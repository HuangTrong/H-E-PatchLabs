"""Stage 00 - environment readiness check per pipeline route.

# MỚI (PB-012/PB-013, 2026-11-27): ``--route`` (repeatable, default ``all``) selects the pipeline
routes that must be ready.  Exit 0 = every REQUIRED dependency of the selected routes is usable;
1 = at least one is not; 2 = invalid arguments (argparse).  Route -> dependency matrix approved by
the user on 2026-11-27 (evidence: docs/remediation_runs_v3/PB012-PB013_stage00_20261127):

    core      numpy, Pillow (common to every route)
    wsi       01 -> 02 -> 03: core + PyYAML, psutil, tifffile, OpenSlide (openslide-python AND its
              native library, e.g. from openslide-bin), TIFF codecs LZW + JPEG (tifffile + imagecodecs)
    prepped   03b: core + tifffile, TIFF codecs LZW + JPEG
    features  04, 04b: core + h5py, psutil, torch, torchvision, PyYAML
    all       core + wsi + prepped + features

Optional, never change the exit code: pandas, sklearn, faiss, matplotlib and the VLM backends
conch / transformers / open_clip (04/04b ``--backbone``).  CUDA is informational (``--device auto``
falls back to CPU).

Invariants: a package that is installed but whose native library cannot be loaded (openslide-python
without the OpenSlide DLL) is NATIVE_MISSING, never "not installed"; a TIFF codec that cannot decode
is a dependency problem, never a corrupt image.  The legacy report lines ``OK   <pkg>: <version>`` and
``MISSING <pkg>`` keep their format and order: src/gui/jobs.py::_environment_summary parses them from
the last 2048 bytes of stdout, so the new sections stay before [PACKAGES] and the text after it stays
short.  Standard library only at import time; ASCII-only report.  No pipeline data, artifact or
formula is read or changed.
"""
from __future__ import annotations  # MỚI

import argparse  # MỚI (PB-013): --route
import importlib
import importlib.metadata  # MỚI: installed-distribution version for NATIVE_MISSING messages
import importlib.util
import io  # MỚI (PB-012): in-memory TIFF codec round trip
import os
import sys
import subprocess
# SỬA (PB-013): bỏ `from packaging.version import Version` (không dùng). Script kiểm tra chỉ dùng
# stdlib để vẫn chạy và báo cáo được trên môi trường thiếu mọi package (trước đây crash nếu thiếu
# `packaging`).

# MỚI (PB-012/PB-013): route -> dependency matrix (user-approved 2026-11-27; contract test
# tests/test_stage00_env.py).  Plain literals: src/gui/catalog.py reads ROUTE_CHOICES from the source
# without importing this file.
ROUTE_CHOICES = ("all", "core", "wsi", "prepped", "features")
CONCRETE_ROUTES = ("core", "wsi", "prepped", "features")
ROUTE_STAGES = {"core": "numpy + Pillow", "wsi": "01 -> 02 -> 03", "prepped": "03b", "features": "04, 04b"}
ROUTE_REQUIRED = {
    "core": ("numpy", "PIL"),
    "wsi": ("numpy", "PIL", "yaml", "psutil", "tifffile", "openslide", "codec:LZW", "codec:JPEG"),
    "prepped": ("numpy", "PIL", "tifffile", "codec:LZW", "codec:JPEG"),
    "features": ("numpy", "PIL", "h5py", "psutil", "torch", "torchvision", "yaml"),
}
ROUTE_OPTIONAL = {"core": (), "wsi": (), "prepped": (), "features": ("conch", "transformers", "open_clip")}
# Report order: the 10 legacy names first, unchanged (parsed by src/gui/jobs.py), then the new ones.
LEGACY_PACKAGES = ("torch", "torchvision", "openslide", "PIL", "numpy", "pandas", "sklearn", "h5py", "faiss",
                   "matplotlib")
ROUTE_PACKAGES = ("tifffile", "imagecodecs", "yaml", "psutil", "conch", "transformers", "open_clip")
# tifffile decodes these TIFF compressions only through imagecodecs (Deflate/PackBits work without it).
TIFF_CODECS = ("LZW", "JPEG")

OK, MISSING, NATIVE_MISSING, IMPORT_ERROR = "OK", "MISSING", "NATIVE_MISSING", "IMPORT_ERROR"
CODEC_MISSING, CODEC_BROKEN, CODEC_UNTESTABLE = "CODEC_MISSING", "CODEC_BROKEN", "CODEC_UNTESTABLE"
_PACKAGE_LABEL = {MISSING: "not installed", NATIVE_MISSING: "installed; native library missing",
                  IMPORT_ERROR: "installed; import failed"}
_CODEC_LABEL = {CODEC_MISSING: "imagecodecs not installed", CODEC_BROKEN: "imagecodecs installed; decode failed",
                CODEC_UNTESTABLE: "not testable: numpy/tifffile unavailable"}
# Import-error texts that mean "a native library (DLL / .so / .dylib) could not be loaded".
_NATIVE_MARKERS = ("dll", "shared object", "dlopen", ".dylib", "library not loaded", "undefined symbol",
                   "symbol not found", "cannot load library")
_DISTRIBUTIONS = {"openslide": "openslide-python", "PIL": "Pillow", "yaml": "PyYAML", "sklearn": "scikit-learn",
                  "faiss": "faiss-cpu", "open_clip": "open_clip_torch"}
# Legacy suggestion strings kept verbatim, except openslide (SỬA: the native library ships in openslide-bin).
_INSTALL = {
    "torch": "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121",
    "torchvision": "pip install torchvision --index-url https://download.pytorch.org/whl/cu121",
    "openslide": "pip install openslide-python openslide-bin",
    "PIL": "pip install pillow",
    "numpy": "pip install numpy",
    "pandas": "pip install pandas",
    "sklearn": "pip install scikit-learn",
    "h5py": "pip install h5py",
    "faiss": "pip install faiss-cpu",
    "matplotlib": "pip install matplotlib",
    "tifffile": "pip install tifffile",
    "imagecodecs": "pip install imagecodecs  # TIFF LZW/JPEG codecs for 01-03 and 03b; the image files are not corrupt",
    "yaml": "pip install PyYAML",
    "psutil": "pip install psutil",
    "conch": "pip install git+https://github.com/mahmoodlab/CONCH.git",
    "transformers": "pip install transformers",
    "open_clip": "pip install open_clip_torch",
}


def check_python_version():
    print("[PYTHON]")
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {sys.version}")


def check_pip():
    print("\n[PIP]")
    try:
        result = subprocess.run([sys.executable, '-m', 'pip', '--version'], capture_output=True, text=True, check=True)
        print(result.stdout.strip())
    except Exception as e:
        print(f"pip check failed: {e}")


def check_torch_cuda():
    print("\n[GPU / TORCH]")
    try:
        import torch
        print(f"torch version: {torch.__version__}")
        print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
            print(f"torch.cuda.get_device_name(0): {torch.cuda.get_device_name(0)}")
        else:
            print("CUDA not available")
    except Exception as e:
        print(f"torch import failed: {e}")


def check_package(name):
    # SỬA (PB-013): a find_spec error (e.g. a module whose __spec__ is None) is reported, not raised.
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError) as e:
        return False, str(e)
    if spec is None:
        return False, None
    try:
        module = importlib.import_module(name)
        return True, getattr(module, "__version__", "unknown")
    except Exception as e:
        return False, str(e)


# =========================================================================== #
# MỚI (PB-012/PB-013): classification, TIFF codec probe, route verdicts        #
# =========================================================================== #

def _ascii(text: object, limit: int = 220) -> str:
    """One line (inner spacing kept), ASCII only (cp1252 consoles and pipes), bounded length."""
    lines = (part.strip() for part in str(text).splitlines())
    flat = " ".join(part for part in lines if part).encode("ascii", "backslashreplace").decode("ascii")
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _installed_version(module_name: str) -> str | None:
    """Installed distribution version from metadata (no import); None when unknown."""
    try:
        return importlib.metadata.version(_DISTRIBUTIONS.get(module_name, module_name))
    except Exception:  # noqa: BLE001 - informational only
        return None


def probe_package(name: str) -> dict[str, str | None]:
    """Classify one package through the legacy ``check_package`` import probe.

    ``(True, version)`` -> OK; ``(False, None)`` (no import spec) -> MISSING; ``(False, text)``
    (installed, but the import raised) -> NATIVE_MISSING when the text names a native-library load
    failure, else IMPORT_ERROR.  Never raises for an import problem.
    """
    ok, info = check_package(name)
    if ok:
        return {"status": OK, "version": _ascii(info, 64), "detail": None}
    if info is None:
        return {"status": MISSING, "version": None, "detail": None}
    lowered = str(info).lower()
    status = NATIVE_MISSING if any(marker in lowered for marker in _NATIVE_MARKERS) else IMPORT_ERROR
    return {"status": status, "version": None, "detail": _ascii(info)}


def check_tiff_codecs() -> dict[str, dict[str, str]]:
    """Decode synthetic LZW and JPEG TIFF strips through tifffile, in memory only.

    Same decoder path as src/utils/slide_reader.py (tifffile page decode -> imagecodecs).  LZW must
    round-trip byte-identical; JPEG (lossy) must keep shape/dtype within a loose bound.  A failure is
    CODEC_MISSING (imagecodecs not importable) or CODEC_BROKEN (importable, but decoding failed):
    a dependency problem, never a corrupt image.  Nothing is written to disk.
    """
    try:
        import numpy as np
        import tifffile
    except Exception as exc:  # noqa: BLE001 - "cannot test" is itself the result
        detail = _ascii(f"cannot run the codec round trip: numpy/tifffile not importable ({type(exc).__name__})")
        return {codec: {"status": CODEC_UNTESTABLE, "detail": detail} for codec in TIFF_CODECS}
    codecs_ok, codecs_version = check_package("imagecodecs")
    codecs_installed = codecs_ok or codecs_version is not None  # spec found, import may still have failed
    stack = f"tifffile {_ascii(getattr(tifffile, '__version__', 'unknown'), 32)}"
    if codecs_ok:
        stack += f" + imagecodecs {_ascii(codecs_version, 32)}"
    yy, xx = np.mgrid[0:16, 0:16]
    samples = {
        "LZW": (np.arange(64, dtype=np.uint8).reshape(8, 8), {"compression": "lzw"}, 0),
        "JPEG": (np.stack([xx * 16, yy * 16, (xx + yy) * 8], axis=-1).astype(np.uint8),
                 {"compression": "jpeg", "photometric": "rgb"}, 48),
    }
    results: dict[str, dict[str, str]] = {}
    for codec in TIFF_CODECS:
        data, options, tolerance = samples[codec]
        try:
            buffer = io.BytesIO()
            tifffile.imwrite(buffer, data, **options)
            buffer.seek(0)
            decoded = tifffile.imread(buffer)
            if decoded.shape != data.shape or decoded.dtype != data.dtype:
                raise ValueError(f"decoded shape/dtype {decoded.shape}/{decoded.dtype} differ from the input")
            if int(np.abs(decoded.astype(np.int16) - data.astype(np.int16)).max()) > tolerance:
                raise ValueError("decoded pixels differ from the synthetic input")
            results[codec] = {"status": OK, "detail": stack}
        except Exception as exc:  # noqa: BLE001 - classified here, never re-labelled as corruption
            if codecs_ok:
                detail = (f"imagecodecs {codecs_version} is installed, but {codec} decoding failed (a dependency "
                          f"problem; the image files are not corrupt): {type(exc).__name__}: {exc}")
                results[codec] = {"status": CODEC_BROKEN, "detail": _ascii(detail)}
            elif codecs_installed:
                detail = (f"imagecodecs is installed, but cannot be imported, so tifffile cannot decode {codec} "
                          f"(a dependency problem; the image files are not corrupt): {codecs_version}")
                results[codec] = {"status": CODEC_BROKEN, "detail": _ascii(detail)}
            else:
                detail = (f"imagecodecs is not installed: tifffile cannot decode {codec} TIFF segments without it "
                          "(the image files are not corrupt)")
                results[codec] = {"status": CODEC_MISSING, "detail": _ascii(detail)}
    return results


def _requirement_state(item: str, probes: dict, codecs: dict) -> tuple[bool, str]:
    """(usable, label) of one requirement: a package name or ``codec:<NAME>``."""
    if item.startswith("codec:"):
        codec = item.split(":", 1)[1]
        status = codecs[codec]["status"]
        return status == OK, f"TIFF codec {codec} ({_CODEC_LABEL.get(status, status)})"
    status = probes[item]["status"]
    return status == OK, f"{item} ({_PACKAGE_LABEL.get(status, status)})"


def evaluate_route(route: str, probes: dict, codecs: dict) -> dict:
    """Required failures decide readiness; optional ones are only listed."""
    unavailable = []
    for item in ROUTE_REQUIRED[route]:
        usable, label = _requirement_state(item, probes, codecs)
        if not usable:
            unavailable.append(label)
    optional = [_requirement_state(name, probes, codecs)[1] for name in ROUTE_OPTIONAL[route]
                if probes[name]["status"] != OK]
    return {"ready": not unavailable, "unavailable": unavailable, "optional_missing": optional}


def selected_routes(values: list[str] | None) -> tuple[str, ...]:
    """Expand ``all`` (also the default) and de-duplicate, in CONCRETE_ROUTES order."""
    chosen: set[str] = set()
    for value in values or ["all"]:
        chosen.update(CONCRETE_ROUTES if value == "all" else (value,))
    return tuple(route for route in CONCRETE_ROUTES if route in chosen)


def install_suggestions(probes: dict, codecs: dict) -> list[str]:
    """One line per unusable package or codec; native and codec failures get their own advice."""
    lines: list[str] = []
    for name in LEGACY_PACKAGES + ROUTE_PACKAGES:
        status = probes[name]["status"]
        distribution = _DISTRIBUTIONS.get(name, name)
        if status == MISSING:
            line = _INSTALL[name]
        elif status == NATIVE_MISSING and name == "openslide":
            line = ("pip install openslide-bin  # openslide-python is installed; only its native library "
                    "(OpenSlide DLL) is missing")
        elif status == NATIVE_MISSING:
            line = f"pip install --force-reinstall {distribution}  # installed, but a native library it needs cannot be loaded"
        elif status == IMPORT_ERROR:
            line = f"pip install --force-reinstall {distribution}  # installed, but import failed"
        else:
            continue
        if line not in lines:
            lines.append(line)
    statuses = {codecs[codec]["status"] for codec in TIFF_CODECS}
    if CODEC_MISSING in statuses and _INSTALL["imagecodecs"] not in lines:
        lines.append(_INSTALL["imagecodecs"])
    if CODEC_BROKEN in statuses and probes["imagecodecs"]["status"] == OK:  # else its own import line covers it
        lines.append("pip install --force-reinstall imagecodecs  # installed, but its LZW/JPEG decoder failed; "
                     "the image files are not corrupt")
    return lines


def _print_native_section(probes: dict, codecs: dict) -> None:
    print("\n[NATIVE LIBRARIES / TIFF CODECS]")
    if probes["openslide"]["status"] == OK:
        library = getattr(sys.modules.get("openslide"), "__library_version__", None)
        print(f"OK   openslide native library: {_ascii(library, 32) if library else 'loaded'}")
    for name in LEGACY_PACKAGES + ROUTE_PACKAGES:
        probe = probes[name]
        if probe["status"] not in (NATIVE_MISSING, IMPORT_ERROR):
            continue
        installed = _installed_version(name)
        owner = f"{_DISTRIBUTIONS.get(name, name)} {installed}" if installed else _DISTRIBUTIONS.get(name, name)
        if probe["status"] == IMPORT_ERROR:
            what = "import failed"
        elif name == "openslide":
            what = "the OpenSlide native library cannot be loaded"
        else:
            what = "a native library it needs cannot be loaded"
        print(_ascii(f"{probe['status']} {name}: {owner} is installed, but {what}: {probe['detail']}", 320))
    for codec in TIFF_CODECS:
        result = codecs[codec]
        label = "OK  " if result["status"] == OK else result["status"]
        print(_ascii(f"{label} TIFF codec {codec}: {result['detail']}", 320))


def _print_routes(verdicts: dict) -> None:
    print("\n[ROUTES]")
    for route in CONCRETE_ROUTES:
        verdict = verdicts[route]
        line = f"{'READY    ' if verdict['ready'] else 'NOT READY'} {route} ({ROUTE_STAGES[route]})"
        if verdict["unavailable"]:
            line += ": required unavailable: " + "; ".join(verdict["unavailable"])
        if verdict["optional_missing"]:
            line += "; optional missing: " + "; ".join(verdict["optional_missing"])
        print(_ascii(line, 400))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """# MỚI (PB-013): literal argparse declarations (src/gui/catalog.py reads them from the source)."""
    parser = argparse.ArgumentParser(
        description="Environment readiness check per pipeline route (exit 0 = ready, 1 = not ready).")
    parser.add_argument("--route", action="append", choices=ROUTE_CHOICES, default=None,
                        help="Route that must be ready; repeatable. all (default) = core + wsi + prepped + features. "
                             "core: numpy, Pillow. wsi (01->02->03): + PyYAML, psutil, tifffile, OpenSlide with its "
                             "native library, TIFF codecs LZW/JPEG. prepped (03b): + tifffile, TIFF codecs LZW/JPEG. "
                             "features (04, 04b): + h5py, psutil, torch, torchvision, PyYAML. Optional packages "
                             "never change the exit code.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """# SỬA (PB-013): return the exit code instead of None.

    0 = every required dependency of the selected routes is usable, 1 = at least one is not.  The
    legacy sections and line formats are kept; [NATIVE LIBRARIES / TIFF CODECS], [ROUTES] and
    [RESULT] are additive.
    """
    args = parse_args(argv)
    routes = selected_routes(args.route)
    check_python_version()
    check_pip()
    check_torch_cuda()

    probes = {name: probe_package(name) for name in LEGACY_PACKAGES + ROUTE_PACKAGES}
    codecs = check_tiff_codecs()
    verdicts = {route: evaluate_route(route, probes, codecs) for route in CONCRETE_ROUTES}
    _print_native_section(probes, codecs)
    _print_routes(verdicts)

    print("\n[PACKAGES]")
    for pkg in LEGACY_PACKAGES + ROUTE_PACKAGES:
        probe = probes[pkg]
        if probe["status"] == OK:
            print(f"OK   {pkg}: {probe['version']}")
        else:
            print(f"MISSING {pkg}")

    suggestions = install_suggestions(probes, codecs)
    if suggestions:
        print("\n[INSTALL SUGGESTIONS]")
        for line in suggestions:
            print(line)

    unavailable: list[str] = []
    for route in routes:
        for label in verdicts[route]["unavailable"]:
            if label not in unavailable:
                unavailable.append(label)
    selection = ", ".join(dict.fromkeys(args.route)) if args.route else "all (default)"
    print("\n[RESULT]")
    if unavailable:
        print(_ascii(f"RESULT: NOT READY (exit 1) - route(s) {', '.join(routes)} (selected: {selection}); "
                     f"required unavailable: {'; '.join(unavailable)}", 600))
        return 1
    print(f"RESULT: READY (exit 0) - route(s) {', '.join(routes)} (selected: {selection})")
    return 0


if __name__ == "__main__":
    # MỚI: a localized (non-ASCII) exception text must never crash the report on a cp1252 pipe.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    raise SystemExit(main())
