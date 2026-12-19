"""MỚI: Opt-in native builds with separate configure/build/import receipts.

A fresh output generation prevents a stale binary from being called a success.
Building a module never enables its runtime parity gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math  # MỚI (QA/SEC 2026-11-29, U-08)
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from typing import Any

TARGETS = ("hdf5_stream", "wsi_tile", "knn", "heatmap", "spatial_index", "memguard",
           "mask_resample")  # SỬA (P09 F-09): + mask_resample (03b mask passes)
ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str], log: Path, timeout: float) -> int:
    """Bound the process tree lifetime, preserving the exact command in evidence."""
    import psutil
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            for child in psutil.Process(process.pid).children(recursive=True):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            process.kill()
            process.wait()
            handle.write("\nBUILD TIMEOUT; owned process tree terminated\n")
            return 124


def build(args: argparse.Namespace) -> dict[str, Any]:
    """Build each requested target independently; never infer success from a file."""
    output = Path(args.build_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "python": sys.version, "executable": sys.executable,
        "python_abi": sysconfig.get_config_var("SOABI"),
        "targets": {name: {"status": "skipped", "reason": "not requested"} for name in TARGETS},
        "production_enabled": False,
    }
    for name in dict.fromkeys(args.target):
        record: dict[str, Any] = {"status": "failed", "phase": "configure", "commands": []}
        report["targets"][name] = record
        dest = output / name
        dest.mkdir()
        command = [args.cmake, "-S", str(ROOT / "src/cpp"), "-B", str(dest),
                   "-DCMAKE_BUILD_TYPE=Release", f"-DPIPELINE_CPP_TARGETS={name}",
                   f"-DPython3_EXECUTABLE={sys.executable}"]
        if args.compiler:
            command.append(f"-DCMAKE_CXX_COMPILER={args.compiler}")
        if args.compiler_arg1:
            command.append(f"-DCMAKE_CXX_COMPILER_ARG1={args.compiler_arg1}")
        if args.ninja:
            command += ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={args.ninja}"]
        try:
            import pybind11
            report["pybind11"] = pybind11.__version__
            command.append(f"-Dpybind11_DIR={pybind11.get_cmake_dir()}")
        except ImportError:
            pass  # CMake REQUIRED search must fail, not silently skip.
        command += [f"-D{definition}" for definition in args.define]
        try:
            record["commands"].append(command)
            code = run(command, dest / "configure.log", args.timeout)
            record["returncode"] = code
            if code != 0:
                continue
            record["phase"] = "build"
            command = [args.cmake, "--build", str(dest), "--config", "Release", "--parallel", "2",
                       "--target", f"pipeline_{name}"]
            record["commands"].append(command)
            code = run(command, dest / "build.log", args.timeout)
            record["returncode"] = code
            if code != 0:
                continue
            record["phase"] = "import"
            suffix = sysconfig.get_config_var("EXT_SUFFIX")
            binary = dest / "lib" / f"pipeline_{name}{suffix}"
            code_text = (
                "import importlib.util,json,sys; "
                "s=importlib.util.spec_from_file_location(sys.argv[1],sys.argv[2]); "
                "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                "print(json.dumps({k:getattr(m,k,None) for k in "
                "['cpp_api_version','binding_contract_version','python_abi','parity_verified']}))"
            )
            command = [sys.executable, "-c", code_text, f"pipeline_{name}", str(binary)]
            record["commands"].append(command)
            code = run(command, dest / "import.log", args.timeout)
            record["returncode"] = code
            if code == 0:
                record.update(status="built", phase="import_verified", binary=str(binary),
                              sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                              metadata=json.loads((dest / "import.log").read_text()))
        except (OSError, ValueError) as error:
            record["reason"] = f"{type(error).__name__}: {error}"
        finally:
            temporary = output / "build_report.json.tmp"
            temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
            os.replace(temporary, output / "build_report.json")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", action="append", choices=TARGETS, required=True)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--compiler")
    parser.add_argument("--compiler-arg1")
    parser.add_argument("--ninja")
    parser.add_argument("--define", action="append", default=[])
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    # SỬA (QA/SEC 2026-11-29, U-08): nan/inf passed "<= 0"; Popen.wait(timeout) then raised in int(timeout * 1000)
    # and left the configure process running unsupervised.
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be a finite positive number of seconds")
    report = build(args)
    print(json.dumps({key: value["status"] for key, value in report["targets"].items()}))
    return int(any(value["status"] == "failed" for value in report["targets"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
