"""# MỚI: GUI metadata from CLI source; no stage imports or scientific changes.

Only literal argparse declarations are read. The command remains an argv list
for the existing script, preserving CLI defaults, formulas and artifact schemas.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
_PRIVATE_DESTS = frozenset({"job_registry", "job_key", "help"})
_STAGE_DEFINITIONS = (
    ("00", "00 · Kiểm tra môi trường", "00_check_env.py"),
    ("00b", "00b · Chuyển .btf thành .tif pyramid", "00b_convert_btf_to_tif.py"),  # MỚI (BTF2TIF)
    ("00c", "00c · Nạp input từ ngoài", "00c_import_inputs.py"),  # MỚI (INPUT-IMPORT)
    ("01", "01 · Lập manifest", "01_build_manifest.py"),
    ("02", "02 · Tạo tissue mask", "02_tissue_mask.py"),
    ("03", "03 · Trích xuất patches từ WSI", "03_extract_patches.py"),
    ("03b", "03b · Nhập patches có sẵn", "03b_ingest_prepped_patches.py"),
    ("04", "04 · Trích xuất features", "04_extract_features.py"),
    ("04b", "04b · Mã hóa lại features bằng VLM", "04b_extract_vlm_from_coords.py"),
    ("bank", "P26 · Normal bank và anomaly scoring", "p26_bank.py"),
    ("cpp", "C++ · Biên dịch các module native", "build_cpp.py"),
)


@dataclass(frozen=True)
class OptionSpec:
    """One public CLI argument; defaults are taken from the source parser."""

    dest: str
    flags: tuple[str, ...]
    kind: str
    default: Any
    choices: tuple[Any, ...] | None
    required: bool
    help: str
    positional: bool = False


@dataclass(frozen=True)
class StageSpec:
    """One existing executable script, with its complete public option list."""

    id: str
    title: str
    script: Path
    description: str
    options: tuple[OptionSpec, ...]


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        """Return validation to the GUI without printing or terminating it."""
        raise ValueError(message)


def _value(node: ast.AST, constants: Mapping[str, Any]) -> Any:
    """Resolve literals and explicitly supported argparse names, without eval."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        items = [_value(item, constants) for item in node.elts]
        return tuple(items) if isinstance(node, ast.Tuple) else items
    if isinstance(node, ast.Dict):
        return {_value(k, constants): _value(v, constants) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.Name):
        if node.id in constants:
            return constants[node.id]
        if node.id in {"int", "float", "str"}:
            return {"int": int, "float": float, "str": str}[node.id]
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "argparse":
        if node.attr in {"BooleanOptionalAction", "SUPPRESS"}:
            return getattr(argparse, node.attr)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        number = _value(node.operand, constants)
        if isinstance(number, (int, float)) and not isinstance(number, bool):
            return -number if isinstance(node.op, ast.USub) else number
    raise ValueError(f"Unresolved CLI declaration: {ast.dump(node, include_attributes=False)}")


def _literal_constants(tree: ast.Module) -> dict[str, Any]:
    """Read module constants without importing dependency modules."""
    constants: dict[str, Any] = {"__doc__": ast.get_docstring(tree) or ""}
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
            try:
                constants[statement.targets[0].id] = _value(statement.value, constants)
            except ValueError:
                continue  # Nonliteral computation is never executed or guessed.
    return constants


def _source_constants(tree: ast.Module) -> dict[str, Any]:
    constants = _literal_constants(tree)
    # The only external default currently used by a public CLI declaration.
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom) and statement.module == "src.kernel.streaming":
            requested = {alias.name: alias.asname or alias.name for alias in statement.names if alias.name == "DEFAULT_CHUNK_ROWS"}
            if requested:
                source = ROOT / "src" / "kernel" / "streaming.py"
                verified = _literal_constants(ast.parse(source.read_text(encoding="utf-8-sig")))
                for source_name, local_name in requested.items():
                    if source_name not in verified:
                        raise ValueError("CLI streaming default is not a verified literal")
                    constants[local_name] = verified[source_name]
    return constants


def _parser_for(script: Path) -> _Parser:
    """Reconstruct argparse declarations through a small AST allowlist."""
    tree = ast.parse(script.read_text(encoding="utf-8-sig"), filename=str(script))
    constants = _source_constants(tree)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    function = functions.get("parse_args", functions.get("main"))
    if function is None:
        raise ValueError("Stage has no CLI entry point")
    parser = _Parser(add_help=False, allow_abbrev=False, description="")
    for statement in function.body:
        call: ast.Call | None = None
        if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call):
            candidate = statement.value
            if (isinstance(candidate.func, ast.Attribute) and isinstance(candidate.func.value, ast.Name)
                    and candidate.func.value.id == "argparse" and candidate.func.attr == "ArgumentParser"):
                for keyword in candidate.keywords:
                    if keyword.arg == "description":
                        parser.description = _value(keyword.value, constants)
        elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            call = statement.value
        if call is None or not isinstance(call.func, ast.Attribute) or not isinstance(call.func.value, ast.Name):
            continue
        if call.func.value.id != "parser":
            continue
        if call.func.attr == "add_argument":
            args = [_value(arg, constants) for arg in call.args]
            kwargs = {keyword.arg: _value(keyword.value, constants) for keyword in call.keywords}
            dest = kwargs.get("dest") or str(args[0]).lstrip("-").replace("-", "_")
            if kwargs.get("help") == argparse.SUPPRESS or dest in _PRIVATE_DESTS or dest.startswith("child_"):
                continue
            parser.add_argument(*args, **kwargs)
        elif call.func.attr == "set_defaults":
            parser.set_defaults(**{keyword.arg: _value(keyword.value, constants) for keyword in call.keywords})
    return parser


def _option(action: argparse.Action) -> OptionSpec:
    is_bool = isinstance(action, (argparse.BooleanOptionalAction, argparse._StoreTrueAction, argparse._StoreFalseAction))
    repeated = isinstance(action, argparse._AppendAction)
    if is_bool:
        kind = "bool"
    elif repeated:
        kind = "multi_choice" if action.choices is not None else "repeat"
    elif action.choices is not None:
        kind = "choice"
    elif action.type in (int, float):
        kind = "int" if action.type is int else "float"
    else:
        kind = "text"
    help_text = action.help or ""
    help_text = help_text.replace("%(default)s", str(action.default))
    return OptionSpec(dest=action.dest, flags=tuple(action.option_strings), kind=kind,
                      default=action.default, choices=tuple(action.choices) if action.choices is not None else None,
                      required=action.required, help=help_text, positional=not action.option_strings)


@lru_cache(maxsize=1)
def get_stages() -> tuple[StageSpec, ...]:
    """Return only scripts present in this repository; never invent later stages."""
    stages: list[StageSpec] = []
    for stage_id, title, filename in _STAGE_DEFINITIONS:
        script = ROOT / "scripts" / filename
        if not script.is_file():
            continue
        parser = _parser_for(script)
        stages.append(StageSpec(stage_id, title, script, parser.description or "",
                                tuple(_option(action) for action in parser._actions)))
    return tuple(stages)


def get_stage(stage_id: str) -> StageSpec:
    """Resolve an allowlisted stage, failing closed for unknown commands."""
    for stage in get_stages():
        if stage.id == stage_id:
            return stage
    raise ValueError("Unknown or unavailable stage")


def _scalar(value: Any, action: argparse.Action) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Path)):
        raise ValueError(f"{action.dest}: scalar value required")
    text = str(value)
    if "\x00" in text:
        raise ValueError(f"{action.dest}: NUL is not allowed")
    if action.type in (int, float):
        try:
            converted = action.type(text)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{action.dest}: invalid numeric value") from error
        if isinstance(converted, float) and not math.isfinite(converted):
            raise ValueError(f"{action.dest}: finite value required")
    return text


def _option_tokens(flag: str, value: str) -> list[str]:
    """# MỚI (QA/SEC 2026-11-28, U-01): argv for one option value that every reader parses the same way.

A value that starts with "-" (``-target x86_64-windows-gnu``, ``-DUSE_A=ON``, ``-1e-5``) is attached as
``flag=value``. As a separate token argparse reads it as an option ("expected one argument" for ``-target``;
``-1e-5`` on Python 3.10) and ``JobManager._validate_commands`` refuses a separate token that looks like a
flag outside the catalog. ``--flag=value`` gives the same parsed value on Python 3.10 and 3.14, with or
without abbreviations. Every other value keeps the two-token form, so argv accepted before is unchanged.
"""
    return [f"{flag}={value}"] if value.startswith("-") else [flag, value]


def build_command(stage_id: str, values: Mapping[str, Any]) -> list[str]:
    """Validate public input and create argv, preserving scientific CLI defaults.

Unset optional fields are omitted. BooleanOptionalAction supports None/True/
False; negative flags such as --no-fp16 preserve their parser destination.
A value that starts with "-" is written as ``--flag=value`` (U-01, see _option_tokens).
"""
    stage = get_stage(stage_id)
    parser = _parser_for(stage.script)
    actions = {action.dest: action for action in parser._actions}
    unknown = set(values) - set(actions)
    if unknown:
        raise ValueError("Unknown or private CLI arguments")
    argv: list[str] = []
    for action in parser._actions:
        value = values.get(action.dest)
        if value is None or value == "":
            continue
        if isinstance(action, argparse.BooleanOptionalAction):
            if type(value) is not bool:
                raise ValueError(f"{action.dest}: boolean value required")
            argv.append(next(flag for flag in action.option_strings if flag.startswith("--no-") != value))
        elif isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            if type(value) is not bool:
                raise ValueError(f"{action.dest}: boolean value required")
            if value == action.const:
                argv.append(action.option_strings[0])
            elif value != action.default:
                raise ValueError(f"{action.dest}: boolean value cannot be represented by the CLI")
        elif isinstance(action, argparse._AppendAction):
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"{action.dest}: list of repeated values required")
            for item in value:
                if item is None or item == "":
                    raise ValueError(f"{action.dest}: repeated values cannot be empty")
                argv.extend(_option_tokens(action.option_strings[0], _scalar(item, action)))  # SỬA (U-01)
        else:
            scalar = _scalar(value, action)
            # SỬA (U-01): option values go through _option_tokens; positionals are unchanged.
            argv.extend(_option_tokens(action.option_strings[0], scalar) if action.option_strings else [scalar])
    parsed = parser.parse_args(argv)
    # Cross-argument requirements enforced by the existing script after parsing.
    if stage_id == "03b" and parsed.mode in {"auto", "mixed"} and (parsed.small_policy is None or parsed.mixed_dims_policy is None):
        raise ValueError("auto/mixed require --small-policy and --mixed-dims-policy")
    if stage_id == "bank" and parsed.operation == "score" and not parsed.bank:
        raise ValueError("--bank is required for scoring")
    if stage_id == "cpp" and parsed.timeout <= 0:
        raise ValueError("timeout must be positive")
    return [sys.executable, "-B", str(stage.script), *argv]
