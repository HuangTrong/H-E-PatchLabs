"""Configuration helpers for the pathology pipeline project."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from disk.

    Args:
        config_path: Path to the YAML file. If not provided, the default
            configuration file in configs/default.yaml is used.

    Returns:
        A dictionary containing the configuration values.
    """
    if config_path is None:
        config_path = Path(__file__).resolve().parents[1] / ".." / "configs" / "default.yaml"

    config_file = Path(config_path).expanduser().resolve()
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")

    with config_file.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    return config
