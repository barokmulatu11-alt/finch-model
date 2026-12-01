"""Experiment configuration.

What it does
    Loads a YAML file into a plain nested ``dict`` and applies command-line
    overrides such as ``training.max_steps=500``.

Why it exists
    The spec requires hyperparameters to be editable without touching model code.
    A plain dict (rather than a class hierarchy) keeps it obvious where every
    value comes from: the YAML file, then any ``--set`` overrides, nothing else.

What can go wrong
    A typo in a key path silently creating a new key. ``apply_overrides`` refuses
    to create keys that do not already exist in the file for that reason.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml

# PyYAML follows YAML 1.1, where "3e-4" (no decimal point) is a *string*, not a float.
# A learning rate silently becoming a string is a nasty bug, so numeric-looking
# strings are converted explicitly.
_FLOAT_RE = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def _coerce_numbers(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _coerce_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_coerce_numbers(v) for v in value]
    if isinstance(value, str) and _FLOAT_RE.match(value.strip()):
        return float(value)
    return value


def _parse_value(raw: str) -> Any:
    return _coerce_numbers(yaml.safe_load(raw))


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Read a YAML config and apply ``key.path=value`` overrides."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = _coerce_numbers(yaml.safe_load(f))
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {path} must contain a mapping at the top level")
    return apply_overrides(cfg, overrides or [])


def apply_overrides(cfg: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Return a copy of ``cfg`` with overrides applied.

    Values are parsed with YAML, so ``3e-4`` becomes a float, ``null`` becomes
    None and ``[0.9, 0.95]`` becomes a list.
    """
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must look like key.path=value, got {item!r}")
        key_path, raw_value = item.split("=", 1)
        keys = key_path.strip().split(".")
        node = cfg
        for key in keys[:-1]:
            if key not in node or not isinstance(node[key], dict):
                raise KeyError(f"Unknown config section {key!r} in override {item!r}")
            node = node[key]
        if keys[-1] not in node:
            raise KeyError(f"Unknown config key {keys[-1]!r} in override {item!r}")
        node[keys[-1]] = _parse_value(raw_value)
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    """Write the exact config used for a run next to its results."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
