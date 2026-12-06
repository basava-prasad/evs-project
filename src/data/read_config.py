"""Per-dataset read overrides (configs/read_overrides.yaml).

Overrides change only HOW a file is read (delimiter, encoding, header row,
skipped rows, Excel sheet, decimal separator, ...). Original files are never
modified. Invalid entries are reported and ignored rather than crashing a scan.
"""
from __future__ import annotations

import codecs
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.utils.paths import CONFIG_DIR
from src.utils.patterns import path_matches

DEFAULT_OVERRIDES_PATH = CONFIG_DIR / "read_overrides.yaml"
SUPPORTED_OPTIONS = ("delimiter", "encoding", "header_row", "skip_rows", "sheet", "decimal",
                     "thousands", "na_values")
CSV_OPTIONS = {"delimiter", "encoding", "header_row", "skip_rows", "decimal", "thousands", "na_values"}
EXCEL_OPTIONS = {"sheet", "header_row", "skip_rows", "decimal", "thousands", "na_values"}


@dataclass
class ReadOverrides:
    """Parsed override configuration."""

    entries: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    source: str | None = None

    def options_for(self, rel_path: str) -> tuple[dict[str, Any], list[str]]:
        """Merged options for a file and the patterns that contributed to them."""
        merged: dict[str, Any] = {}
        matched: list[str] = []
        for pattern, opts in self.entries:
            if path_matches(pattern, rel_path):
                merged.update(opts)
                matched.append(pattern)
        return merged, matched


def _is_int_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(v, int) and v >= 0 for v in value)


def _validate_option(name: str, value: Any) -> str | None:
    """Return an error message, or None if the option value is acceptable."""
    if name == "delimiter":
        return None if isinstance(value, str) and value != "" else "must be a non-empty string"
    if name == "encoding":
        if not isinstance(value, str):
            return "must be a string"
        try:
            codecs.lookup(value)
        except LookupError:
            return f"unknown encoding '{value}'"
        return None
    if name == "header_row":
        return None if value is None or (isinstance(value, int) and value >= 0) or _is_int_list(value) \
            else "must be a non-negative integer, a list of integers, or null"
    if name == "skip_rows":
        return None if (isinstance(value, int) and value >= 0) or _is_int_list(value) \
            else "must be a non-negative integer or a list of non-negative integers"
    if name == "sheet":
        ok = isinstance(value, (str, int)) or (isinstance(value, list) and value
                                                and all(isinstance(v, (str, int)) for v in value))
        return None if ok else "must be a sheet name, a 0-based index, or a list of them"
    if name in ("decimal", "thousands"):
        return None if isinstance(value, str) and len(value) == 1 else "must be a single character"
    if name == "na_values":
        return None if isinstance(value, list) and all(isinstance(v, (str, int, float)) for v in value) \
            else "must be a list of values"
    return "unsupported option"


def load_read_overrides(path: Path | None = None) -> ReadOverrides:
    """Load and validate the override file. A missing file means 'no overrides'."""
    path = path or DEFAULT_OVERRIDES_PATH
    result = ReadOverrides(source=str(path))
    if not path.exists():
        return result
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        result.errors.append(f"{path.name}: invalid YAML ({exc}). No overrides applied.")
        return result
    raw = data.get("overrides") or {}
    if not isinstance(raw, dict):
        result.errors.append(f"{path.name}: 'overrides' must be a mapping of pattern -> options.")
        return result
    for pattern, opts in raw.items():
        if not isinstance(opts, dict):
            result.errors.append(f"'{pattern}': options must be a mapping; entry ignored.")
            continue
        problems = [f"{k}: {msg}" for k, v in opts.items() if (msg := _validate_option(k, v))]
        if problems:
            result.errors.append(f"'{pattern}': {'; '.join(problems)}. Entry ignored.")
            continue
        result.entries.append((str(pattern), dict(opts)))
    return result


def pandas_kwargs(options: dict[str, Any], allowed: set[str]) -> dict[str, Any]:
    """Translate override options into pandas read_csv / read_excel keyword arguments."""
    mapping = {"delimiter": "sep", "encoding": "encoding", "header_row": "header", "skip_rows": "skiprows",
               "decimal": "decimal", "thousands": "thousands", "na_values": "na_values"}
    return {mapping[k]: v for k, v in options.items() if k in allowed and k in mapping}
