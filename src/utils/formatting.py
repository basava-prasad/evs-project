"""Formatting helpers for console output and Markdown / JSON reports."""
from __future__ import annotations

import datetime as _dt
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


def human_size(num_bytes: float | int | None) -> str:
    """Format a byte count as a human-readable string (e.g. ``12.3 MB``)."""
    if num_bytes is None:
        return "-"
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def truncate(value: Any, width: int = 60) -> str:
    """String-ify a value and shorten it to ``width`` characters (single line)."""
    text = str(value).replace("\r", " ").replace("\n", " ")
    return text if len(text) <= width else text[: max(width - 3, 1)] + "..."


def md_escape(value: Any) -> str:
    """Escape characters that would break a Markdown table cell."""
    return str(value).replace("|", "\\|").replace("\n", " ")


def md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Render a Markdown table."""
    lines = ["| " + " | ".join(md_escape(h) for h in headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(md_escape("" if v is None else v) for v in row) + " |")
    return "\n".join(lines)


def to_python(value: Any) -> Any:
    """Convert numpy / pandas scalars to plain JSON-friendly Python values."""
    if value is None:
        return None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(value, (pd.Timestamp, _dt.datetime, _dt.date, np.datetime64)):
        try:
            return pd.Timestamp(value).isoformat()
        except Exception:  # NaT or out-of-range
            return None
    if isinstance(value, pd.Timedelta):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return value


def sanitize(obj: Any) -> Any:
    """Recursively make an object JSON-serialisable (NaN/inf -> None)."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize(v) for v in obj]
    converted = to_python(obj)
    if isinstance(converted, (str, int, float, bool)) or converted is None:
        return converted
    return str(converted)
