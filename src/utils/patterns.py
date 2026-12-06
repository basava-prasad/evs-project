"""Path-pattern matching shared by the read-override config and the dataset catalog.

Patterns are written relative to data/raw/ with forward slashes, e.g.

    air_quality/cpcb_2024/               -> every file inside that folder (recursive)
    air_quality/cpcb_2024/*.csv          -> glob ('*' also crosses sub-folders)
    vehicle/specs.xlsx                   -> one exact file

A leading 'data/raw/' is tolerated. Matching is case-insensitive (Windows).
"""
from __future__ import annotations

from fnmatch import fnmatchcase

GLOB_CHARS = set("*?[")


def normalise_pattern(pattern: str) -> str:
    p = pattern.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    if p.lower().startswith("data/raw/"):
        p = p[len("data/raw/"):]
    return p.lower()


def path_matches(pattern: str, rel_path: str) -> bool:
    """True if ``rel_path`` (posix, relative to data/raw) matches ``pattern``."""
    p = normalise_pattern(pattern)
    rel = rel_path.replace("\\", "/").lower()
    if not p:
        return False
    if not GLOB_CHARS.intersection(p):
        folder = p.rstrip("/")
        return rel == folder or rel.startswith(folder + "/")
    return fnmatchcase(rel, p)


def split_list(value: str | None, sep: str = ";") -> list[str]:
    """Split a ';'-separated catalog cell into trimmed, non-empty items."""
    if not value:
        return []
    return [item.strip() for item in str(value).split(sep) if item.strip()]
