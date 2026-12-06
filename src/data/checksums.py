"""SHA-256 integrity manifest for raw data.

The manifest (docs/datasets/raw_checksums.csv by default) records, for every
file under data/raw/: relative path, size, SHA-256 hash, the time it was first
recorded and the file's modification time. Verifying against it detects
changed, missing and newly added files, plus byte-identical duplicates.

Raw files are only ever read. The manifest is the only file this module writes.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from src.data.loaders.formats import discover_files
from src.utils.paths import DATASET_DOCS_DIR

DEFAULT_MANIFEST = DATASET_DOCS_DIR / "raw_checksums.csv"
FIELDS = ["relative_path", "size_bytes", "sha256", "recorded_at", "file_modified_at"]
_CHUNK = 1 << 20  # 1 MiB


def sha256_file(path: Path) -> str:
    """Streaming SHA-256 of a file (constant memory)."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _mtime_iso(path: Path) -> str:
    return dt.datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def load_manifest(manifest: Path = DEFAULT_MANIFEST) -> dict[str, dict[str, str]]:
    """Read the manifest into {relative_path: row}. Missing file -> empty dict."""
    if not manifest.exists():
        return {}
    with manifest.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = set(FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Checksum manifest {manifest} is missing columns: {sorted(missing)}")
        return {row["relative_path"]: row for row in reader if row.get("relative_path")}


def save_manifest(rows: Iterable[dict[str, Any]], manifest: Path = DEFAULT_MANIFEST) -> None:
    manifest.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["relative_path"])
    tmp = manifest.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in FIELDS})
    tmp.replace(manifest)  # atomic: never leaves a half-written manifest


def duplicate_groups(hash_by_path: dict[str, str]) -> list[list[str]]:
    """Groups of paths whose contents are byte-identical."""
    groups: dict[str, list[str]] = defaultdict(list)
    for path, digest in hash_by_path.items():
        groups[digest].append(path)
    return sorted(sorted(p) for p in groups.values() if len(p) > 1)


def compare(raw_dir: Path, manifest: Path = DEFAULT_MANIFEST, quick: bool = False,
            progress: bool = False) -> dict[str, Any]:
    """Compare raw files with the manifest.

    quick=True trusts files whose size and modification time are unchanged
    (no re-hashing); the default re-hashes every file for a true verification.
    """
    recorded = load_manifest(manifest)
    files = discover_files(raw_dir)
    current: dict[str, Path] = {f.relative_to(raw_dir).as_posix(): f for f in files}
    iterator: Iterable[str] = current
    if progress and current:
        from tqdm import tqdm

        iterator = tqdm(list(current), desc="Hashing", unit="file")
    result: dict[str, Any] = {"manifest": str(manifest), "manifest_exists": manifest.exists(),
                              "raw_dir": str(raw_dir), "mode": "quick (size + mtime)" if quick else "full SHA-256",
                              "unchanged": [], "changed": [], "missing": [], "new": [], "duplicates": []}
    hashes: dict[str, str] = {}
    for rel in iterator:
        path = current[rel]
        size = path.stat().st_size
        old = recorded.get(rel)
        if quick and old and str(size) == old["size_bytes"] and _mtime_iso(path) == old["file_modified_at"]:
            hashes[rel] = old["sha256"]
            result["unchanged"].append(rel)
            continue
        digest = sha256_file(path)
        hashes[rel] = digest
        entry = {"relative_path": rel, "size_bytes": size, "sha256": digest,
                 "file_modified_at": _mtime_iso(path)}
        if old is None:
            result["new"].append(entry)
        elif old["sha256"] != digest:
            result["changed"].append({**entry, "recorded_sha256": old["sha256"],
                                      "recorded_size_bytes": old["size_bytes"], "recorded_at": old["recorded_at"]})
        else:
            result["unchanged"].append(rel)
    result["missing"] = [recorded[rel] for rel in sorted(set(recorded) - set(current))]
    result["duplicates"] = duplicate_groups(hashes)
    result["summary"] = {k: len(result[k]) for k in ("unchanged", "changed", "missing", "new", "duplicates")}
    result["ok"] = not result["changed"] and not result["missing"]
    return result


def record(raw_dir: Path, manifest: Path = DEFAULT_MANIFEST, update_changed: bool = False,
           prune_missing: bool = False, progress: bool = False) -> dict[str, Any]:
    """Add new files to the manifest.

    Changed files keep their ORIGINAL checksum unless ``update_changed`` is set,
    and missing files stay listed unless ``prune_missing`` is set, so a
    modification is never silently accepted.
    """
    result = compare(raw_dir, manifest, quick=False, progress=progress)
    rows = load_manifest(manifest)
    now = _now()
    for entry in result["new"]:
        rows[entry["relative_path"]] = {**entry, "recorded_at": now}
    if update_changed:
        for entry in result["changed"]:
            rows[entry["relative_path"]] = {k: entry[k] for k in ("relative_path", "size_bytes", "sha256",
                                                                  "file_modified_at")} | {"recorded_at": now}
    if prune_missing:
        for entry in result["missing"]:
            rows.pop(entry["relative_path"], None)
    save_manifest(rows.values(), manifest)
    result["recorded"] = {"added": len(result["new"]),
                          "updated": len(result["changed"]) if update_changed else 0,
                          "pruned": len(result["missing"]) if prune_missing else 0,
                          "total_entries": len(rows)}
    return result


def quick_status(raw_dir: Path, files: list[Path], manifest: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Cheap integrity hint for inspection reports (no hashing): new / missing / size-changed files."""
    if not manifest.exists():
        return {"manifest_exists": False, "manifest": str(manifest),
                "note": "No checksum manifest yet. Run `python main.py checksums record` after adding datasets."}
    try:
        recorded = load_manifest(manifest)
    except ValueError as exc:
        return {"manifest_exists": True, "manifest": str(manifest), "error": str(exc)}
    current = {f.relative_to(raw_dir).as_posix(): f for f in files}
    size_changed = [r for r, f in current.items() if r in recorded and str(f.stat().st_size) != recorded[r]["size_bytes"]]
    mtime_changed = [r for r, f in current.items() if r in recorded and r not in size_changed
                     and _mtime_iso(f) != recorded[r]["file_modified_at"]]
    return {"manifest_exists": True, "manifest": str(manifest),
            "recorded_files": len(recorded),
            "unrecorded_files": sorted(set(current) - set(recorded)),
            "missing_files": sorted(set(recorded) - set(current)),
            "size_changed_files": sorted(size_changed),
            "modified_time_changed_files": sorted(mtime_changed),
            "note": "Quick check only (no hashing). Run `python main.py checksums verify` for a full SHA-256 verification."}
