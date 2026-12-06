"""File-format detection based on file extensions.

A *kind* groups extensions that share one reader (e.g. ``vector`` covers
GeoJSON, Shapefile and GeoPackage). Detection never opens the file.
"""
from __future__ import annotations

from pathlib import Path

# Compound suffixes that must be matched before the plain suffix.
MULTI_SUFFIXES = (".osm.pbf", ".csv.gz", ".tsv.gz", ".tar.gz", ".shp.xml", ".aux.xml")

KIND_BY_SUFFIX: dict[str, str] = {}


def _register(kind: str, *suffixes: str) -> None:
    for suffix in suffixes:
        KIND_BY_SUFFIX[suffix] = kind


_register("csv", ".csv", ".tsv", ".csv.gz", ".tsv.gz")
_register("excel", ".xlsx", ".xlsm", ".xls")
_register("json", ".json", ".jsonl", ".ndjson")
_register("parquet", ".parquet", ".pq")
_register("netcdf", ".nc", ".netcdf", ".nc4", ".cdf")
_register("vector", ".geojson", ".shp", ".gpkg", ".kml", ".fgb", ".gml")
_register("graphml", ".graphml")
_register("osm_xml", ".osm")
_register("osm_pbf", ".osm.pbf", ".pbf")
_register("raster", ".tif", ".tiff", ".asc", ".dem", ".hgt", ".img", ".vrt")
_register("xml", ".xml")
_register("image", ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp")
_register("archive", ".zip", ".tar", ".tar.gz", ".tgz", ".gz", ".7z", ".rar", ".bz2")
_register("documentation", ".pdf", ".md", ".txt", ".docx", ".doc", ".html", ".htm", ".rtf")
# Companion files that belong to a Shapefile / raster and are read together with it.
_register("sidecar", ".shx", ".dbf", ".prj", ".cpg", ".sbn", ".sbx", ".qix", ".qmd",
          ".shp.xml", ".aux.xml", ".tfw", ".tifw", ".ovr", ".hdr", ".aux")

TABULAR_KINDS = frozenset({"csv", "excel", "json", "parquet"})
GEOSPATIAL_KINDS = frozenset({"vector", "graphml", "osm_xml", "osm_pbf", "raster"})

# Files that are never datasets (OS clutter, project folder guides, lock files).
IGNORED_NAMES = frozenset({".gitkeep", "thumbs.db", "desktop.ini", ".ds_store", "_folder_guide.md"})
IGNORED_PREFIXES = ("~$", ".~lock")


def full_suffix(path: Path) -> str:
    """Lower-case suffix, recognising compound suffixes such as ``.osm.pbf``."""
    name = path.name.lower()
    for suffix in MULTI_SUFFIXES:
        if name.endswith(suffix):
            return suffix
    return path.suffix.lower()


def base_name(path: Path) -> str:
    """File name without its (compound) suffix, lower-cased."""
    name = path.name.lower()
    suffix = full_suffix(path)
    return name[: len(name) - len(suffix)] if suffix else name


def detect_kind(path: Path) -> str:
    """Return the reader kind for ``path`` or ``"unsupported"``."""
    return KIND_BY_SUFFIX.get(full_suffix(path), "unsupported")


def is_ignored(path: Path) -> bool:
    """True for files that should never be treated as datasets."""
    name = path.name.lower()
    return name in IGNORED_NAMES or name.startswith(IGNORED_PREFIXES)


def discover_files(raw_dir: Path) -> list[Path]:
    """All dataset candidate files under raw_dir (OS clutter and folder guides excluded)."""
    if not raw_dir.exists():
        return []
    return sorted(p for p in raw_dir.rglob("*") if p.is_file() and not is_ignored(p))


def find_primary_for_sidecar(path: Path) -> Path | None:
    """Return the Shapefile / raster a sidecar file belongs to, if present."""
    stem = base_name(path)
    for sibling in path.parent.iterdir():
        if sibling == path or not sibling.is_file():
            continue
        if base_name(sibling) == stem and detect_kind(sibling) in ("vector", "raster"):
            return sibling
    return None
