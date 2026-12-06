"""Canonical project paths.

All paths are derived from this file's location, so scripts work no matter
which directory they are launched from.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"

CONFIG_DIR = PROJECT_ROOT / "configs"
DOCS_DIR = PROJECT_ROOT / "docs"
DATASET_DOCS_DIR = DOCS_DIR / "datasets"
REPORTS_DIR = DATASET_DOCS_DIR / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"
MODELS_DIR = PROJECT_ROOT / "models"


def _env_path(var: str, default: Path) -> Path:
    """Return the path from environment variable ``var`` if set, else ``default``."""
    value = os.getenv(var, "").strip()
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_raw_dir() -> Path:
    """Raw-data directory (overridable with ECOROUTE_RAW_DATA_DIR)."""
    return _env_path("ECOROUTE_RAW_DATA_DIR", RAW_DIR)


def get_reports_dir() -> Path:
    """Report output directory (overridable with ECOROUTE_REPORTS_DIR)."""
    return _env_path("ECOROUTE_REPORTS_DIR", REPORTS_DIR)
