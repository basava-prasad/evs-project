"""Configuration loading (YAML files in configs/ plus optional .env)."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import yaml
from dotenv import load_dotenv

from src.utils.paths import CONFIG_DIR, PROJECT_ROOT

# Load .env once on import; silently does nothing if the file is absent.
load_dotenv(PROJECT_ROOT / ".env")


@lru_cache(maxsize=None)
def load_yaml(filename: str) -> dict[str, Any]:
    """Load a YAML file from configs/ and return its contents as a dict."""
    path = CONFIG_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def get_settings() -> dict[str, Any]:
    """Tool settings from configs/settings.yaml."""
    return load_yaml("settings.yaml")
