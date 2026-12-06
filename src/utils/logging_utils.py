"""Project-wide logging: console + rotating file in logs/."""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler

from src.utils.paths import LOGS_DIR

_CONFIGURED = False


def get_logger(name: str = "ecoroute") -> logging.Logger:
    """Return a logger that writes to the console and logs/ecoroute.log."""
    global _CONFIGURED
    if not _CONFIGURED:
        level = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
        root = logging.getLogger("ecoroute")
        root.setLevel(level)
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter("%(levelname)-7s %(message)s"))
        console.setLevel(logging.WARNING)  # keep the console output focused on results
        root.addHandler(console)

        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            LOGS_DIR / "ecoroute.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
        root.propagate = False
        _CONFIGURED = True
    return logging.getLogger(name if name.startswith("ecoroute") else f"ecoroute.{name}")
