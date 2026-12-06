"""Dataset category registry, loaded from configs/dataset_categories.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.data.loaders.formats import full_suffix
from src.utils.config import load_yaml


@dataclass(frozen=True)
class DatasetCategory:
    """One raw-data category (== one folder under data/raw/)."""

    key: str
    title: str
    description: str
    extensions: tuple[str, ...]
    processed_folder: str | None
    contents: tuple[str, ...] = field(default_factory=tuple)

    @property
    def raw_folder(self) -> str:
        return f"data/raw/{self.key}/"

    def accepts(self, path: Path) -> bool:
        """True if the file format is expected for this category (empty list = any)."""
        if not self.extensions:
            return True
        return full_suffix(path) in self.extensions or path.suffix.lower() in self.extensions


def load_categories() -> dict[str, DatasetCategory]:
    """Return all categories keyed by folder name, in config order."""
    raw = load_yaml("dataset_categories.yaml")
    categories: dict[str, DatasetCategory] = {}
    for key, spec in raw.items():
        categories[key] = DatasetCategory(
            key=key,
            title=spec.get("title", key),
            description=" ".join(str(spec.get("description", "")).split()),
            extensions=tuple(e.lower() for e in spec.get("extensions") or []),
            processed_folder=spec.get("processed_folder"),
            contents=tuple(spec.get("contents") or []),
        )
    return categories


def resolve_category(path: Path, raw_dir: Path,
                     categories: dict[str, DatasetCategory]) -> tuple[str, DatasetCategory | None]:
    """Map a file to its category using ONLY its folder location.

    Returns ``(folder_label, category_or_None)``. ``None`` means the file is in
    the root of data/raw/ or in a folder that is not a registered category.
    """
    rel = path.relative_to(raw_dir)
    if len(rel.parts) < 2:
        return "(data/raw root)", None
    folder = rel.parts[0]
    return folder, categories.get(folder)
