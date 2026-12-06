"""Read-only inspection of generic XML, images and archives."""
from __future__ import annotations

import tarfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from src.data.loaders.formats import full_suffix
from src.utils.formatting import truncate


def inspect_xml(path: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Root element, element-tag frequencies and depth-1 structure of an XML file."""
    max_elements = settings["inspection"]["xml_max_elements"]
    tags: Counter = Counter()
    root, processed, truncated = None, 0, False
    for event, elem in ET.iterparse(path, events=("start", "end")):
        if event == "start":
            if root is None:
                root = elem
            continue
        tags[elem.tag] += 1
        processed += 1
        if processed % 100_000 == 0 and root is not None:
            root.clear()
        if processed >= max_elements:
            truncated = True
            break
    return {
        "root_tag": root.tag if root is not None else None,
        "root_attributes": {k: truncate(v, 100) for k, v in (root.attrib.items() if root is not None else [])},
        "element_tag_counts": dict(tags.most_common(30)),
        "notes": [f"Stopped after {max_elements:,} elements (counts are partial)."] if truncated else [],
    }


def inspect_image(path: Path) -> dict[str, Any]:
    """Image dimensions and colour mode (opened lazily; pixel data is not decoded)."""
    from PIL import Image

    with Image.open(path) as img:
        return {"format": img.format, "width": img.width, "height": img.height, "mode": img.mode}


def verify_image(path: Path) -> None:
    """Raise if an image file is truncated or corrupt."""
    from PIL import Image

    with Image.open(path) as img:
        img.verify()


def inspect_archive(path: Path) -> dict[str, Any]:
    """List archive contents WITHOUT extracting anything."""
    suffix = full_suffix(path)
    entries: list[tuple[str, int]] = []
    if suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            entries = [(i.filename, i.file_size) for i in zf.infolist() if not i.is_dir()]
    elif suffix in (".tar", ".tar.gz", ".tgz"):
        with tarfile.open(path) as tf:
            entries = [(m.name, m.size) for m in tf.getmembers() if m.isfile()]
    else:
        return {"notes": [f"Contents of '{suffix}' archives are not listed. Extract it into this folder "
                          "and re-run the inspection."]}
    extensions = Counter(full_suffix(Path(name)) or "(none)" for name, _ in entries)
    return {
        "entry_count": len(entries),
        "uncompressed_bytes": sum(size for _, size in entries),
        "extensions": dict(extensions.most_common()),
        "first_entries": [name for name, _ in entries[:20]],
        "notes": ["Archives are not inspected internally. Extract the contents into this category "
                  "folder (keep the archive elsewhere or delete it) and re-run the inspection."],
    }
