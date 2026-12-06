"""(Re)generate a short _FOLDER_GUIDE.md in every data/raw/<category>/ folder.

The guides are generated from configs/dataset_categories.yaml, so edit the
YAML and re-run this script to keep them in sync. Guides are ignored by the
inspection and validation tools. Existing dataset files are never touched.

Usage:  python scripts/create_folder_guides.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.registry import load_categories  # noqa: E402
from src.utils.paths import RAW_DIR  # noqa: E402


def main() -> int:
    for key, cat in load_categories().items():
        folder = RAW_DIR / key
        folder.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# {cat.title} - raw data folder",
            "",
            cat.description,
            "",
            "## Place here",
            *[f"- {c}" for c in cat.contents],
            "",
            f"**Expected formats:** {', '.join(cat.extensions) if cat.extensions else 'any'}",
            "",
            "## Rules",
            "- Paste files exactly as downloaded; never edit them here (cleaning goes to data/processed/).",
            "- One sub-folder per source is recommended, e.g. `<source>_<yyyy-mm-dd>/`.",
            "- Extract .zip archives here; keep the licence / readme that came with the data next to it.",
            "- Add a row to docs/datasets/DATASET_CATALOG.csv for every dataset.",
            "- Then run `python main.py inspect` from the project root.",
            "",
            "See docs/datasets/DATASET_GUIDE.md for full details.",
            "",
        ]
        (folder / "_FOLDER_GUIDE.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"wrote {folder / '_FOLDER_GUIDE.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
