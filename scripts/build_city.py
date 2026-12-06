"""Build the Bengaluru routing data used by the web app (read-only on data/raw).

    python main.py build-city                 # OSM extras (signals, turn bans, places) + road graph
    python main.py build-city --skip-extras   # rebuild only the road graph

Steps
-----
1. Scan the OSM PBF for what the highway-way extract does not contain: traffic-signal nodes, turn-restriction
   relations and named places (amenities, shops, parks, stations, neighbourhoods) for the search box.
2. Build one directed road graph for the whole study area and save it as compact arrays, so the web app starts in
   seconds instead of rebuilding the graph for every request.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd  # noqa: E402

from src.routing import city_data as cd  # noqa: E402
from src.utils.paths import get_raw_dir  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="main.py build-city", description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", type=Path, default=get_raw_dir() / "road_network" / "india-latest.osm.pbf")
    ap.add_argument("--skip-extras", action="store_true", help="reuse the previously extracted signals/places")
    a = ap.parse_args(argv)
    t0 = time.time()
    if not a.skip_extras:
        if not a.source.is_file():
            print(f"error: PBF not found: {a.source}")
            return 2
        cd.extract_osm_extras(a.source, log=lambda m: print(f"  [{time.time() - t0:6.0f} s] {m}", flush=True))
    print(f"  [{time.time() - t0:6.0f} s] building the road graph ...", flush=True)
    try:
        info = cd.build_city_graph()
    except FileNotFoundError as e:
        print(f"error: {e}. Run 'python main.py extract-roads' first.")
        return 2
    print(f"  [{time.time() - t0:6.0f} s] graph: {info['nodes']:,} nodes, {info['edges']:,} directed edges, "
          f"{info['ways']:,} roads, {info['signal_nodes']:,} signals, {info['turn_restrictions_applied']:,} turn rules")
    places = pd.read_parquet(cd.PLACES_FILE) if cd.PLACES_FILE.is_file() else pd.DataFrame()
    print(f"  places searchable: {len(places):,}  ->  {cd.CITY_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
