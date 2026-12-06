"""Build a locally hosted road basemap for docs/maps/traffic_osm_map.html (no external tile server).

Reads (read-only) the extracted OSM highway parquet; writes docs/maps/local_basemap_roads.js, which
defines window.LOCAL_BASEMAP = {classes: {<highway>: [[[lat,lon],...], ...]}} for major roads
(motorway..tertiary + links) in the Bengaluru study box. Geometry is simplified for size only.
Data (c) OpenStreetMap contributors, ODbL.
"""
import glob
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from shapely import wkb

ROOT = Path(__file__).resolve().parents[1]
PARQUET = sorted(glob.glob(str(ROOT / "data/interim/road_network/osm_highways/*.parquet")))
OUT = ROOT / "docs/maps/local_basemap_roads.js"
BOX = (77.3, 77.95, 12.7, 13.3)  # study-area box (configs/settings.yaml)
CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary",
           "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"]
TOL = 0.00008  # ~9 m simplification


def main() -> int:
    out = {c: [] for c in CLASSES}
    for f in PARQUET:
        t = pq.read_table(f, columns=["highway", "bbox", "geometry"])
        m = pc.is_in(t["highway"], value_set=pa.array(CLASSES))
        x0, y0 = pc.struct_field(t["bbox"], "xmin"), pc.struct_field(t["bbox"], "ymin")
        x1, y1 = pc.struct_field(t["bbox"], "xmax"), pc.struct_field(t["bbox"], "ymax")
        m = pc.and_(m, pc.and_(pc.and_(pc.less_equal(x0, BOX[1]), pc.greater_equal(x1, BOX[0])),
                               pc.and_(pc.less_equal(y0, BOX[3]), pc.greater_equal(y1, BOX[2]))))
        for r in t.filter(m).to_pylist():
            if r["geometry"] is None:
                continue
            g = wkb.loads(r["geometry"]).simplify(TOL)
            for part in (g.geoms if g.geom_type.startswith("Multi") else [g]):
                if len(part.coords) >= 2:
                    out[r["highway"]].append([[round(y, 5), round(x, 5)] for x, y in part.coords])
    OUT.write_text("window.LOCAL_BASEMAP=" + json.dumps({"classes": out}, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)", {k: len(v) for k, v in out.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
