"""Map the 16 road/intersection names in the Bangalore traffic CSV to OpenStreetMap features.

Read-only on data/raw and on the extracted OSM parquet (data/interim/road_network/osm_highways).
Writes only:
  data/interim/traffic_osm_road_mapping.csv                 (the mapping)
  data/interim/osm_named_nodes_relations_cache.parquet      (cache of a one-off PBF scan)

Sources searched: highway ways (name, alt_name, old_name, loc_name, official_name), plus named OSM
nodes (inside the Bengaluru study box) and named relations from india-latest.osm.pbf.

match_status:
  MATCHED        exact name / alt_name match (or a transliteration variant, see match_basis) that
                 resolves to one place; roads whose name occurs in several places are narrowed to
                 the part around the traffic area's OSM place node.
  MANUAL_REVIEW  only a related name exists, or the match could not be placed near the traffic area.
  NOT_FOUND      nothing similar found.
"""
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
TRAFFIC = ROOT / "data/raw/traffic/Banglore_traffic_Dataset.csv"
PBF = ROOT / "data/raw/road_network/india-latest.osm.pbf"
PARQUET = sorted(glob.glob(str(ROOT / "data/interim/road_network/osm_highways/*.parquet")))
OUT = ROOT / "data/interim/traffic_osm_road_mapping.csv"
CACHE = ROOT / "data/interim/osm_named_nodes_relations_cache.parquet"
BOX = (77.3, 77.95, 12.7, 13.3)  # study-area box (configs/settings.yaml)
NAME_KEYS = ["name", "alt_name", "old_name", "loc_name", "name:en", "short_name"]
SKIP_HIGHWAY = {"bus_stop", "footway", "proposed", "platform"}
CLUSTER_GAP_KM = 3.0    # ways of one name further apart than this are different places
ANCHOR_RADIUS_KM = 3.0  # keep features within this distance of the traffic area's place node
RELATED_RADIUS_KM = 5.0
NEAR_DEG = 0.0015       # ~165 m, for "nearby ways"
KM = (105.0, 111.0)     # km per degree lon/lat at ~13N
# Transliteration variants of the same place name, applied to both sides before comparing.
VARIANTS = [(r"sarjapura", "sarjapur"),
            (r"yesh?wan?th?apura|yesh?wan?th?pura|yeswanthpur|yeshwanthpur", "yeshwantpur"),
            (r"marathalli", "marathahalli"), (r"jayanagara", "jayanagar"), (r"bellary", "ballari")]
GENERIC = {"road", "junction", "circle", "bridge", "flyover", "main", "signal", "cross", "street", "the"}
ROAD_HIGHWAYS = ["motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified",
                 "trunk_link", "primary_link", "secondary_link"]


def norm(s) -> str:
    if not isinstance(s, str):
        return ""
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    for pat, rep in VARIANTS:
        s = re.sub(pat, rep, s)
    return re.sub(r"\s+", " ", s).strip()


def km(lon, lat):
    return np.c_[np.asarray(lon, float) * KM[0], np.asarray(lat, float) * KM[1]]


# ---------------------------------------------------------------- data loading
def load_ways() -> pd.DataFrame:
    rows = []
    for f in PARQUET:
        t = pq.read_table(f, columns=["osm_way_id", "highway", "name", "tags", "bbox"])
        xmin, ymin = pc.struct_field(t["bbox"], "xmin"), pc.struct_field(t["bbox"], "ymin")
        m = pc.and_(pc.and_(pc.greater_equal(xmin, BOX[0]), pc.less_equal(xmin, BOX[1])),
                    pc.and_(pc.greater_equal(ymin, BOX[2]), pc.less_equal(ymin, BOX[3])))
        for r in t.filter(m).to_pylist():
            tags = dict(r["tags"] or [])
            names = [r["name"]] + [tags.get(k) for k in NAME_KEYS[1:] + ["official_name"]]
            names = [n for n in names if n]
            if not names:
                continue
            b = r["bbox"]
            rows.append({"id": r["osm_way_id"], "kind": "way", "highway": r["highway"] or "", "place": "",
                         "name": r["name"] or names[0], "all_names": names,
                         "lon": (b["xmin"] + b["xmax"]) / 2, "lat": (b["ymin"] + b["ymax"]) / 2,
                         "xmin": b["xmin"], "xmax": b["xmax"], "ymin": b["ymin"], "ymax": b["ymax"]})
    return pd.DataFrame(rows)


def scan_nodes_relations() -> pd.DataFrame:
    if CACHE.exists() and CACHE.stat().st_mtime > PBF.stat().st_mtime:
        return pd.read_parquet(CACHE)
    import osmium
    from osmium import filter as F
    print("scanning PBF for named nodes/relations (a few minutes) ...", flush=True)
    fp = osmium.FileProcessor(str(PBF), osmium.osm.NODE | osmium.osm.RELATION).with_filter(F.KeyFilter(*NAME_KEYS))
    rows = []
    for o in fp:
        lon = lat = None
        if o.is_node():
            if not o.location.valid():
                continue
            lon, lat = o.location.lon, o.location.lat
            if not (BOX[0] <= lon <= BOX[1] and BOX[2] <= lat <= BOX[3]):
                continue
        t = o.tags
        names = [t.get(k) for k in NAME_KEYS if t.get(k)]
        rows.append({"id": o.id, "kind": "node" if o.is_node() else "relation", "name": t.get("name") or names[0],
                     "all_names": names, "lon": lon, "lat": lat,
                     "highway": t.get("highway") or t.get("junction") or t.get("railway") or "",
                     "place": t.get("place") or ""})
    df = pd.DataFrame(rows)
    df.to_parquet(CACHE, index=False)
    return df


# ---------------------------------------------------------------- matching helpers
def area_anchor(area: str, nr: pd.DataFrame):
    """OSM place node (suburb/town/...) carrying the traffic area's name."""
    key = norm(area)
    p = nr[(nr.kind == "node") & (nr.place != "")]
    p = p[p.all_names.map(lambda ns: any(norm(n) == key for n in ns))]
    if p.empty:
        return None
    rank = {"suburb": 0, "town": 1, "city": 1, "neighbourhood": 2, "quarter": 2}
    return p.assign(r=p.place.map(lambda x: rank.get(x, 9))).sort_values("r").iloc[0]


def dist_to(g: pd.DataFrame, anchor) -> np.ndarray:
    return np.sqrt(((km(g.lon, g.lat) - km([anchor.lon], [anchor.lat])) ** 2).sum(1))


def n_clusters(g: pd.DataFrame) -> int:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    p = km(g.lon, g.lat)
    d = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1))
    return int(connected_components(csr_matrix(d < CLUSTER_GAP_KM), directed=False)[0])


def nearby_ways(g: pd.DataFrame, ways: pd.DataFrame, n=5) -> str:
    pts = g.dropna(subset=["lon"])
    if pts.empty:
        return ""
    lon, lat = pts.lon.mean(), pts.lat.mean()
    w = ways[ways.highway.isin(ROAD_HIGHWAYS) & (ways.xmin - NEAR_DEG <= lon) & (ways.xmax + NEAR_DEG >= lon)
             & (ways.ymin - NEAR_DEG <= lat) & (ways.ymax + NEAR_DEG >= lat) & (ways.name != "")]
    return "; ".join(f"{k} ({v})" for k, v in w.name.value_counts().head(n).items())


def make_row(road, area, kind, g, status, basis, note, ways):
    has_xy = g.lon.notna().any()
    return {"traffic_road_name": road, "matching_osm_name": "; ".join(sorted(set(g.name))),
            "osm_ids": ";".join(map(str, sorted(g.id))), "match_status": status, "traffic_area": area,
            "osm_feature_type": kind, "match_basis": basis, "osm_feature_count": len(g),
            "osm_tags": ";".join(sorted({x for x in list(g.highway) + list(g.place) if x})),
            "centroid_lon": round(g.lon.mean(), 5) if has_xy else "",
            "centroid_lat": round(g.lat.mean(), 5) if has_xy else "",
            "nearby_osm_ways": nearby_ways(g, ways) if kind != "way" else "", "notes": note}


def basis_of(row, road: str, key: str) -> str:
    if row["name"].strip().lower() == road.lower():
        return "exact_name"
    if norm(row["name"]) == key:
        return "name_spelling_variant"
    return "alt_name"


def resolve(road: str, area: str, ways: pd.DataFrame, nr: pd.DataFrame) -> list[dict]:
    allf = pd.concat([ways, nr], ignore_index=True)
    anchor = area_anchor(area, nr)
    key = norm(road)
    ex = allf[allf.all_names.map(lambda ns: any(norm(n) == key for n in ns))]
    ex = ex[(ex.kind != "way") | ~ex.highway.isin(SKIP_HIGHWAY)].copy()
    ex["basis"] = [basis_of(r, road, key) for _, r in ex.iterrows()]
    way_found = bool((ex.kind == "way").any())
    out, located = [], False
    for kind in ("way", "node", "relation"):
        for basis in ("exact_name", "name_spelling_variant", "alt_name"):
            g = ex[(ex.kind == kind) & (ex.basis == basis)]
            if g.empty:
                continue
            if kind != "way" and way_found and basis != "exact_name":
                continue  # nodes/relations that only carry the road as alt_name just corroborate a road way
            note = {"exact_name": "Exact name match.",
                    "name_spelling_variant": "Name matches after normalising a transliteration variant (e.g. Sarjapura/Sarjapur).",
                    "alt_name": "The road's name is stored in the alt_name/old_name/official_name tag of this feature."}[basis]
            status = "MATCHED"
            if kind in ("way", "node") and n_clusters(g) > 1:
                # the same name occurs in several places: use the OSM place node of the traffic area to choose
                if anchor is None:
                    status = "MANUAL_REVIEW"
                    note += f" Occurs in {n_clusters(g)} separate places and no OSM place node for '{area}' was found."
                else:
                    near = g[dist_to(g, anchor) <= ANCHOR_RADIUS_KM]
                    if len(near) == 0 and basis == "alt_name" and any(r["match_status"] == "MATCHED" and r["osm_feature_type"] == kind for r in out):
                        continue  # alt_name hits elsewhere in the city; a matched exact-name feature already exists
                    if len(near) == 0:
                        status = "MANUAL_REVIEW"
                        note += (f" Occurs in {n_clusters(g)} separate places, none within {ANCHOR_RADIUS_KM:g} km of OSM place "
                                 f"'{anchor['name']}' (node {anchor.id}).")
                    else:
                        note += (f" Occurs in several places; kept {len(near)} of {len(g)} within {ANCHOR_RADIUS_KM:g} km of OSM place "
                                 f"'{anchor['name']}' (node {anchor.id}); the rest are elsewhere in the city.")
                        g = near
            if kind == "node" and status == "MATCHED" and (g.place != "").all():
                note += " The feature is a place (locality), not a road."
            if kind == "relation":
                status = "MATCHED" if located else "MANUAL_REVIEW"
                note += (" Relation has no coordinates; a located feature above has the same name." if located else
                         " Relation has no coordinates and no located way/node corroborates it.")
            else:
                located = located or status == "MATCHED"
            out.append(make_row(road, area, kind, g, status, basis, note, ways))
    if out:
        return out
    # no exact match: features that contain all the key words of the name
    toks = [t for t in key.split() if t not in GENERIC]
    if toks:
        rel = allf[allf.name.map(lambda n: all(t in norm(n).split() for t in toks))]
        rel = rel[(rel.kind == "way") | (rel.highway != "")]
        rel = rel[(rel.kind != "way") | ~rel.highway.isin(SKIP_HIGHWAY)]
        if anchor is not None and len(rel):
            xy = rel.assign(lon=rel.lon.fillna(anchor.lon), lat=rel.lat.fillna(anchor.lat))
            rel = rel[dist_to(xy, anchor) <= RELATED_RADIUS_KM]
        for kind, g in rel.groupby("kind"):
            out.append(make_row(road, area, kind, g, "MANUAL_REVIEW", "related_name",
                                "No exact match; features sharing the key words of the name. Confirm it is the same place.", ways))
    if out:
        return out
    return [{"traffic_road_name": road, "matching_osm_name": "", "osm_ids": "", "match_status": "NOT_FOUND",
             "traffic_area": area, "osm_feature_type": "", "match_basis": "", "osm_feature_count": 0, "osm_tags": "",
             "centroid_lon": "", "centroid_lat": "", "nearby_osm_ways": "",
             "notes": "Nothing similar found in ways, nodes or relations."}]


def main() -> int:
    t = pd.read_csv(TRAFFIC, usecols=["Road/Intersection Name", "Area Name"]).drop_duplicates()
    ways, nr = load_ways(), scan_nodes_relations()
    out = []
    for road, area in sorted(zip(t["Road/Intersection Name"], t["Area Name"])):
        out += resolve(road, area, ways, nr)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(OUT, index=False, encoding="utf-8")
    print(f"wrote {OUT} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
