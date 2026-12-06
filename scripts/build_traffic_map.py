"""Build an interactive Bengaluru map of the 16 traffic locations and their matched OSM geometry.

Inputs (read-only): data/interim/traffic_osm_road_mapping.csv, data/raw/traffic/*.csv,
                    data/interim/road_network/osm_highways/*.parquet,
                    data/interim/osm_named_nodes_relations_cache.parquet
Output:             docs/maps/traffic_osm_map.html  (self-contained page; Leaflet from cdnjs, OSM tiles)

Rules
- Road locations (a matched way exists): draw the matched ways as the road geometry.
- Junction / circle locations (matched only to nodes): the nodes are used ONLY to place the marker
  (median position). Bus stops and place (locality) nodes are never drawn as road segments. The
  road segments shown for a junction are real OSM highway ways within NEAR_M metres of that point.
- Locality-only match (a place node, no road): marker only, flagged uncertain.
- Status colours (verified dark red, uncertain orange, unmatched purple): verified = MATCHED to a road way, or an exact-name junction node; uncertain =
  MANUAL_REVIEW, related name only, or locality/place only; unmatched = NOT_FOUND.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from shapely import wkb
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
MAPPING = ROOT / "data/interim/traffic_osm_road_mapping.csv"
TRAFFIC = ROOT / "data/raw/traffic/Banglore_traffic_Dataset.csv"
CACHE = ROOT / "data/interim/osm_named_nodes_relations_cache.parquet"
PARQUET = sorted(glob.glob(str(ROOT / "data/interim/road_network/osm_highways/*.parquet")))
OUT = ROOT / "docs/maps/traffic_osm_map.html"
NEAR_M = 150.0
ROAD_CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary",
                "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"]
NOT_ROAD_NODE_TAGS = {"bus_stop", "quarter", "suburb", "neighbourhood", "stop", "station"}
KM = np.array([105.0, 111.0])
M_PER_DEG = np.array([105000.0, 111000.0])


def metres(a, b):
    return float(np.sqrt((((np.asarray(a) - np.asarray(b)) * M_PER_DEG) ** 2).sum()))


def coords(geom):
    """GeoJSON-style [lat, lon] lists (Leaflet order), 5 decimals."""
    parts = geom.geoms if geom.geom_type.startswith("Multi") else [geom]
    return [[[round(y, 5), round(x, 5)] for x, y in p.coords] for p in parts]


def main() -> int:
    mp = pd.read_csv(MAPPING, dtype=str, keep_default_na=False)
    nr = pd.read_parquet(CACHE)
    nodes = nr[nr.kind == "node"].set_index("id")
    tr = pd.read_csv(TRAFFIC)
    stats = (tr.groupby("Road/Intersection Name")
             .agg(area=("Area Name", "first"), rows=("Date", "size"), first=("Date", "min"), last=("Date", "max"),
                  volume=("Traffic Volume", "mean"), speed=("Average Speed", "mean"),
                  congestion=("Congestion Level", "mean")).round(1))

    # ---- decide per location what to draw
    locs = {}
    way_ids = {}
    for road, g in mp.groupby("traffic_road_name", sort=True):
        w = g[g.osm_feature_type == "way"]
        better = w[w.match_basis.isin(["exact_name", "name_spelling_variant"])]
        w = better if len(better) else w  # alt_name-only roads (e.g. CMH Road) keep their alt_name ways
        w = w[w.match_status == "MATCHED"]
        n = g[g.osm_feature_type == "node"]
        loc = {"name": road, "area": stats.loc[road, "area"], "notes": "; ".join(sorted(set(g.notes)))[:1200],
               "osm_ids_way": [], "kind": None}
        if len(w):
            ids = [int(i) for s in w.osm_ids for i in s.split(";") if i]
            way_ids[road] = ids
            loc.update(kind="road", status="verified", osm_names=sorted({x.strip() for s in w.matching_osm_name for x in s.split(";")})[:6],
                       basis=", ".join(sorted(set(w.match_basis))), n_ways=len(ids))
        elif len(n):
            nid = [int(i) for s in n.osm_ids for i in s.split(";") if i]
            nn = nodes.loc[[i for i in nid if i in nodes.index]]
            road_like = nn[~nn.highway.isin(NOT_ROAD_NODE_TAGS) & (nn.place == "")]
            sig = nn[nn.highway.isin(["traffic_signals"])]
            exact_ids = [int(i) for x in n[n.match_basis == "exact_name"].osm_ids for i in x.split(";") if i]
            ex_nodes = nodes.loc[[i for i in exact_ids if i in nodes.index]]
            # the traffic name itself is a locality (exact-name node is a place): no road to draw
            only_locality = bool(len(ex_nodes)) and (ex_nodes.place != "").all()
            use = ex_nodes if only_locality else (sig if len(sig) else nn)  # signals are the most precise position; otherwise median of the named nodes
            pos = [float(use.lon.median()), float(use.lat.median())]
            related = (n.match_basis == "related_name").any()
            status = "uncertain" if (related or only_locality or (g.match_status != "MATCHED").any()) else "verified"
            loc.update(kind="locality" if only_locality else "junction", status=status, pos=pos,
                       osm_names=sorted({x.strip() for s in n.matching_osm_name for x in s.split(";")})[:6],
                       basis=", ".join(sorted(set(n.match_basis))), n_ways=0,
                       node_tags=sorted({t for s in n.osm_tags for t in s.split(";") if t}))
        else:
            loc.update(kind="none", status="unmatched", osm_names=[], basis="", n_ways=0)
        locs[road] = loc

    # ---- one pass over the OSM parquet: matched ways + nearby ways for junctions
    jpts = {r: l["pos"] for r, l in locs.items() if l["kind"] == "junction"}  # localities get no nearby segments
    boxes = [(p[0] - 0.003, p[1] - 0.003, p[0] + 0.003, p[1] + 0.003) for p in jpts.values()]
    want = pa.array([i for v in way_ids.values() for i in v], type=pa.int64())
    ways_geom, nearby = {}, {r: {} for r in jpts}
    for f in PARQUET:
        t = pq.read_table(f, columns=["osm_way_id", "highway", "name", "bbox", "geometry"])
        m = pc.is_in(t["osm_way_id"], value_set=want)
        if boxes:
            x0, y0 = pc.struct_field(t["bbox"], "xmin"), pc.struct_field(t["bbox"], "ymin")
            x1, y1 = pc.struct_field(t["bbox"], "xmax"), pc.struct_field(t["bbox"], "ymax")
            for bx in boxes:
                hit = pc.and_(pc.and_(pc.less_equal(x0, bx[2]), pc.greater_equal(x1, bx[0])),
                              pc.and_(pc.less_equal(y0, bx[3]), pc.greater_equal(y1, bx[1])))
                m = pc.or_(m, pc.and_(hit, pc.is_in(t["highway"], value_set=pa.array(ROAD_CLASSES))))
        for r in t.filter(m).to_pylist():
            if r["geometry"] is None:
                continue
            g = wkb.loads(r["geometry"])
            wid = r["osm_way_id"]
            for road, ids in way_ids.items():
                if wid in set(ids):
                    ways_geom.setdefault(road, []).append({"id": wid, "name": r["name"] or "", "hw": r["highway"], "xy": coords(g)})
            if r["highway"] in ROAD_CLASSES:
                for road, p in jpts.items():
                    # distance in metres, measured in a local lon/lat scale
                    d = min(metres(np.array(c), np.array(p)) for c in _nearest(g, p))
                    if d <= NEAR_M:
                        nearby[road][wid] = {"id": wid, "name": r["name"] or "(unnamed)", "hw": r["highway"],
                                             "d": round(d), "xy": coords(g)}

    # ---- assemble payload
    out = []
    for road, l in locs.items():
        s = stats.loc[road]
        rec = {k: v for k, v in l.items() if k != "osm_ids_way"}
        rec["stats"] = {"rows": int(s.rows), "from": s["first"], "to": s["last"], "volume": float(s.volume),
                        "speed": float(s.speed), "congestion": float(s.congestion)}
        rec["ways"] = ways_geom.get(road, [])
        rec["nearby"] = sorted(nearby.get(road, {}).values(), key=lambda x: x["d"])
        if l["kind"] == "road" and rec["ways"]:
            # marker: point on the matched road nearest to the OSM place node of the traffic area
            anchor = nr[(nr.kind == "node") & (nr.place != "")]
            anchor = anchor[anchor.name.str.lower() == str(l["area"]).lower()]
            ref = (float(anchor.iloc[0].lon), float(anchor.iloc[0].lat)) if len(anchor) else None
            pts = np.array([[c[1], c[0]] for w in rec["ways"] for part in w["xy"] for c in part])
            if ref is None:
                ref = tuple(np.median(pts, axis=0))
            i = int(np.argmin((((pts - np.array(ref)) * M_PER_DEG) ** 2).sum(1)))
            rec["pos"] = [float(pts[i][0]), float(pts[i][1])]
        out.append(rec)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(TEMPLATE.replace("/*DATA*/", json.dumps(out, ensure_ascii=False, separators=(",", ":"))), encoding="utf-8")
    cnt = pd.Series([r["status"] for r in out]).value_counts().to_dict()
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB); status counts {cnt}")
    for r in out:
        print(f"  {r['name']:22s} {r['kind']:9s} {r['status']:9s} ways={len(r['ways']):4d} nearby={len(r['nearby'])}")
    return 0


def _nearest(geom, p):
    """Vertices plus the projection of p on the line, as lon/lat points (cheap nearest-point approximation)."""
    pts = geom.geoms if geom.geom_type.startswith("Multi") else [geom]
    res = []
    for line in pts:
        q = line.interpolate(line.project(Point(p)))
        res.append((q.x, q.y))
    return res


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="strict-origin-when-cross-origin">
<title>Bengaluru Traffic Locations on OSM</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<style>
:root{--bg:#fff;--fg:#1c2126;--muted:#5b6670;--panel:#f6f7f9;--line:#d8dde3;
--verified:#7a0c12;--uncertain:#d97a00;--unmatched:#6a3d9a;--base:#aab3bd;}
@media (prefers-color-scheme:dark){:root{--bg:#14181c;--fg:#e8ecf0;--muted:#9aa5b0;--panel:#1d2329;--line:#333c45;
--verified:#a3141c;--uncertain:#f2a03d;--unmatched:#b58be0;--base:#56616c;}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,Segoe UI,Roboto,sans-serif;display:flex;height:100vh}
#side{width:340px;max-width:42vw;overflow:auto;background:var(--panel);border-right:1px solid var(--line);padding:14px 16px}
#map{flex:1;min-width:0}
h1{font-size:17px;margin:0 0 4px}
p.sub{margin:0 0 12px;color:var(--muted);font-size:12.5px}
.legend,.toggles{display:flex;flex-wrap:wrap;gap:6px 14px;margin:8px 0 12px}
.sw{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:5px;vertical-align:-1px}
label{cursor:pointer;font-size:13px}
ul{list-style:none;margin:0;padding:0}
li button{all:unset;display:flex;gap:8px;align-items:center;width:100%;padding:7px 4px;border-bottom:1px solid var(--line);cursor:pointer}
li button:hover,li button:focus-visible{background:color-mix(in srgb,var(--fg) 8%,transparent)}
li small{color:var(--muted);display:block}
.dot{width:11px;height:11px;border-radius:50%;flex:none}
.note{font-size:11.5px;color:var(--muted);margin-top:12px}
.pop b{font-size:14px}.pop table{border-collapse:collapse;margin-top:5px}.pop td{padding:1px 8px 1px 0;font-size:12.5px}
.pop .m{color:#666}
@media (max-width:700px){body{flex-direction:column}#side{width:100%;max-width:none;height:38vh;border-right:0;border-bottom:1px solid var(--line)}}
</style>
</head>
<body>
<aside id="side">
  <h1>Bengaluru traffic locations</h1>
  <p class="sub">16 locations from the Bangalore traffic dataset, matched to OpenStreetMap (Geofabrik India extract, 2026-11-09).</p>
  <div class="legend" aria-label="Legend">
    <span><i class="sw" style="background:var(--verified)"></i>Verified (<span id="c-verified">0</span>)</span>
    <span><i class="sw" style="background:var(--uncertain)"></i>Uncertain (<span id="c-uncertain">0</span>)</span>
    <span><i class="sw" style="background:var(--unmatched)"></i>Unmatched (<span id="c-unmatched">0</span>)</span>
  </div>
  <div class="toggles">
    <label><input type="checkbox" id="t-roads" checked> Matched roads</label>
    <label><input type="checkbox" id="t-near" checked> Junction road segments</label>
    <label><input type="checkbox" id="t-mark" checked> Location markers</label>
  </div>
  <ul id="list"></ul>
  <p class="note"><b>Verified</b>: the traffic name matches an OSM road way, or an exact-name junction node. <b>Uncertain</b>: only a related name or a locality was found. Bus-stop and locality nodes only position a marker; they are never drawn as roads. Junction segments are OSM highway ways within 150 m. Road data &copy; OpenStreetMap contributors (ODbL).</p>
</aside>
<div id="map" role="application" aria-label="Map of traffic locations"></div>
<script src="tile_config.js" onerror="void 0"></script>
<script src="local_basemap_roads.js" onerror="void 0"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<script>
const DATA = /*DATA*/;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const col = s => css('--' + s);
const map = L.map('map', {preferCanvas:true}).setView([12.97, 77.6], 11);
// Basemap: configured in docs/maps/tile_config.js (local, gitignored; never embedded here).
// Default provider is CARTO, which requires an API key; without one no tiles are requested.
const TC = window.TILE_CONFIG || {};
const PROVIDERS = {
  carto: {url:'https://{s}.basemaps.cartocdn.com/{style}/{z}/{x}/{y}{r}.png?key={key}', subdomains:'abcd', maxZoom:20,
          style: TC.style || 'rastertiles/voyager', needsKey:true,
          attribution:'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>'}
};
const P = TC.provider === 'custom' ? {url:TC.url, subdomains:TC.subdomains||'abc', maxZoom:TC.maxZoom||19, style:'', needsKey:false, attribution:TC.attribution||''}
                                   : PROVIDERS[TC.provider || 'carto'];
const note = document.createElement('p'); note.className = 'note';
if (P && P.url && (!P.needsKey || TC.key) && P.attribution) {
  L.tileLayer(P.url, {subdomains:P.subdomains, maxZoom:P.maxZoom, style:P.style, key:TC.key||'', attribution:P.attribution}).addTo(map);
} else if (window.LOCAL_BASEMAP) {
  // Locally hosted layer: major OSM roads drawn from local_basemap_roads.js (no external requests).
  map.createPane('base').style.zIndex = 250;
  const W = {motorway:2.4, trunk:2.2, primary:1.8, secondary:1.4, tertiary:1}, rend = L.canvas({pane:'base'});
  Object.entries(window.LOCAL_BASEMAP.classes).forEach(([cls, lines]) => {
    const w = W[cls.replace('_link','')] || 1;
    lines.forEach(l => L.polyline(l, {pane:'base', renderer:rend, color:col('base'), weight:cls.endsWith('_link') ? w * .8 : w, opacity:.9, interactive:false}).addTo(map));
  });
  map.attributionControl.addAttribution('Basemap: major roads from OpenStreetMap contributors (ODbL), hosted locally');
  note.innerHTML = '<b>Local basemap.</b> No tile server is used. For street tiles, add a key in <code>docs/maps/tile_config.js</code>.';
  document.getElementById('side').appendChild(note);
} else {
  note.innerHTML = '<b>No basemap loaded.</b> Run <code>scripts/build_local_basemap.py</code> or add a tile key in <code>docs/maps/tile_config.js</code>.';
  document.getElementById('side').appendChild(note);
  map.attributionControl.addAttribution('Road data &copy; OpenStreetMap contributors');
}
const gRoads = L.layerGroup().addTo(map), gNear = L.layerGroup().addTo(map), gMark = L.layerGroup().addTo(map);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const KIND = {road:'Road', junction:'Junction / circle', locality:'Locality only (no road)', none:'No match'};
function popup(d){
  const s = d.stats, nm = d.osm_names.length ? esc(d.osm_names.join('; ')) : '-';
  return `<div class="pop"><b>${esc(d.name)}</b><br><span class="m">${esc(d.area)} &middot; ${KIND[d.kind]} &middot; ${d.status}</span>
  <table><tr><td class="m">OSM name</td><td>${nm}</td></tr>
  <tr><td class="m">Match basis</td><td>${esc(d.basis||'-')}</td></tr>
  ${d.kind==='road'?`<tr><td class="m">Road ways</td><td>${d.n_ways} (${d.ways.length} drawn)</td></tr>`:''}
  ${d.kind==='junction'?`<tr><td class="m">Nearby segments</td><td>${d.nearby.length} within 150 m</td></tr>`:''}
  <tr><td class="m">Avg volume</td><td>${s.volume.toLocaleString(undefined,{maximumFractionDigits:0})}</td></tr>
  <tr><td class="m">Avg speed</td><td>${s.speed.toFixed(1)}</td></tr>
  <tr><td class="m">Avg congestion</td><td>${s.congestion.toFixed(1)}</td></tr>
  <tr><td class="m">Records</td><td>${s.rows} (${s.from} to ${s.to})</td></tr></table>
  <div class="m" style="margin-top:5px;max-width:300px;font-size:11.5px">${esc(d.notes)}</div></div>`;
}
const markers = {}, bounds = {};
DATA.forEach(d => {
  const c = col(d.status), pts = [];
  d.ways.forEach(w => w.xy.forEach(p => { pts.push(...p);
    L.polyline(p, {color:c, weight:5, opacity:.85}).bindTooltip(`${esc(w.name||'(unnamed)')} &middot; ${w.hw} &middot; way ${w.id}`, {sticky:true}).addTo(gRoads); }));
  d.nearby.forEach(w => w.xy.forEach(p => { pts.push(...p);
    L.polyline(p, {color:c, weight:4, opacity:.8, dashArray:'6 5'}).bindTooltip(`${esc(w.name)} &middot; ${w.hw} &middot; ${w.d} m from ${esc(d.name)}`, {sticky:true}).addTo(gNear); }));
  if (d.pos){
    const ll = [d.pos[1], d.pos[0]]; pts.push(ll);
    const shape = d.kind === 'road' ? {radius:8} : {radius:9};
    markers[d.name] = L.circleMarker(ll, {...shape, color:'#fff', weight:2, fillColor:c, fillOpacity:1}).bindPopup(popup(d)).bindTooltip(esc(d.name)).addTo(gMark);
  }
  bounds[d.name] = pts.length ? L.latLngBounds(pts) : null;
});
const list = document.getElementById('list');
const cnt = {verified:0, uncertain:0, unmatched:0};
DATA.forEach(d => { cnt[d.status]++;
  const li = document.createElement('li'), b = document.createElement('button');
  b.innerHTML = `<span class="dot" style="background:${col(d.status)}"></span><span>${esc(d.name)}<small>${esc(d.area)} &middot; ${KIND[d.kind]}</small></span>`;
  b.onclick = () => { const bb = bounds[d.name]; if (bb) map.fitBounds(bb.pad(.4), {maxZoom:16}); const m = markers[d.name]; if (m) m.openPopup(); };
  li.appendChild(b); list.appendChild(li); });
Object.keys(cnt).forEach(k => document.getElementById('c-' + k).textContent = cnt[k]);
[['t-roads', gRoads], ['t-near', gNear], ['t-mark', gMark]].forEach(([id, g]) =>
  document.getElementById(id).onchange = e => e.target.checked ? g.addTo(map) : map.removeLayer(g));
// deep link: traffic_osm_map.html#100%20Feet%20Road opens that location
const want = decodeURIComponent(location.hash.slice(1));
if (want && bounds[want]) { map.fitBounds(bounds[want].pad(.3), {maxZoom:17}); markers[want] && markers[want].openPopup(); }
const all = Object.values(markers).map(m => m.getLatLng());
if (all.length && !(want && bounds[want])) map.fitBounds(L.latLngBounds(all).pad(.15));
</script>
</body>
</html>
"""

if __name__ == "__main__":
    sys.exit(main())
