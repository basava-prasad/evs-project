"""Read-only inspection of geospatial formats.

Covers vector data (GeoJSON / Shapefile / GeoPackage / ...), GraphML road
graphs, OpenStreetMap XML / PBF, and rasters (DEM GeoTIFF, ASCII grid, ...).
Every reported attribute comes from the file itself.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.loaders.formats import base_name, full_suffix
from src.data.loaders.tabular import profile_dataframe
from src.utils.formatting import to_python, truncate
from src.utils.geo import crs_to_string, is_geographic, to_wgs84_bounds


# =============================================================================
# Vector
# =============================================================================
def shapefile_companions(path: Path) -> dict[str, bool]:
    """Which Shapefile companion files exist next to a .shp."""
    stem = base_name(path)
    present = {full_suffix(p) for p in path.parent.iterdir() if p.is_file() and base_name(p) == stem}
    return {ext: ext in present for ext in (".shx", ".dbf", ".prj", ".cpg")}


def profile_geodataframe(gdf, sample_rows: int, cell_width: int) -> dict[str, Any]:
    """Attribute profile + geometry diagnostics for a GeoDataFrame."""
    geom = gdf.geometry
    attrs = pd.DataFrame(gdf.drop(columns=gdf.geometry.name))
    profile = profile_dataframe(attrs, sample_rows, cell_width)
    # Duplicates must consider geometry too: same attributes + same shape.
    try:
        keyed = attrs.copy()
        keyed["__wkb__"] = geom.to_wkb(hex=True)
        profile["duplicate_rows"] = int(keyed.astype(str).duplicated().sum())
        profile["duplicate_method"] = "exact (attributes + geometry)"
    except Exception:
        pass
    non_null = geom[geom.notna()]
    non_empty = non_null[~non_null.is_empty]
    profile["geometry"] = {
        "column": gdf.geometry.name,
        "types": {str(k): int(v) for k, v in geom.geom_type.value_counts(dropna=False).items()},
        "null": int(geom.isna().sum()),
        "empty": int(len(non_null) - len(non_empty)),
        "invalid": int((~non_empty.is_valid).sum()) if len(non_empty) else 0,
    }
    for row, g in zip(profile["sample"], geom.head(sample_rows)):
        row["geometry"] = truncate(g.wkt if g is not None else None, cell_width)
    return profile


def inspect_vector(path: Path, settings: dict[str, Any], gdf=None) -> dict[str, Any]:
    """Inspect every layer of a vector file (or an already-loaded GeoDataFrame)."""
    import geopandas as gpd
    import pyogrio

    ins = settings["inspection"]
    full_read = path.stat().st_size <= ins["large_file_mb"] * 1024 * 1024
    details: dict[str, Any] = {"layers": [], "notes": []}

    if full_suffix(path) == ".shp":
        companions = shapefile_companions(path)
        details["shapefile_companions"] = companions
        for ext in (".shx", ".dbf"):
            if not companions[ext]:
                details["notes"].append(f"Required Shapefile companion '{ext}' is missing next to the .shp.")
        if not companions[".prj"]:
            details["notes"].append("No .prj file: the CRS of this Shapefile is unknown.")

    if gdf is not None:  # e.g. GeoParquet / GeoJSON-in-.json already loaded
        layers = [(None, gdf)]
    else:
        names = [str(row[0]) for row in pyogrio.list_layers(path)]
        if len(names) > ins["max_vector_layers"]:
            details["notes"].append(f"{len(names)} layers found; only the first {ins['max_vector_layers']} inspected.")
        layers = [(name, None) for name in names[: ins["max_vector_layers"]]]

    for name, layer_gdf in layers:
        layer: dict[str, Any] = {"name": name}
        if layer_gdf is None:
            info = pyogrio.read_info(path, layer=name, force_feature_count=True, force_total_bounds=True)
            layer.update({
                "driver": info.get("driver"),
                "feature_count": to_python(info.get("features")),
                "declared_geometry_type": info.get("geometry_type"),
                "fields": [{"name": str(f), "dtype": str(d)} for f, d in zip(info.get("fields", []), info.get("dtypes", []))],
            })
            crs = info.get("crs")
            bounds = info.get("total_bounds")
            if full_read:
                layer_gdf = gpd.read_file(path, layer=name, engine="pyogrio")
            else:
                layer["notes"] = [f"File larger than {ins['large_file_mb']} MB: attribute statistics computed "
                                  f"on the first {ins['chunk_rows']} features only."]
                layer_gdf = gpd.read_file(path, layer=name, engine="pyogrio", max_features=ins["chunk_rows"])
        else:
            crs, bounds = layer_gdf.crs, layer_gdf.total_bounds
            layer["feature_count"] = len(layer_gdf)
        if bounds is not None:
            bounds = tuple(float(b) for b in bounds)
            if any(math.isnan(b) for b in bounds):
                bounds = None
        layer["crs"] = crs_to_string(crs)
        layer["crs_is_geographic"] = is_geographic(crs)
        layer["bounds_native"] = bounds
        layer["bounds_wgs84"] = to_wgs84_bounds(bounds, crs)
        layer["profile"] = profile_geodataframe(layer_gdf, ins["sample_rows"], ins["sample_cell_width"])
        if crs is None:
            layer.setdefault("notes", []).append("No CRS defined - coordinates cannot be located reliably.")
        details["layers"].append(layer)
    return details


# =============================================================================
# GraphML road graph
# =============================================================================
def inspect_graphml(path: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Inspect a GraphML graph (OSMnx-style if possible, generic NetworkX otherwise)."""
    import networkx as nx

    details: dict[str, Any] = {"notes": []}
    try:
        import osmnx as ox

        graph = ox.load_graphml(path)
        details["loader"] = "osmnx.load_graphml"
    except Exception as exc:
        graph = nx.read_graphml(path)
        details["loader"] = "networkx.read_graphml"
        details["notes"].append(f"Not loadable as an OSMnx graph ({truncate(exc, 120)}); read as generic GraphML.")

    n_nodes, n_edges = graph.number_of_nodes(), graph.number_of_edges()
    node_keys: Counter = Counter()
    for _, data in graph.nodes(data=True):
        node_keys.update(data.keys())
    edge_keys: Counter = Counter()
    for *_, data in graph.edges(data=True):
        edge_keys.update(data.keys())

    if graph.is_directed():
        components = list(nx.weakly_connected_components(graph))
        component_kind = "weakly connected components"
    else:
        components = list(nx.connected_components(graph))
        component_kind = "connected components"
    largest = max((len(c) for c in components), default=0)

    details.update({
        "graph_attributes": {str(k): truncate(v, 120) for k, v in graph.graph.items()},
        "crs": crs_to_string(graph.graph.get("crs")),
        "directed": graph.is_directed(),
        "multigraph": graph.is_multigraph(),
        "nodes": n_nodes,
        "edges": n_edges,
        "self_loops": nx.number_of_selfloops(graph),
        "isolated_nodes": nx.number_of_isolates(graph),
        "components": {"kind": component_kind, "count": len(components),
                       "largest_component_nodes": largest,
                       "largest_component_share": round(largest / n_nodes, 4) if n_nodes else None},
        "node_attribute_coverage_pct": {k: round(100 * v / n_nodes, 2) for k, v in node_keys.most_common()} if n_nodes else {},
        "edge_attribute_coverage_pct": {k: round(100 * v / n_edges, 2) for k, v in edge_keys.most_common()} if n_edges else {},
    })
    # Bounding box from node coordinates, only if the graph stores x / y.
    if n_nodes and node_keys.get("x") == n_nodes and node_keys.get("y") == n_nodes:
        xs = [float(d["x"]) for _, d in graph.nodes(data=True)]
        ys = [float(d["y"]) for _, d in graph.nodes(data=True)]
        bounds = (min(xs), min(ys), max(xs), max(ys))
        details["bounds_native"] = bounds
        details["bounds_wgs84"] = to_wgs84_bounds(bounds, graph.graph.get("crs") or "EPSG:4326") \
            if graph.graph.get("crs") else None
    width = settings["inspection"]["sample_cell_width"]
    details["sample_edges"] = [
        {"u": truncate(u, 30), "v": truncate(v, 30), **{str(k): truncate(val, width) for k, val in d.items()}}
        for u, v, d in list(graph.edges(data=True))[: settings["inspection"]["sample_rows"]]
    ]
    return details


# =============================================================================
# OpenStreetMap
# =============================================================================
def inspect_osm_xml(path: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Stream an .osm XML file: element counts, declared bounds, way tag keys."""
    max_elements = settings["inspection"]["xml_max_elements"]
    counts: Counter = Counter()
    way_tag_keys: Counter = Counter()
    highway_values: Counter = Counter()
    bounds = None
    in_way, root, processed, truncated = False, None, 0, False
    for event, elem in ET.iterparse(path, events=("start", "end")):
        if root is None:
            root = elem
        if event == "start":
            if elem.tag == "way":
                in_way = True
            continue
        tag = elem.tag
        if tag in ("node", "way", "relation"):
            counts[tag] += 1
            processed += 1
            if tag == "way":
                in_way = False
            elem.clear()
            if processed % 100_000 == 0:
                root.clear()
            if processed >= max_elements:
                truncated = True
                break
        elif tag == "tag" and in_way:
            key = elem.get("k")
            way_tag_keys[key] += 1
            if key == "highway":
                highway_values[elem.get("v")] += 1
        elif tag == "bounds":
            bounds = {k: to_python(float(v)) if k.startswith(("min", "max")) else v for k, v in elem.attrib.items()}
    details: dict[str, Any] = {
        "root_attributes": dict(root.attrib) if root is not None else {},
        "element_counts": dict(counts),
        "declared_bounds": bounds,
        "top_way_tag_keys": dict(way_tag_keys.most_common(25)),
        "highway_tag_values": dict(highway_values.most_common(30)),
        "notes": [],
    }
    if bounds and all(k in bounds for k in ("minlon", "minlat", "maxlon", "maxlat")):
        details["bounds_wgs84"] = (bounds["minlon"], bounds["minlat"], bounds["maxlon"], bounds["maxlat"])
    if truncated:
        details["notes"].append(f"Counting stopped after {max_elements:,} elements (counts are partial).")
    return details


def inspect_osm_pbf(path: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Inspect an OSM PBF (see src/data/loaders/osm_pbf.py and pbf_blocks.py).

    ``inspection.osm_pbf_mode`` in configs/settings.yaml selects 'full' (scan every
    block in parallel; cached for large files) or 'header' (header block only);
    ``inspection.osm_pbf_workers`` sets the number of worker processes.
    """
    from src.data.loaders import osm_pbf

    ins = settings.get("inspection", {})
    mode = str(ins.get("osm_pbf_mode", "full")).lower()
    return osm_pbf.inspect_pbf(path, mode="header" if mode == "header" else "full",
                               workers=osm_pbf.default_workers(ins.get("osm_pbf_workers", "auto")))


# =============================================================================
# Raster (DEM, GeoTIFF, ASCII grid, ...)
# =============================================================================
def inspect_raster(path: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Raster metadata + band statistics (decimated for large rasters)."""
    import rasterio

    max_pixels = settings["inspection"]["raster_max_pixels_for_stats"]
    with rasterio.open(path) as src:
        bounds = tuple(src.bounds)
        details: dict[str, Any] = {
            "driver": src.driver,
            "width": src.width,
            "height": src.height,
            "band_count": src.count,
            "dtypes": list(src.dtypes),
            "crs": crs_to_string(src.crs),
            "crs_is_geographic": is_geographic(src.crs),
            "crs_linear_units": src.crs.linear_units if src.crs else None,
            "resolution": tuple(float(r) for r in src.res),
            "nodata": to_python(src.nodata),
            "bounds_native": bounds,
            "bounds_wgs84": to_wgs84_bounds(bounds, src.crs),
            "band_stats": [],
            "notes": [],
        }
        if src.crs is None:
            details["notes"].append("No CRS defined (e.g. missing .prj for ASCII grids).")
        if src.nodata is None:
            details["notes"].append("No nodata value declared - voids cannot be distinguished from real values.")
        factor = max(1, math.ceil(math.sqrt(src.width * src.height / max_pixels)))
        out_shape = (max(1, src.height // factor), max(1, src.width // factor))
        if factor > 1:
            details["notes"].append(f"Band statistics computed on a 1/{factor} decimated read.")
        for band in range(1, min(src.count, 3) + 1):
            arr = src.read(band, out_shape=out_shape, masked=True)
            valid = arr.compressed()
            details["band_stats"].append({
                "band": band,
                "min": to_python(valid.min()) if valid.size else None,
                "max": to_python(valid.max()) if valid.size else None,
                "mean": to_python(valid.mean()) if valid.size else None,
                "nodata_pct": round(100 * (1 - valid.size / arr.size), 2) if arr.size else None,
            })
    return details
