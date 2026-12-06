"""Validation checks for geospatial and gridded data, derived from inspection details."""
from __future__ import annotations

from typing import Any

from src.data.validators.checks import Issue
from src.utils.geo import bbox_overlap_fraction, bounds_valid_wgs84

_LAT_NAMES = {"lat", "latitude", "y", "nav_lat"}
_LON_NAMES = {"lon", "longitude", "long", "x", "nav_lon"}


def _coverage_issues(bounds_wgs84, study_bbox, label: str) -> list[Issue]:
    issues: list[Issue] = []
    if bounds_wgs84 is None:
        issues.append(Issue("WARNING", "coordinates", f"{label}: extent could not be expressed in WGS84 "
                                                      "(missing CRS?) - coverage of the study area is unknown."))
        return issues
    if not bounds_valid_wgs84(bounds_wgs84):
        issues.append(Issue("ERROR", "coordinates", f"{label}: extent {bounds_wgs84} is outside valid lon/lat ranges."))
        return issues
    overlap = bbox_overlap_fraction(bounds_wgs84, study_bbox)
    rounded = tuple(round(b, 4) for b in bounds_wgs84)
    if overlap == 0:
        issues.append(Issue("WARNING", "coordinates", f"{label}: extent {rounded} does not overlap the study area."))
    else:
        issues.append(Issue("INFO", "coordinates", f"{label}: extent {rounded} covers {overlap:.0%} of the "
                                                   "study-area bbox.", data={"study_area_coverage": overlap}))
    return issues


def check_vector(details: dict[str, Any], study_bbox) -> list[Issue]:
    issues: list[Issue] = []
    for layer in details.get("layers", []):
        label = f"layer '{layer.get('name')}'" if layer.get("name") else "dataset"
        if not layer.get("crs"):
            issues.append(Issue("ERROR", "crs", f"{label}: no CRS defined."))
        else:
            issues.append(Issue("PASS", "crs", f"{label}: CRS {layer['crs']}."))
        geom = layer.get("profile", {}).get("geometry", {})
        if geom.get("invalid"):
            issues.append(Issue("WARNING", "geometry", f"{label}: {geom['invalid']:,} invalid geometries "
                                                       "(self-intersections etc.); repair in processed data only."))
        if geom.get("null") or geom.get("empty"):
            issues.append(Issue("WARNING", "geometry", f"{label}: {geom.get('null', 0):,} null and "
                                                       f"{geom.get('empty', 0):,} empty geometries."))
        if len(geom.get("types", {})) > 1:
            issues.append(Issue("INFO", "geometry", f"{label}: mixed geometry types {geom['types']}."))
        issues += _coverage_issues(layer.get("bounds_wgs84"), study_bbox, label)
    return issues


def check_raster(details: dict[str, Any], study_bbox) -> list[Issue]:
    issues: list[Issue] = []
    issues.append(Issue("ERROR", "crs", "Raster has no CRS.") if not details.get("crs")
                  else Issue("PASS", "crs", f"CRS {details['crs']}, resolution {details.get('resolution')} "
                                            f"({details.get('crs_linear_units') or 'degrees'})."))
    if details.get("nodata") is None:
        issues.append(Issue("WARNING", "invalid_numeric", "No nodata value declared."))
    for band in details.get("band_stats", []):
        if band.get("nodata_pct") and band["nodata_pct"] > 0:
            issues.append(Issue("INFO", "missing_values", f"Band {band['band']}: {band['nodata_pct']}% nodata pixels."))
        issues.append(Issue("INFO", "invalid_numeric", f"Band {band['band']} value range: {band.get('min')} .. {band.get('max')}."))
    issues += _coverage_issues(details.get("bounds_wgs84"), study_bbox, "raster")
    return issues


def check_graph(details: dict[str, Any], study_bbox) -> list[Issue]:
    issues: list[Issue] = []
    issues.append(Issue("WARNING", "crs", "Graph has no 'crs' attribute.") if not details.get("crs")
                  else Issue("PASS", "crs", f"CRS {details['crs']}."))
    comp = details.get("components", {})
    share = comp.get("largest_component_share")
    if share is not None and share < 0.9:
        issues.append(Issue("WARNING", "connectivity", f"Largest component holds only {share:.1%} of nodes - "
                                                       "routes between components are impossible."))
    elif share is not None:
        issues.append(Issue("PASS", "connectivity", f"Largest component holds {share:.1%} of nodes."))
    if details.get("isolated_nodes"):
        issues.append(Issue("INFO", "connectivity", f"{details['isolated_nodes']:,} isolated nodes."))
    partial = {k: v for k, v in details.get("edge_attribute_coverage_pct", {}).items() if v < 100}
    if partial:
        issues.append(Issue("INFO", "missing_values", "Edge attributes present on only part of the edges "
                                                      f"(coverage %): {partial}."))
    if details.get("bounds_wgs84") is not None:
        issues += _coverage_issues(details["bounds_wgs84"], study_bbox, "graph")
    return issues


def check_netcdf(details: dict[str, Any], study_bbox) -> list[Issue]:
    issues: list[Issue] = []
    blocks = {"root": details.get("root", {})}
    blocks.update(details.get("group_details", {}) or {})
    for block_name, block in blocks.items():
        if not isinstance(block, dict):
            continue
        for var, meta in block.get("data_variables", {}).items():
            if not meta.get("units"):
                issues.append(Issue("WARNING", "units", f"[{block_name}] variable has no 'units' attribute.", var))
            if meta.get("missing_pct"):
                issues.append(Issue("INFO", "missing_values", f"[{block_name}] {meta['missing_pct']}% missing.", var))
        for coord, meta in block.get("coordinates", {}).items():
            lname = coord.lower()
            lo, hi = meta.get("min"), meta.get("max")
            if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
                if lname in _LAT_NAMES and lname not in ("y",) and not (-90 <= lo <= hi <= 90):
                    issues.append(Issue("ERROR", "coordinates", f"Latitude coordinate outside [-90, 90]: {lo}..{hi}.", coord))
                if lname in _LON_NAMES and lname not in ("x",) and not (-180 <= lo and hi <= 360):
                    issues.append(Issue("ERROR", "coordinates", f"Longitude coordinate out of range: {lo}..{hi}.", coord))
                if lname in ("lon", "longitude") and hi > 180:
                    issues.append(Issue("INFO", "coordinates", "Longitudes use 0..360 convention; convert to -180..180 "
                                                               "before combining with other data.", coord))
            if "datetime" in str(meta.get("dtype", "")) and meta.get("min") is not None:
                issues.append(Issue("INFO", "timestamps", f"Time coverage {meta['min']} -> {meta['max']}.", coord))
    if not issues:
        issues.append(Issue("PASS", "units", "All data variables declare units."))
    return issues


def check_osm_pbf(details: dict[str, Any], study_bbox) -> list[Issue]:
    """Checks for a PyOsmium PBF inspection (full or header-only)."""
    issues: list[Issue] = []
    mode = details.get("inspection_mode")
    if not details.get("pbf_header_detected"):
        issues.append(Issue("ERROR", "readability", "PBF signature ('OSMHeader') not found."))
    for err in details.get("parse_errors", []):
        issues.append(Issue("ERROR", "readability", f"PBF parse error: {err}"))
    if mode == "header_only":
        issues.append(Issue("INFO", "content", "Header-only inspection (inspection.osm_pbf_mode: header): "
                                               "entity counts and tags were not checked."))
    elif mode == "full":
        issues.append(Issue("PASS", "content", f"Complete scan: entity counts {details.get('entity_counts')}."))
        hw = details.get("highway_ways", 0)
        if not hw:
            issues.append(Issue("WARNING", "content", "No 'highway' tagged ways - this extract contains no roads."))
        else:
            issues.append(Issue("INFO", "content", f"{hw:,} highway-tagged ways in "
                                                   f"{len(details.get('highway_tag_values', {}))} classes."))
        refs = details.get("highway_way_node_refs", {})
        if refs.get("ways_with_fewer_than_2_refs"):
            issues.append(Issue("WARNING", "geometry", f"{refs['ways_with_fewer_than_2_refs']:,} highway ways have "
                                                       "fewer than 2 node references (no line geometry)."))
    if details.get("bounds_wgs84"):
        issues += _coverage_issues(details["bounds_wgs84"], study_bbox,
                                   f"OSM extract ({details.get('bounds_source', 'bounds')})")
    else:
        issues.append(Issue("INFO", "coordinates", "No bounds available; extent not declared."))
    return issues


def check_osm_xml(details: dict[str, Any], study_bbox) -> list[Issue]:
    issues: list[Issue] = [Issue("INFO", "content", f"Element counts: {details.get('element_counts')}.")]
    if not details.get("highway_tag_values"):
        issues.append(Issue("WARNING", "content", "No 'highway' tagged ways found - this extract may not contain roads."))
    if details.get("bounds_wgs84"):
        issues += _coverage_issues(details["bounds_wgs84"], study_bbox, "OSM extract")
    else:
        issues.append(Issue("INFO", "coordinates", "No <bounds> element; extent not declared."))
    return issues
