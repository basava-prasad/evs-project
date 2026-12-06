"""Small, assumption-free geospatial helpers shared by inspection and validation."""
from __future__ import annotations

from typing import Any, Sequence

Bounds = tuple[float, float, float, float]  # (min_x, min_y, max_x, max_y)


def crs_to_string(crs: Any) -> str | None:
    """Return a readable CRS identifier (EPSG code if available)."""
    if crs is None:
        return None
    try:
        from pyproj import CRS

        c = CRS.from_user_input(crs)
        epsg = c.to_epsg()
        return f"EPSG:{epsg}" if epsg else c.name
    except Exception:
        return str(crs)


def is_geographic(crs: Any) -> bool | None:
    """True if the CRS uses latitude/longitude degrees, None if unknown."""
    if crs is None:
        return None
    try:
        from pyproj import CRS

        return CRS.from_user_input(crs).is_geographic
    except Exception:
        return None


def to_wgs84_bounds(bounds: Sequence[float] | None, crs: Any) -> Bounds | None:
    """Reproject a bounding box to WGS84 (EPSG:4326). Returns None if impossible."""
    if bounds is None or crs is None or any(b is None for b in bounds):
        return None
    try:
        from pyproj import CRS, Transformer

        src = CRS.from_user_input(crs)
        if src.to_epsg() == 4326:
            return tuple(float(b) for b in bounds)  # type: ignore[return-value]
        transformer = Transformer.from_crs(src, "EPSG:4326", always_xy=True)
        return tuple(float(v) for v in transformer.transform_bounds(*bounds))  # type: ignore[return-value]
    except Exception:
        return None


def bounds_valid_wgs84(bounds: Sequence[float] | None) -> bool | None:
    """Check that a WGS84 bbox lies inside valid longitude/latitude ranges."""
    if bounds is None:
        return None
    min_x, min_y, max_x, max_y = bounds
    return -180 <= min_x <= max_x <= 180 and -90 <= min_y <= max_y <= 90


def bbox_overlap_fraction(a: Sequence[float] | None, b: Sequence[float] | None) -> float | None:
    """Fraction of bbox ``b`` (e.g. the study area) covered by bbox ``a``."""
    if a is None or b is None:
        return None
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return round(ix * iy / area_b, 4) if area_b > 0 else None


def study_area_bounds(settings: dict) -> Bounds:
    """Study-area bbox from settings.yaml (min_lon, min_lat, max_lon, max_lat)."""
    sa = settings["project"]["study_area"]
    return (float(sa["min_lon"]), float(sa["min_lat"]), float(sa["max_lon"]), float(sa["max_lat"]))
