"""Read-only inspection of NetCDF files (gridded emissions, air quality, weather)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.utils.formatting import to_python, truncate


def _list_groups(path: Path) -> list[str]:
    """Recursively list NetCDF4 groups (satellite products often store data in groups)."""
    import netCDF4

    groups: list[str] = []

    def walk(grp, prefix: str) -> None:
        for name, child in grp.groups.items():
            full = f"{prefix}/{name}" if prefix else name
            groups.append(full)
            walk(child, full)

    with netCDF4.Dataset(path) as ds:
        walk(ds, "")
    return groups


def _describe_dataset(ds, max_elements: int) -> dict[str, Any]:
    coords = {}
    for name, var in ds.coords.items():
        entry: dict[str, Any] = {"dims": list(var.dims), "dtype": str(var.dtype), "size": int(var.size),
                                 "units": var.attrs.get("units")}
        if var.size and var.size <= max_elements and (np.issubdtype(var.dtype, np.number)
                                                     or np.issubdtype(var.dtype, np.datetime64)):
            values = var.values
            try:
                entry["min"], entry["max"] = to_python(np.nanmin(values)), to_python(np.nanmax(values))
            except (TypeError, ValueError):
                pass
        coords[str(name)] = entry
    data_vars = {}
    for name, var in ds.data_vars.items():
        entry = {"dims": list(var.dims), "shape": list(var.shape), "dtype": str(var.dtype),
                 "units": var.attrs.get("units"), "long_name": var.attrs.get("long_name"),
                 "missing_pct": None}
        if var.size and var.size <= max_elements:
            try:
                entry["missing_pct"] = round(100 * float(var.isnull().sum()) / var.size, 2)
            except Exception:
                pass
        data_vars[str(name)] = entry
    return {
        "dimensions": {str(k): int(v) for k, v in ds.sizes.items()},
        "coordinates": coords,
        "data_variables": data_vars,
        "global_attributes": {str(k): truncate(v, 150) for k, v in list(ds.attrs.items())[:30]},
    }


def inspect_netcdf(path: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Describe dimensions, coordinates, variables (with units) and attributes."""
    import xarray as xr

    ins = settings["inspection"]
    max_elements = ins["netcdf_max_elements_for_stats"]
    details: dict[str, Any] = {"notes": []}
    try:
        ds = xr.open_dataset(path)
    except ValueError as exc:  # usually a non-standard time encoding
        details["notes"].append(f"Time decoding failed ({truncate(exc, 120)}); opened with decode_times=False.")
        ds = xr.open_dataset(path, decode_times=False)
    with ds:
        details["root"] = _describe_dataset(ds, max_elements)
        root_empty = not ds.data_vars

    groups = _list_groups(path)
    details["groups"] = groups
    if groups and root_empty:
        details["notes"].append("Root group holds no variables; data is stored in sub-groups (described below).")
        details["group_details"] = {}
        for group in groups[: ins["max_netcdf_groups"]]:
            try:
                with xr.open_dataset(path, group=group, decode_times=False) as gds:
                    if gds.data_vars:
                        details["group_details"][group] = _describe_dataset(gds, max_elements)
            except Exception as exc:
                details["group_details"][group] = {"error": truncate(exc, 160)}
    return details
