"""Verify the Python environment: interpreter, package versions, GDAL/PROJ, GPU support.

Usage:  python scripts/check_environment.py
"""
from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PACKAGES = ["numpy", "pandas", "pyarrow", "openpyxl", "sklearn", "xgboost", "shapely", "pyproj", "pyogrio",
            "geopandas", "networkx", "osmnx", "osmium", "rasterio", "xarray", "netCDF4", "matplotlib", "seaborn",
            "dotenv", "yaml", "tqdm", "PIL", "pytest"]


def main() -> int:
    print(f"Python      : {platform.python_version()} ({sys.executable})")
    print(f"Platform    : {platform.platform()}")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    print(f"Virtual env : {'yes' if in_venv else 'NO - activate .venv first'} ({sys.prefix})")
    if sys.version_info[:2] != (3, 11):
        print("WARNING     : this project is pinned and tested for Python 3.11.")
    failures = 0
    print("\nPackages:")
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            print(f"  OK   {name:<11} {getattr(mod, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"  FAIL {name:<11} {type(exc).__name__}: {exc}")

    print("\nGeospatial libraries:")
    try:
        import pyogrio
        import pyproj
        import rasterio

        print(f"  GDAL (pyogrio)  : {pyogrio.__gdal_version_string__}")
        print(f"  GDAL (rasterio) : {rasterio.__gdal_version__}")
        print(f"  PROJ            : {pyproj.proj_version_str}")
        pyproj.CRS.from_epsg(32643)  # UTM 43N, used for Bengaluru metric calculations
        print("  PROJ database   : OK (EPSG:32643 resolved)")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print(f"  FAIL: {exc}")

    print("\nGPU (for later XGBoost training):")
    try:
        import xgboost

        cuda = xgboost.build_info().get("USE_CUDA")
        print(f"  XGBoost built with CUDA: {cuda}")
    except Exception as exc:  # noqa: BLE001
        print(f"  Could not query XGBoost build info: {exc}")

    print("\nResult:", "ALL CHECKS PASSED" if failures == 0 else f"{failures} FAILURE(S)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
