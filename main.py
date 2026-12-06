"""EcoRoute AI - command-line entry point.

Phase 2 provides the data-management toolchain only (no model training or
routing yet).

    python main.py inspect      # inspect every dataset in data/raw/ -> report
    python main.py validate     # validate every dataset in data/raw/ -> report
    python main.py check        # inspect + validate in one go
    python main.py env          # verify Python environment and packages
    python main.py extract-roads  # highway ways from the OSM PBF -> chunked GeoParquet
    python main.py prepare-ml     # validate/clean/split traffic data for ML (no training)
    python main.py ved <stage>    # VED fuel/EV-energy ML pipeline: ingest | process | train | report | all
    python main.py live-traffic   # live TomTom traffic flow for mapped roads (needs TOMTOM_API_KEY)

Options after the sub-command are forwarded, e.g.
    python main.py inspect --category traffic
    python main.py validate --strict
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

COMMANDS = {
    "inspect": "Inspect datasets in data/raw/ and write docs/datasets/reports/inspection_latest.md",
    "validate": "Validate datasets in data/raw/ and write docs/datasets/reports/validation_latest.md",
    "check": "Run inspect followed by validate",
    "checksums": "SHA-256 manifest of data/raw: 'checksums record' or 'checksums verify'",
    "catalog": "Check DATASET_CATALOG.csv against the files in data/raw/",
    "env": "Check interpreter, packages, GDAL/PROJ and GPU support",
    "extract-roads": "Extract highway-tagged OSM ways from the PBF to GeoParquet in data/interim/road_network/",
    "prepare-ml": "Validate, clean, feature-engineer and time-split the traffic datasets for ML (no training)",
    "ved": "VED fuel-consumption / EV-energy pipeline: 'ved ingest|process|train|report|all'",
    "optimize-route": "Fastest / Eco-Friendly / Balanced routes for an origin, destination, VED vehicle and departure time",
    "build-city": "Build the Bengaluru routing graph, signals, turn rules and place search for the web app",
    "train": "Train the traffic, CO2-grid and Kaggle ML models and write docs/ml/MODEL_RESULTS.md",
    "verify-routes": "Check on the real map that trips get three different routes with directions",
    "web": "3D web front end: 'web export' (demo data) or 'web serve' (site + local route API)",
    "live-traffic": "Fetch live TomTom traffic flow for 10-20 mapped road segments (needs TOMTOM_API_KEY; --dry-run needs none)",
}


def _drop_option(args: list[str], option: str) -> list[str]:
    """Remove '--option value' / '--option=value' from an argument list."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a == option:
            skip = True
            continue
        if a.startswith(option + "="):
            continue
        out.append(a)
    return out


def _usage() -> int:
    print("EcoRoute AI - usage: python main.py <command> [options]\n")
    for name, text in COMMANDS.items():
        print(f"  {name:<15} {text}")
    print("\nUse 'python main.py <command> --help' for command options.")
    return 0


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        return _usage()
    command, rest = argv[0], argv[1:]
    if command == "inspect":
        from scripts.inspect_datasets import main as run
        return run(rest)
    if command == "validate":
        from scripts.validate_datasets import main as run
        return run(rest)
    if command == "check":
        from scripts.inspect_datasets import main as inspect_main
        from scripts.validate_datasets import main as validate_main
        inspect_args = [a for a in rest if a != "--strict"]  # --strict only applies to validation
        validate_args = _drop_option(rest, "--catalog")      # --catalog only applies to inspection
        return max(inspect_main(inspect_args), validate_main(validate_args))
    if command == "checksums":
        from scripts.raw_checksums import main as run
        return run(rest)
    if command == "catalog":
        from scripts.check_catalog import main as run
        return run(rest)
    if command == "extract-roads":
        from scripts.extract_roads import main as run
        return run(rest)
    if command == "prepare-ml":
        from scripts.prepare_ml_data import main as run
        return run(rest)
    if command == "ved":
        from scripts.ved_pipeline import main as run
        return run(rest)
    if command == "live-traffic":
        from scripts.tomtom_traffic import main as run
        return run(rest)
    if command == "optimize-route":
        from scripts.optimize_route import main as run
        return run(rest)
    if command == "build-city":
        from scripts.build_city import main as run
        return run(rest)
    if command == "train":
        from scripts.train_models import main as run
        return run(rest)
    if command == "verify-routes":
        from scripts.verify_routes import main as run
        return run(rest)
    if command == "web":
        from scripts.web_app import main as run
        return run(rest)
    if command == "env":
        from scripts.check_environment import main as run
        return run()
    print(f"Unknown command '{command}'.\n")
    _usage()
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
