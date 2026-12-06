"""Train the project's ML models and write an honest results report.

    python main.py train                    # live traffic + CO2 grid + Kaggle
    python main.py train --only traffic     # re-run after collecting more live data

Writes models/trained/{traffic,co2_grid,kaggle}/ and docs/ml/MODEL_RESULTS.md (+ model_results.json).
data/raw is only read. The VED fuel model is trained separately ('python main.py ved all'); its saved metrics are
copied into the report. Needs the city graph ('python main.py build-city') for the CO2 grid features.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd  # noqa: E402

from src.routing import city_data as cd  # noqa: E402
from src.utils.paths import DOCS_DIR  # noqa: E402

REPORT_MD = DOCS_DIR / "ml" / "MODEL_RESULTS.md"
REPORT_JSON = DOCS_DIR / "ml" / "model_results.json"


def _f(v, d=3) -> str:
    return "n/a" if v is None else f"{v:.{d}f}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *["| " + " | ".join(r) + " |" for r in rows], ""]


def _val_test(res: dict, chosen: str, extra_kmh: bool = False, d: int = 4) -> list[str]:
    head = ["Model", "Val RMSE", "Val R²", "Test MAE", "Test RMSE", "Test R²"] + (["Test MAE (km/h)"] if extra_kmh else [])
    rows = []
    for name, r in sorted(res.items(), key=lambda kv: kv[1]["val"]["rmse"]):
        row = [f"**{name}**" if name == chosen else name, _f(r["val"]["rmse"], d), _f(r["val"]["r2"]),
               _f(r["test"]["mae"], d), _f(r["test"]["rmse"], d), _f(r["test"]["r2"])]
        if extra_kmh:
            row.append(_f(r["test"].get("mae_kmh"), 2))
        rows.append(row)
    return _table(head, rows)


def render(res: dict) -> str:
    L = ["# Model results", "", f"Generated {res['created']} by `python main.py train`. Every number is computed by that run.", ""]
    t = res.get("traffic")
    if t:
        d = t["data"]
        L += ["## 1. Live traffic speed (TomTom, collected for this project)", "",
              f"{d['rows_for_training']:,} readings from {d['locations']} Bengaluru locations over {d['days']} days "
              f"({d['first_reading_ist']} to {d['last_reading_ist']} IST). {d['failed_readings']} failed requests and "
              f"{d['closure_readings']} road-closure readings are excluded. Hours of day never observed: "
              f"{d['hours_never_observed'] or 'none'}. Target: `speed_ratio` (current / free-flow speed).", "",
              "Split by time: " + "; ".join(f"{k} {v['rows']} rows ({v['start'][:10]} to {v['end'][:10]})"
                                            for k, v in t["split"].items()) + ".", "",
              "### Later times on the monitored roads", ""]
        L += _val_test(t["monitored"], t["best_monitored"], True)
        base = min((k for k in t["monitored"] if k.startswith("baseline")), key=lambda k: t["monitored"][k]["val"]["rmse"])
        b, m = t["monitored"][base]["test"], t["monitored"][t["best_monitored"]]["test"]
        L += [f"Chosen on validation: **{t['best_monitored']}**. Test RMSE against the best simple baseline ({base}): "
              f"{(1 - m['rmse'] / b['rmse']) * 100:.0f}% lower. This model uses each road's recent readings and is reported "
              "for evaluation; the router uses live readings where fresh and the model below elsewhere. The validation and "
              "test periods are only a few days each, so expect these figures to move as more data is collected.", "",
              "### Roads the model has never seen (used by the router)", ""]
        lolo, tm = t["city_leave_location_out"], t["city_time"]
        rows = [[f"**{k}**" if k == t["deployed_city_model"] else k, _f(tm[k]["val"]["rmse"], 4), _f(tm[k]["test"]["rmse"], 4),
                 _f(lolo[k]["rmse"], 4), _f(lolo[k]["r2"]), _f(lolo[k]["mae_kmh"], 2)]
                for k in sorted(lolo, key=lambda k: tm[k]["val"]["rmse"] + lolo[k]["rmse"])]
        L += _table(["Model", "Val RMSE (later time)", "Test RMSE (later time)", "RMSE (location held out)",
                     "R² (location held out)", "MAE km/h (location held out)"], rows)
        L += [f"Deployed in the router: **{t['deployed_city_model']}** (lowest validation + held-out-location error).",
              "", "Limits: 15 locations on trunk, primary and secondary roads only. Congestion on tertiary roads is taken "
              "from the secondary-road estimate, and on residential/service roads from the city-wide average for that time; "
              "both are assumptions that this data cannot test.", ""]
    g = res.get("co2")
    if g:
        d = g["data"]
        L += ["## 2. Gridded CO2 emissions (CHETNA-Road, Bengaluru 2021)", "",
              f"{d['cell_days_with_data']:,} cell-days ({d['empty_share'] * 100:.1f}% of the grid is empty). Features: "
              "position, calendar and road length per class from OpenStreetMap. Units: tonnes CO2 per cell per day.", "",
              "### Later months (train Jan-Sep, validate Oct, test Nov-Dec)", ""]
        L += _val_test(g["later_months"], g["best_later_months_by_val"], d=3)
        L += [f"Training uses a random sample of {d['training_rows_sampled']:,} rows.", ""]
        if g["best_later_months_by_val"].startswith("baseline"):
            L += ["The simple per-cell mean is best here: emissions at a place barely change, so no model beats memorising it.", ""]
        L += ["### Unseen areas (blocks of cells held out)", ""]
        L += _table(["Model", "MAE", "RMSE", "R²"],
                    [[f"**{k}**" if k == g["spatial_fill_model"] else k, _f(v["mae"]), _f(v["rmse"]), _f(v["r2"])]
                     for k, v in sorted(g["unseen_areas"].items(), key=lambda kv: kv[1]["rmse"])])
        L += [f"**{g['spatial_fill_model']}** fills grid cells that have roads but no data. Routing uses this grid as a "
              "relative pollution-exposure layer, not as a measurement of air quality at street level.", ""]
    k = res.get("kaggle")
    if k:
        L += ["## 3. Kaggle Bangalore traffic (daily average speed)", "",
              "Split by date. Not used for routing: see [KAGGLE_TRAFFIC_FINDINGS.md](KAGGLE_TRAFFIC_FINDINGS.md).", ""]
        for name, fs in k["feature_sets"].items():
            L += [f"### {name.title()} features", ""]
            L += _val_test(fs["results"], fs["best_by_val"], d=3)
        L += ["R² close to zero (or to the location baseline) means the dataset carries very little predictable signal. "
              "That is a property of the data, not something more tuning can fix.", ""]
    v = res.get("ved")
    if v:
        L += ["## 4. Fuel-rate model (VED, Ann Arbor, USA)", "",
              f"Used by the router for fuel and CO2: **{v['name']}**, test R² {v['test_r2']:.3f}, MAE {v['test_mae_lph']:.2f} L/h "
              f"on vehicles never seen in training (trip-level R² for L/100 km: {v['trip_r2_per_100km']:.3f}). Full report: "
              "[VED_FUEL_ENERGY_REPORT.md](VED_FUEL_ENERGY_REPORT.md). It was trained on US driving, so fuel figures for "
              "Bengaluru are estimates.", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="main.py train", description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", choices=["traffic", "co2", "kaggle"], default=None)
    a = ap.parse_args(argv)
    res = json.loads(REPORT_JSON.read_text(encoding="utf-8")) if a.only and REPORT_JSON.is_file() else {}
    res["created"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    want = lambda n: a.only in (None, n)  # noqa: E731
    try:
        if want("traffic"):
            print("Training live-traffic models ...", flush=True)
            from src.models import traffic_models
            res["traffic"] = traffic_models.train_traffic()
            t = res["traffic"]
            print(f"  {t['data']['rows_for_training']:,} readings | monitored best: {t['best_monitored']} | "
                  f"router model: {t['deployed_city_model']}", flush=True)
        if want("co2"):
            print("Training CO2-grid models ...", flush=True)
            from src.models import grid_models
            if not cd.WAYS_FILE.is_file():
                print("error: run 'python main.py build-city' first")
                return 2
            res["co2"] = grid_models.train_grid(pd.read_parquet(cd.WAYS_FILE))
            print(f"  best (later months): {res['co2']['best_later_months_by_val']} | "
                  f"spatial fill: {res['co2']['spatial_fill_model']}", flush=True)
        if want("kaggle"):
            print("Training Kaggle models ...", flush=True)
            from src.models import kaggle_models
            res["kaggle"] = kaggle_models.train_kaggle()
            for n, fs in res["kaggle"]["feature_sets"].items():
                print(f"  {n}: best {fs['best_by_val']}  test R2 {fs['results'][fs['best_by_val']]['test']['r2']:.3f}")
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}")
        return 1
    from scripts.web_app import stats_payload
    res["ved"] = stats_payload().get("model")
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    REPORT_MD.write_text(render(res), encoding="utf-8")
    print(f"Report: {REPORT_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
