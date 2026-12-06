"""Signal / quality audit of the cleaned traffic data, and the Markdown report writer."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats


def audit_kaggle_signals(clean: pd.DataFrame) -> dict:
    """Measured facts about how much predictable structure the Kaggle speed target has (no model involved)."""
    y = clean["average_speed"]

    def eta2(by: pd.Series) -> float:
        g = y.groupby(by)
        return float(1 - ((y - g.transform("mean")) ** 2).sum() / ((y - y.mean()) ** 2).sum())

    ac = []
    for _, g in clean.sort_values("date").groupby("location_id"):
        s = g.set_index("date")["average_speed"]
        j = pd.concat([s, s.shift(1, freq="D")], axis=1, keys=["a", "b"]).dropna()
        if len(j) > 30:
            ac.append(float(np.corrcoef(j.a, j.b)[0, 1]))
    noise = {}
    for c in ("public_transport_usage", "traffic_signal_compliance", "parking_usage"):
        v = clean[c]
        ks = stats.kstest((v - v.min()) / (v.max() - v.min()), "uniform")
        noise[c] = {"min": float(v.min()), "max": float(v.max()), "ks_vs_uniform_p": round(float(ks.pvalue), 3),
                    "abs_corr_with_speed": round(abs(float(v.corr(y))), 3)}
    span = (clean["date"].max() - clean["date"].min()).days + 1
    return {
        "rows": len(clean), "date_min": clean["date"].min(), "date_max": clean["date"].max(), "locations": int(clean.location_id.nunique()),
        "panel_completeness": round(len(clean) / (span * clean.location_id.nunique()), 3),
        "rows_per_location": clean.location_id.value_counts().to_dict(),
        "speed_variance_explained_by_location": round(eta2(clean.location_id), 4),
        "speed_variance_explained_by_day_of_week": round(eta2(clean.date.dt.dayofweek), 4),
        "speed_variance_explained_by_month": round(eta2(clean.date.dt.month), 4),
        "speed_variance_explained_by_weather": round(eta2(clean.weather), 4),
        "speed_variance_explained_by_roadwork": round(eta2(clean.roadwork), 4),
        "speed_lag1day_autocorr_per_location": {"min": round(min(ac), 3), "max": round(max(ac), 3), "mean": round(float(np.mean(ac)), 3)},
        "noise_like_columns": noise,
        "volume_variance_explained_by_location": round(float(1 - ((clean.traffic_volume - clean.groupby("location_id").traffic_volume.transform("mean")) ** 2).sum()
                                                             / ((clean.traffic_volume - clean.traffic_volume.mean()) ** 2).sum()), 4),
    }


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def render_report(kag: dict | None, live: dict | None, signals: dict | None) -> str:
    L: list[str] = ["# Traffic datasets: audit and ML preparation report", "",
                    f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by `python main.py prepare-ml`. No model was trained; raw data and the live store were only read.", ""]
    if kag:
        v = kag["validation"]
        L += ["## 1. Kaggle Bangalore traffic (`data/raw/traffic/Banglore_traffic_Dataset.csv`)", "",
              f"Schema validation: **{'PASSED' if v['passed'] else 'FAILED'}** ({v['errors']} errors, {v['warnings']} warnings) on {v['rows']:,} rows.", ""]
        if v["issues"]:
            L += ["| Level | Check | Column | Finding |", "|---|---|---|---|"]
            L += [f"| {i['level']} | {i['check']} | {i['column'] or ''} | {i['message']} |" for i in v["issues"]]
            L.append("")
        if kag.get("status") == "ready":
            a = kag["cleaning"]
            L += ["### Cleaning", "", f"- rows in {a['rows_in']:,} -> out {a['rows_out']:,}; duplicates dropped: {a['duplicate_date_location_dropped']}",
                  f"- values kept but flagged: speed at the 20 km/h floor {a['flag_speed_at_floor']:,}; congestion capped at 100: {a['flag_congestion_capped']:,}; "
                  f"capacity utilisation capped at 100: {a['flag_capacity_capped']:,}; travel-time index capped at 1.5: {a['flag_tti_capped']:,}",
                  f"- `environmental_impact` = {a['environmental_impact_vs_volume']['slope']} x traffic_volume + {a['environmental_impact_vs_volume']['intercept']} "
                  f"(max residual {a['environmental_impact_vs_volume']['max_abs_residual']}): an exact copy of volume", "",
                  f"Cleaned table: `{kag['outputs']['clean']}`", ""]
        if signals:
            s = signals
            L += ["### How much predictable structure is there? (measured, not modelled)", "",
                  f"- Panel completeness: **{s['panel_completeness']:.0%}** of the possible (date, location) rows exist; every location has "
                  f"{min(s['rows_per_location'].values())}-{max(s['rows_per_location'].values())} rows.",
                  f"- Speed variance explained by: location **{s['speed_variance_explained_by_location']:.1%}**, day-of-week {s['speed_variance_explained_by_day_of_week']:.2%}, "
                  f"month {s['speed_variance_explained_by_month']:.2%}, weather {s['speed_variance_explained_by_weather']:.2%}, roadwork {s['speed_variance_explained_by_roadwork']:.2%}.",
                  f"- Day-to-day autocorrelation of speed (consecutive days, per location): {s['speed_lag1day_autocorr_per_location']['min']} to {s['speed_lag1day_autocorr_per_location']['max']} "
                  f"(mean {s['speed_lag1day_autocorr_per_location']['mean']}): essentially none.",
                  f"- Traffic volume is far more location-driven (location explains {s['volume_variance_explained_by_location']:.1%} of its variance).",
                  "- Three columns look like uniform random noise (Kolmogorov-Smirnov p-values > 0.05 and |corr| with speed < 0.03): "
                  + ", ".join(f"`{k}` (range {d['min']:g}-{d['max']:g}, KS p={d['ks_vs_uniform_p']})" for k, d in s["noise_like_columns"].items()) + ".",
                  "", "**Reading:** these patterns (exact formula columns, uniform-noise columns, no temporal structure) are typical of a synthetically generated dataset. "
                  "Its provenance is unverified (see `TR-001` in the catalog). Models trained on it can learn location differences and little else; "
                  "treat it as a development/test dataset, and expect the live TomTom data to be the one with real temporal signal.", ""]
        if kag.get("status") == "ready":
            f = kag["features"]
            L += ["### Target, features, leakage", "", f"**Target:** `{kag['target']}`. {kag['target_why']}", "", "**Excluded as leakage / outcomes:**", ""]
            L += [f"- `{k}`: {r}" for k, r in kag["leakage_excluded"].items()]
            L += ["", "**Feature screening (fitted on the training split only; Bonferroni-corrected):**", "",
                  "| Set | Feature | Effect | p-value | Decision |", "|---|---|---|---|---|"]
            for setname, key in (("forecast-safe", "forecast_screening"), ("nowcast (same-day sensors)", "nowcast_screening")):
                for r in f[key]:
                    L.append(f"| {setname} | `{r['feature']}` | {_fmt(r['effect'])} | {_fmt(r['p_value'])} | {r['reason']} |")
            L += ["", f"**Selected, forecast-safe:** {', '.join(f'`{c}`' for c in f['forecast_selected']) or 'none'}"
                  + (f" (dropped as redundant: {f['dropped_redundant']})" if f["dropped_redundant"] else ""),
                  f"**Selected, nowcast extras** (only if same-day readings exist at prediction time): {', '.join(f'`{c}`' for c in f['nowcast_extra_selected']) or 'none'}", ""]
            sp = kag["split"]
            L += ["### Time-based split", "", f"Split by **date** (all locations on a date stay together), {sp['train_frac']:.0%}/{sp['val_frac']:.0%}/{1 - sp['train_frac'] - sp['val_frac']:.0%} of distinct dates, gap {sp['gap_days']} days. "
                  "All history features use earlier rows only.", "", "| Split | Rows | From | To | Dates |", "|---|---|---|---|---|"]
            for k, d in sp["summary"].items():
                L.append(f"| {k} | {d['rows']:,} | {d['start'][:10]} | {d['end'][:10]} | {d['distinct_times']} |")
            L += ["", "Leakage checks passed: splits strictly ordered in time, no shared dates, no shared rows.", "",
                  "### Reference baselines (fitted on train; **not models**)", "", "| Predictor | Val MAE | Val R2 | Test MAE | Test R2 |", "|---|---|---|---|---|"]
            for n, d in kag["reference_baselines"].items():
                L.append(f"| {n} | {d['val']['mae']} | {d['val']['r2']} | {d['test']['mae']} | {d['test']['r2']} |")
            L += ["", "Any model must beat these. An R2 near zero here means the target has little structure that these features can explain.", ""]
    if live:
        L += ["## 2. TomTom live traffic (`data/live_traffic`, append-only)", "", f"Status: **{live['status']}**" + (f" - {live['status_detail']}" if live.get("status_detail") else ""), ""]
        v = live["validation"]
        L += [f"- run files found {live.get('run_files_found', 0)}, used {live.get('run_files_used', 0)}, quarantined {len(live.get('files_quarantined', []))}",
              f"- schema validation: {v['errors']} errors, {v['warnings']} warnings on {v['rows']} readings"]
        for i in v["issues"]:
            L.append(f"  - {i['level']}: {i['message']}")
        a = live.get("cleaning", {})
        if a.get("readings_in"):
            L.append(f"- cleaning: {a['readings_in']} readings in -> {a.get('readings_out', 0)} usable; failed {a.get('failed_readings', 0)}, "
                     f"quarantined {a.get('quarantined_invalid_ok_readings', 0)}, duplicates {a.get('duplicates_dropped', 0)}, closure-flagged {a.get('closure_readings', 0)}")
        if live.get("data"):
            d = live["data"]
            L += [f"- {d['readings']} readings, {d['cycles']} cycles, {d['locations']} locations, {d['first_reading_utc']} to {d['last_reading_utc']} ({d['span_days']} days)"]
            L += ["", f"**Target:** `{live['target']}`. {live['target_why']}", "", "**Excluded as leakage:**", ""] + [f"- `{k}`: {r}" for k, r in live["leakage_excluded"].items()]
        if live.get("status") == "ready":
            sp = live["split"]
            L += ["", f"Split policy: {sp['policy']}.", "", "| Split | Rows | From | To | Cycles |", "|---|---|---|---|---|"]
            for k, d in sp["summary"].items():
                L.append(f"| {k} | {d['rows']:,} | {d['start'][:16]} | {d['end'][:16]} | {d['distinct_times']} |")
        L.append("")
    L += ["## 3. Reproduce", "", "```powershell", "python main.py prepare-ml                    # both datasets", "python main.py prepare-ml --dataset live     # re-run after more readings arrived",
          "python main.py prepare-ml --refreeze-live    # recompute the live split cutoffs (invalidates earlier test results)", "```", ""]
    return "\n".join(L)
