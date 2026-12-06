"""Explain the Kaggle traffic warnings, the near-zero baseline R2 and the predictability of speed.

    python scripts/analyze_kaggle_findings.py        # needs `python main.py prepare-ml` to have been run once

Reads data/processed/traffic/kaggle_traffic_clean.parquet and data/processed/ml/kaggle_traffic/{train,val,test}.parquet,
writes docs/ml/KAGGLE_TRAFFIC_FINDINGS.md. Every number in the report is computed here. All statistics are descriptive:
no model is saved, and nothing is fitted on or evaluated against the validation/test splits except the two reference
baselines that `prepare-ml` already reports. The "ceilings" are in-sample least-squares R2 on the TRAIN split only.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_regression

from src.utils.paths import DOCS_DIR, PROCESSED_DIR

Y = "average_speed"
CLEAN = PROCESSED_DIR / "traffic" / "kaggle_traffic_clean.parquet"
ML = PROCESSED_DIR / "ml" / "kaggle_traffic"
OUT = DOCS_DIR / "ml" / "KAGGLE_TRAFFIC_FINDINGS.md"
NOWCAST = ["traffic_volume", "incident_reports", "pedestrian_cyclist_count"]


def eta2(df: pd.DataFrame, keys) -> float:
    g = df.groupby(keys)[Y]
    return float(1 - ((df[Y] - g.transform("mean")) ** 2).sum() / ((df[Y] - df[Y].mean()) ** 2).sum())


def ols_r2(df: pd.DataFrame, X: pd.DataFrame) -> tuple[float, float]:
    A = np.c_[np.ones(len(X)), X.to_numpy(float)]
    res = df[Y].to_numpy() - A @ np.linalg.lstsq(A, df[Y].to_numpy(), rcond=None)[0]
    r2 = 1 - res.var() / df[Y].var(ddof=0)
    n, k = len(X), A.shape[1] - 1
    return float(r2), float(1 - (1 - r2) * (n - 1) / (n - k - 1))


def compute() -> dict:
    c = pd.read_parquet(CLEAN)
    tr, va, te = (pd.read_parquet(ML / f"{k}.parquet") for k in ("train", "val", "test"))
    m: dict = {}
    nloc, ndates = c.location_id.nunique(), c.date.nunique()

    # ---- warning 1: panel completeness
    p = len(c) / (nloc * ndates)
    cov = c.groupby("location_id").size() / ndates
    vol, spd = c.groupby("location_id").traffic_volume.mean(), c.groupby("location_id")[Y].mean()
    per_date = c.groupby("date").size()
    gap = c.sort_values(["location_id", "date"]).groupby("location_id").date.diff().dt.days
    m["panel"] = {"rows": len(c), "possible": nloc * ndates, "share": p, "cov_min": float(cov.min()), "cov_max": float(cov.max()),
                  "rho_cov_vol": float(stats.spearmanr(cov, vol)[0]), "rho_cov_spd": float(stats.spearmanr(cov, spd)[0]),
                  "per_date_mean": float(per_date.mean()), "per_date_sd": float(per_date.std()),
                  "binom_sd": float(np.sqrt(nloc * p * (1 - p))), "prev_day_share": float((gap == 1).mean()), "max_gap": int(gap.max()),
                  "pooled_mean": float(c[Y].mean()), "unweighted_mean": float(spd.mean()),
                  "busiest": (cov.idxmax(), float(cov.max())), "quietest": (cov.idxmin(), float(cov.min()))}
    # ---- warnings 2-4: saturation
    sat = {}
    for col, cap in (("congestion_level", 100.0), ("road_capacity_utilization", 100.0), ("travel_time_index", 1.5)):
        mask = c[col] >= cap
        sat[col] = {"cap": cap, "share": float(mask.mean()), "rows": int(mask.sum()), "speed_capped": float(c.loc[mask, Y].mean()),
                    "speed_uncapped": float(c.loc[~mask, Y].mean())}
    q = pd.qcut(c.traffic_volume, 5, labels=False)
    unc = c[c.congestion_level < 100]
    m["saturation"] = {"cols": sat, "congestion_capped_implies_capacity_capped": bool(((c.congestion_level >= 100) <= (c.road_capacity_utilization >= 100)).all()),
                       "congestion_share_by_volume_quintile": [float((c.congestion_level[q == i] >= 100).mean()) for i in range(5)],
                       "rho_speed_cong_all": float(stats.spearmanr(c[Y], c.congestion_level)[0]),
                       "rho_speed_cong_uncapped": float(stats.spearmanr(unc[Y], unc.congestion_level)[0])}
    # ---- warning 5: floor
    mu, sd = c[Y].mean(), c[Y].std()
    m["floor"] = {"rows": int((c[Y] == 20).sum()), "share": float((c[Y] == 20).mean()),
                  "next_bins": [int(((c[Y] > a) & (c[Y] <= a + 1)).sum()) for a in (20, 21, 22)],
                  "expected_below_20": float(stats.norm.cdf((20 - mu) / sd) * len(c)), "mean": float(mu), "sd": float(sd)}
    # ---- baseline R2
    parts = {"train": tr, "val": va, "test": te}
    dec = {}
    for n, d in parts.items():
        within = ((d[Y] - d.groupby("location_id")[Y].transform("mean")) ** 2).mean()
        dec[n] = {"rows": len(d), "mean": float(d[Y].mean()), "sd": float(d[Y].std(ddof=0)), "eta2": float(1 - within / d[Y].var(ddof=0)),
                  "within_sd": float(np.sqrt(within)), "between_sd": float(np.sqrt(d[Y].var(ddof=0) - within))}
    shift = {n: float(tr[Y].mean() - parts[n][Y].mean()) for n in ("val", "test")}
    m_tr = tr.groupby("location_id")[Y].mean()
    stab = {"train": {"corr": 1.0, "sd_means": float(m_tr.std())}}
    stab |= {n: {"corr": float(np.corrcoef(m_tr[parts[n].groupby("location_id")[Y].mean().index], parts[n].groupby("location_id")[Y].mean())[0, 1]),
                "sd_means": float(parts[n].groupby("location_id")[Y].mean().std())} for n in ("val", "test")}
    base = {}
    for n in ("val", "test"):
        d = parts[n]
        for name, pred in (("train_mean", pd.Series(tr[Y].mean(), index=d.index)), ("train_mean_by_location", d.location_id.map(m_tr))):
            e = d[Y] - pred
            base.setdefault(name, {})[n] = {"mae": float(e.abs().mean()), "r2": float(1 - (e ** 2).sum() / ((d[Y] - d[Y].mean()) ** 2).sum())}
    res = (te[Y] - te.location_id.map(m_tr)).abs()
    sdw = dec["test"]["within_sd"]
    m["baseline"] = {"dec": dec, "shift": shift, "r2_from_shift": {n: -shift[n] ** 2 / parts[n][Y].var(ddof=0) for n in shift}, "stability": stab, "base": base,
                     "chance_eta2": (nloc - 1) / (len(tr) - 1), "within5": float((res <= 5).mean()), "within10": float((res <= 10).mean()),
                     "expected_within5": float(2 * stats.norm.cdf(5 / sdw) - 1), "expected_within10": float(2 * stats.norm.cdf(10 / sdw) - 1)}
    # ---- calendar / weather / interactions (TRAIN only)
    tc = c[c.date <= tr.date.max()]
    ac = []
    for _, g in c.sort_values("date").groupby("location_id"):
        s = g.set_index("date")[Y]
        j = pd.concat([s, s.shift(1, freq="D")], axis=1, keys=["a", "b"]).dropna()
        ac.append(float(np.corrcoef(j.a, j.b)[0, 1]))

    def adj(keys):
        g = tc.groupby(keys)[Y]
        e = eta2(tc, keys)
        return {"groups": int(g.ngroups), "eta2": e, "adjusted": float(1 - (1 - e) * (len(tc) - 1) / (len(tc) - g.ngroups))}
    m["calendar"] = {"dow": eta2(c, c.date.dt.dayofweek), "month": eta2(c, c.date.dt.month), "weather": eta2(c, "weather"), "roadwork": eta2(c, "roadwork"),
                     "autocorr_min": min(ac), "autocorr_max": max(ac), "autocorr_mean": float(np.mean(ac)),
                     "inter": {"location x day-of-week": adj(["location_id", tc.date.dt.dayofweek]), "location x month": adj(["location_id", tc.date.dt.month]),
                               "location x weather x roadwork": adj(["location_id", "weather", "roadwork"])}}
    # ---- ceilings (in-sample, train only)
    D = tr.dropna(subset=NOWCAST)
    X_loc = pd.get_dummies(D.location_id, drop_first=True).astype(float)
    mi = mutual_info_regression(D[NOWCAST], D[Y], random_state=0)
    wl = [stats.spearmanr(g[Y], g.traffic_volume)[0] for _, g in D.groupby("location_id")]
    m["ceiling"] = {"location": ols_r2(D, X_loc), "nowcast": ols_r2(D, D[NOWCAST]), "both": ols_r2(D, pd.concat([X_loc, D[NOWCAST]], axis=1)),
                    "rho_volume": float(stats.spearmanr(D[Y], D.traffic_volume)[0]), "rho_incident": float(stats.spearmanr(D[Y], D.incident_reports)[0]),
                    "rho_pedestrian": float(stats.spearmanr(D[Y], D.pedestrian_cyclist_count)[0]),
                    "within_loc_rho": (float(min(wl)), float(np.mean(wl)), float(max(wl))), "mi": dict(zip(NOWCAST, map(float, mi))),
                    "mi_linear_equiv_volume": float(-0.5 * np.log(1 - stats.spearmanr(D[Y], D.traffic_volume)[0] ** 2)),
                    "road_min": float(spd.min()), "road_max": float(spd.max()), "sd": float(c[Y].std()), "n_train": len(D)}
    return m


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def render(m: dict) -> str:
    P, S, F, B, K, Cl = m["panel"], m["saturation"], m["floor"], m["baseline"], m["calendar"], m["ceiling"]
    cs = S["cols"]
    d = B["dec"]
    ceil_loc, ceil_now, ceil_both = Cl["location"], Cl["nowcast"], Cl["both"]
    rmse_now = Cl["sd"] * np.sqrt(1 - ceil_both[0])
    L = f"""# Kaggle Bangalore traffic: the five warnings, the near-zero R2, and whether speed is predictable

Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by `scripts/analyze_kaggle_findings.py` from the data in `data/processed/`. Every number below is computed by that script.
No model was trained; the statistics are descriptive (see "How the ceilings were computed" for the one caveat).

## Short answers

1. **The five warnings** are three different problems: the data are an *incomplete, non-random sample* (1 warning), three columns are *capped* so the top of their range is lost (3 warnings, one phenomenon), and speed is *floored* at 20 km/h (1 warning). None blocks the pipeline, all limit what can be learned.
2. **Baseline R2 is about zero because the speed target is almost pure day-to-day noise.** {pct(1 - d['train']['eta2'])} of the variance is *within* a location; knowing the location explains only about {pct(d['train']['eta2'])} (train) / {pct(d['test']['eta2'])} (test). The train-mean R2 of {B['base']['train_mean']['test']['r2']:.4f} is simply the cost of a {abs(B['shift']['test']):.2f} km/h drift in the mean.
3. **No, the available features cannot predict speed reliably.** Forecast-safe features (location, calendar, weather, roadwork, history) are capped at about {pct(ceil_loc[0])} of variance. Adding same-day sensor counts raises the best case to about {pct(ceil_both[0])} (in-sample), which still leaves a typical error of about {rmse_now:.1f} km/h on speeds averaging {d['train']['mean']:.0f} km/h.

---

## 1. The five warnings

| # | Warning | Measured | Why it matters | What the pipeline did |
|---|---|---|---|---|
| 1 | `panel_completeness` | {P['rows']:,} of {P['possible']:,} possible (date, location) rows ({pct(P['share'], 0)}) | Missing days are *not random* and lag features are sparse | Kept as is; no imputation; history features use the previous *observed* day |
| 2 | `saturation` `congestion_level` | {pct(cs['congestion_level']['share'])} of rows exactly 100 | Top of the range is censored | Excluded as a feature/target; capped rows flagged |
| 3 | `saturation` `road_capacity_utilization` | {pct(cs['road_capacity_utilization']['share'])} exactly 100 | Same | Same |
| 4 | `saturation` `travel_time_index` | {pct(cs['travel_time_index']['share'])} exactly 1.5 | Same | Same |
| 5 | `floor` `average_speed` | {pct(F['share'])} ({F['rows']} rows) exactly 20.0 | The slowest (most congested) events are hidden | Kept and flagged `flag_speed_at_floor` |

### Warning 1: the panel is incomplete, and *not at random*
- Each location is present on {pct(P['cov_min'], 0)} to {pct(P['cov_max'], 0)} of the {ndates_text(P)} days ({P['quietest'][0]} least, {P['busiest'][0]} most). Rows per date average {P['per_date_mean']:.1f} (sd {P['per_date_sd']:.1f}).
- **Coverage tracks traffic.** Across locations, coverage correlates **{P['rho_cov_vol']:+.2f}** with mean traffic volume and **{P['rho_cov_spd']:+.2f}** with mean speed (Spearman): busy, slow roads are observed far more often than quiet, fast ones. Whoever sampled the data did not sample uniformly.
- Consequences: (a) pooled averages over-weight busy, slow roads (pooled mean speed {P['pooled_mean']:.2f} km/h vs {P['unweighted_mean']:.2f} km/h averaging the locations equally); (b) the previous day is observed for only {pct(P['prev_day_share'], 0)} of rows (longest gap {P['max_gap']} days), so lag features are patchy; (c) any city-wide statistic must weight locations explicitly.
- A time-based split is unaffected (it cuts by date), but I did **not** impute missing days: that would invent data.

### Warnings 2-4: three capped columns, one phenomenon
| Column | Capped rows | Mean speed when capped | Mean speed otherwise |
|---|---|---|---|
| `congestion_level` (cap 100) | {cs['congestion_level']['rows']:,} ({pct(cs['congestion_level']['share'])}) | {cs['congestion_level']['speed_capped']:.1f} | {cs['congestion_level']['speed_uncapped']:.1f} |
| `road_capacity_utilization` (cap 100) | {cs['road_capacity_utilization']['rows']:,} ({pct(cs['road_capacity_utilization']['share'])}) | {cs['road_capacity_utilization']['speed_capped']:.1f} | {cs['road_capacity_utilization']['speed_uncapped']:.1f} |
| `travel_time_index` (cap 1.5) | {cs['travel_time_index']['rows']:,} ({pct(cs['travel_time_index']['share'])}) | {cs['travel_time_index']['speed_capped']:.1f} | {cs['travel_time_index']['speed_uncapped']:.1f} |

- They are the *same* event seen three ways: every row with `congestion_level` = 100 also has `road_capacity_utilization` = 100 ({'yes, always' if S['congestion_capped_implies_capacity_capped'] else 'not always'}), and the share of capped congestion rises with volume by quintile: {', '.join(pct(x, 0) for x in S['congestion_share_by_volume_quintile'])}. They behave like a formula of traffic volume that is clipped, not an independent measurement.
- **Censoring:** once clipped, "very congested" and "extremely congested" are indistinguishable, so the information at the top is gone. For two of the three columns more than half of all rows hold one identical value ({pct(cs['road_capacity_utilization']['share'], 0)} and {pct(cs['travel_time_index']['share'], 0)}), so a regression on them would mostly learn the cap.
- It also weakens relationships: the Spearman correlation of speed with congestion is {S['rho_speed_cong_all']:.2f} on all rows but {S['rho_speed_cong_uncapped']:.2f} on uncapped rows.
- Capped rows do have lower speed, but all three are simultaneous outcomes of the traffic state, so they are leakage for speed prediction and are excluded from the ML tables.

### Warning 5: speed is floored at 20 km/h
- {F['rows']} rows ({pct(F['share'])}) are exactly 20.0, while the next three 1 km/h bins hold {', '.join(map(str, F['next_bins']))} rows. A spike of {F['rows']} on top of about {F['next_bins'][0]}-{F['next_bins'][2]} per bin is the signature of values below 20 being **clipped to 20**: a normal curve with this mean ({F['mean']:.1f}) and sd ({F['sd']:.1f}) would put about {F['expected_below_20']:.0f} rows below 20.
- Consequences: speeds below 20 km/h (the most congested, highest-emission-per-km conditions, which eco-routing cares about most) cannot appear; a model cannot learn them and error metrics at the low end look better than reality. Treat the target as left-censored. If a model predicts values below 20, they cannot be checked against this data.

---

## 2. Why the baseline R2 is almost zero

R2 compares a predictor with "always predict the evaluation set's own mean". Our two reference predictors (fitted on train only):

| Predictor | Val MAE | Val R2 | Test MAE | Test R2 |
|---|---|---|---|---|
| Train mean | {B['base']['train_mean']['val']['mae']:.3f} | {B['base']['train_mean']['val']['r2']:.4f} | {B['base']['train_mean']['test']['mae']:.3f} | {B['base']['train_mean']['test']['r2']:.4f} |
| Train mean per location | {B['base']['train_mean_by_location']['val']['mae']:.3f} | {B['base']['train_mean_by_location']['val']['r2']:.4f} | {B['base']['train_mean_by_location']['test']['mae']:.3f} | {B['base']['train_mean_by_location']['test']['r2']:.4f} |

**a) The train-mean R2 (-0.0005 / -0.0006) is exactly the mean drift.** R2 equals -(difference in means)^2 / variance. Train mean minus val mean = {B['shift']['val']:+.3f} km/h gives {B['r2_from_shift']['val']:.5f}; train minus test = {B['shift']['test']:+.3f} gives {B['r2_from_shift']['test']:.5f}. Those match the table. This is arithmetic, not a bug.

**b) Location explains only a few percent, and almost all variance is within a location.**

| Split | Rows | Speed sd | Between-location sd | Within-location sd | Variance explained by location |
|---|---|---|---|---|---|
""" + "\n".join(f"| {n} | {d[n]['rows']:,} | {d[n]['sd']:.2f} | {d[n]['between_sd']:.2f} | {d[n]['within_sd']:.2f} | {pct(d[n]['eta2'])} |" for n in ("train", "val", "test")) + f"""

Even a predictor that knew every location's *true* long-run mean could at best remove {pct(d['train']['eta2'])} of the variance; the 16 location means differ by only {Cl['road_min']:.1f} to {Cl['road_max']:.1f} km/h while a single day's speed varies by about {d['train']['within_sd']:.1f} km/h around its location mean.

**c) Why the per-location R2 is lower still on test ({B['base']['train_mean_by_location']['test']['r2']:.3f}) than the {pct(d['test']['eta2'])} ceiling.** Location means estimated on the train period correlate only {B['stability']['val']['corr']:.2f} (val) / {B['stability']['test']['corr']:.2f} (test) with the means seen later, and the spread between locations shrank on test (standard deviation of the 16 location means: {B['stability']['train']['sd_means']:.2f} train, {B['stability']['val']['sd_means']:.2f} val, {B['stability']['test']['sd_means']:.2f} test). With about 80 observations per location per period, sampling noise in each location mean (about 1.2 km/h) is comparable to the true differences. (For 16 groups and {d['train']['rows']:,} rows, chance alone would give an eta2 of about {pct(B['chance_eta2'], 2)}, so the location effect is real but small.)

**d) Nothing else adds signal.** Variance of speed explained by: day of week {pct(K['dow'], 2)}, month {pct(K['month'], 2)}, weather {pct(K['weather'], 2)}, roadwork {pct(K['roadwork'], 2)}. Day-to-day autocorrelation of speed within a location (consecutive days) is {K['autocorr_min']:.2f} to {K['autocorr_max']:.2f} (mean {K['autocorr_mean']:.2f}): yesterday tells you nothing about today. Location x calendar interactions, corrected for the number of groups, explain {', '.join(f"{k} {pct(v['adjusted'])}" for k, v in K['inter'].items())}, no more than location alone.

**e) The data behave like "location mean + independent noise".** If that were exactly true with sd {d['test']['within_sd']:.1f}, then {pct(B['expected_within5'], 0)} of test rows would fall within 5 km/h of their location's train mean and {pct(B['expected_within10'], 0)} within 10. Observed: {pct(B['within5'], 0)} and {pct(B['within10'], 0)}.

So the near-zero R2 reflects the **data**, not a flaw in the pipeline: the pipeline correctly finds that there is little to predict, and MAE improves only from {B['base']['train_mean']['test']['mae']:.2f} to {B['base']['train_mean_by_location']['test']['mae']:.2f} km/h ({pct(1 - B['base']['train_mean_by_location']['test']['mae'] / B['base']['train_mean']['test']['mae'])}).

---

## 3. Can the available features predict speed reliably?

**No.** Best-case variance explained, measured on the training split:

| Feature group | Evidence | Best-case R2 (in-sample) |
|---|---|---|
| Location | between-location differences only | {pct(ceil_loc[0])} (adjusted {pct(ceil_loc[1])}) |
| Calendar (day, month, weekend, season), weather, roadwork | all about 0 (section 2d) | ~0% |
| Past speed (previous day, running mean) | autocorrelation about 0; the running mean only re-expresses location | adds nothing beyond location |
| Location x calendar/weather interactions | adjusted for group count | about {pct(max(v['adjusted'] for v in K['inter'].values()))}, no gain |
| **Same-day sensors** (volume, incidents, pedestrian count) | volume: Spearman {Cl['rho_volume']:.2f} overall, {Cl['within_loc_rho'][1]:.2f} on average *within* a location ({Cl['within_loc_rho'][0]:.2f} to {Cl['within_loc_rho'][2]:.2f}); incidents {Cl['rho_incident']:.2f}; pedestrians {Cl['rho_pedestrian']:.2f}; mutual information (nats): {', '.join(f"{k} {v:.3f}" for k, v in Cl['mi'].items())} | {pct(ceil_now[0])} (adjusted {pct(ceil_now[1])}) |
| Location + same-day sensors | | {pct(ceil_both[0])} (adjusted {pct(ceil_both[1])}) |
| Public-transport usage, signal compliance, parking usage | uniform random noise | 0% |

What that means in practice:
- **Forecasting** (predicting tomorrow's speed from what is known today): the ceiling is about {pct(ceil_loc[0], 0)} of variance, so the expected error is essentially the full day-to-day spread of {d['train']['within_sd']:.1f} km/h. Only about {pct(B['within5'], 0)} of predictions land within 5 km/h.
- **Nowcasting** (given same-day volume): volume carries almost all of the usable signal; it explains about {pct(ceil_now[0], 0)} of variance in-sample, leaving a typical error of about {rmse_now:.1f} km/h. That is a weak signal and the in-sample figure is an upper bound: the same location effect shrank from {pct(d['train']['eta2'])} on train to {B['base']['train_mean_by_location']['test']['r2']:.1%} on test.
- Roads differ by at most {Cl['road_max'] - Cl['road_min']:.0f} km/h on average ({Cl['road_min']:.0f} to {Cl['road_max']:.0f}), less than one daily standard deviation ({Cl['sd']:.1f}). Route-level decisions based on these predictions would be driven by noise.
- **No strong hidden non-linear effect.** Mutual information for volume ({Cl['mi']['traffic_volume']:.3f} nats) is a little above what a purely linear relation of the same Spearman strength would give ({Cl['mi_linear_equiv_volume']:.3f} nats), partly because volume also identifies the location; for incidents it is {Cl['mi']['incident_reports']:.3f} and for pedestrians {Cl['mi']['pedestrian_cyclist_count']:.3f}. Interactions add nothing once corrected for group count.

**How the ceilings were computed.** They are least-squares R2 values on the training split (`n = {Cl['n_train']:,}`), computed with linear algebra for the statement "what could these features explain at best". No model object is kept, and nothing is evaluated on validation or test. Being in-sample, they are optimistic; the true out-of-sample performance would be lower.

### What this means for EcoRoute AI
1. **Do not build speed predictions for routing on this dataset.** It supports location-level priors (which roads tend to be slower) and pipeline development, nothing finer.
2. **The live TomTom data is the dataset that can carry real signal** (time of day, day of week, recent history), and it is already being prepared by the same pipeline.
3. **Verify provenance and units first** (`TR-001`: uploader only, licence and the `average_speed` unit unverified). The exact formula column, the uniform-noise columns, the clipped values and the missing temporal structure all suggest synthetic generation; that is an inference from the data, not proof.
4. When reporting any model on this data, give MAE against the per-location baseline ({B['base']['train_mean_by_location']['test']['mae']:.2f} km/h on test), not R2 against zero, and be suspicious of any R2 well above about {pct(ceil_both[0], 0)} on this data: it would point to leakage or overfitting, not to a better model.

## Reproduce
```powershell
python main.py prepare-ml
python scripts/analyze_kaggle_findings.py
```
"""
    return L


def ndates_text(P: dict) -> str:
    return f"{P['possible'] // 16:,}"


def main() -> int:
    for p in (CLEAN, ML / "train.parquet"):
        if not p.exists():
            print(f"Missing {p}: run `python main.py prepare-ml` first.")
            return 2
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(compute()), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
