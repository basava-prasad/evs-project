# Kaggle Bangalore traffic: the five warnings, the near-zero R2, and whether speed is predictable

Generated 2026-11-12 14:37 UTC by `scripts/analyze_kaggle_findings.py` from the data in `data/processed/`. Every number below is computed by that script.
No model was trained; the statistics are descriptive (see "How the ceilings were computed" for the one caveat).

## Short answers

1. **The five warnings** are three different problems: the data are an *incomplete, non-random sample* (1 warning), three columns are *capped* so the top of their range is lost (3 warnings, one phenomenon), and speed is *floored* at 20 km/h (1 warning). None blocks the pipeline, all limit what can be learned.
2. **Baseline R2 is about zero because the speed target is almost pure day-to-day noise.** 94.4% of the variance is *within* a location; knowing the location explains only about 5.6% (train) / 4.4% (test). The train-mean R2 of -0.0006 is simply the cost of a 0.26 km/h drift in the mean.
3. **No, the available features cannot predict speed reliably.** Forecast-safe features (location, calendar, weather, roadwork, history) are capped at about 5.6% of variance. Adding same-day sensor counts raises the best case to about 13.1% (in-sample), which still leaves a typical error of about 10.0 km/h on speeds averaging 39 km/h.

---

## 1. The five warnings

| # | Warning | Measured | Why it matters | What the pipeline did |
|---|---|---|---|---|
| 1 | `panel_completeness` | 8,936 of 15,232 possible (date, location) rows (59%) | Missing days are *not random* and lag features are sparse | Kept as is; no imputation; history features use the previous *observed* day |
| 2 | `saturation` `congestion_level` | 43.5% of rows exactly 100 | Top of the range is censored | Excluded as a feature/target; capped rows flagged |
| 3 | `saturation` `road_capacity_utilization` | 73.7% exactly 100 | Same | Same |
| 4 | `saturation` `travel_time_index` | 58.5% exactly 1.5 | Same | Same |
| 5 | `floor` `average_speed` | 4.1% (365 rows) exactly 20.0 | The slowest (most congested) events are hidden | Kept and flagged `flag_speed_at_floor` |

### Warning 1: the panel is incomplete, and *not at random*
- Each location is present on 29% to 90% of the 952 days (silk-board-junction least, 100-feet-road most). Rows per date average 9.4 (sd 1.7).
- **Coverage tracks traffic.** Across locations, coverage correlates **+0.85** with mean traffic volume and **-0.87** with mean speed (Spearman): busy, slow roads are observed far more often than quiet, fast ones. Whoever sampled the data did not sample uniformly.
- Consequences: (a) pooled averages over-weight busy, slow roads (pooled mean speed 39.45 km/h vs 40.18 km/h averaging the locations equally); (b) the previous day is observed for only 65% of rows (longest gap 17 days), so lag features are patchy; (c) any city-wide statistic must weight locations explicitly.
- A time-based split is unaffected (it cuts by date), but I did **not** impute missing days: that would invent data.

### Warnings 2-4: three capped columns, one phenomenon
| Column | Capped rows | Mean speed when capped | Mean speed otherwise |
|---|---|---|---|
| `congestion_level` (cap 100) | 3,884 (43.5%) | 35.6 | 42.4 |
| `road_capacity_utilization` (cap 100) | 6,585 (73.7%) | 37.5 | 45.0 |
| `travel_time_index` (cap 1.5) | 5,226 (58.5%) | 35.6 | 44.9 |

- They are the *same* event seen three ways: every row with `congestion_level` = 100 also has `road_capacity_utilization` = 100 (yes, always), and the share of capped congestion rises with volume by quintile: 0%, 0%, 20%, 97%, 100%. They behave like a formula of traffic volume that is clipped, not an independent measurement.
- **Censoring:** once clipped, "very congested" and "extremely congested" are indistinguishable, so the information at the top is gone. For two of the three columns more than half of all rows hold one identical value (74% and 58%), so a regression on them would mostly learn the cap.
- It also weakens relationships: the Spearman correlation of speed with congestion is -0.37 on all rows but -0.28 on uncapped rows.
- Capped rows do have lower speed, but all three are simultaneous outcomes of the traffic state, so they are leakage for speed prediction and are excluded from the ML tables.

### Warning 5: speed is floored at 20 km/h
- 365 rows (4.1%) are exactly 20.0, while the next three 1 km/h bins hold 81, 90, 91 rows. A spike of 365 on top of about 81-91 per bin is the signature of values below 20 being **clipped to 20**: a normal curve with this mean (39.4) and sd (10.7) would put about 310 rows below 20.
- Consequences: speeds below 20 km/h (the most congested, highest-emission-per-km conditions, which eco-routing cares about most) cannot appear; a model cannot learn them and error metrics at the low end look better than reality. Treat the target as left-censored. If a model predicts values below 20, they cannot be checked against this data.

---

## 2. Why the baseline R2 is almost zero

R2 compares a predictor with "always predict the evaluation set's own mean". Our two reference predictors (fitted on train only):

| Predictor | Val MAE | Val R2 | Test MAE | Test R2 |
|---|---|---|---|---|
| Train mean | 8.597 | -0.0005 | 8.493 | -0.0006 |
| Train mean per location | 8.394 | 0.0447 | 8.341 | 0.0261 |

**a) The train-mean R2 (-0.0005 / -0.0006) is exactly the mean drift.** R2 equals -(difference in means)^2 / variance. Train mean minus val mean = +0.230 km/h gives -0.00046; train minus test = -0.257 gives -0.00059. Those match the table. This is arithmetic, not a bug.

**b) Location explains only a few percent, and almost all variance is within a location.**

| Split | Rows | Speed sd | Between-location sd | Within-location sd | Variance explained by location |
|---|---|---|---|---|---|
| train | 6,251 | 10.72 | 2.54 | 10.42 | 5.6% |
| val | 1,365 | 10.73 | 2.58 | 10.42 | 5.8% |
| test | 1,320 | 10.60 | 2.23 | 10.36 | 4.4% |

Even a predictor that knew every location's *true* long-run mean could at best remove 5.6% of the variance; the 16 location means differ by only 36.0 to 44.0 km/h while a single day's speed varies by about 10.4 km/h around its location mean.

**c) Why the per-location R2 is lower still on test (0.026) than the 4.4% ceiling.** Location means estimated on the train period correlate only 0.88 (val) / 0.84 (test) with the means seen later, and the spread between locations shrank on test (standard deviation of the 16 location means: 2.81 train, 3.01 val, 2.41 test). With about 80 observations per location per period, sampling noise in each location mean (about 1.2 km/h) is comparable to the true differences. (For 16 groups and 6,251 rows, chance alone would give an eta2 of about 0.24%, so the location effect is real but small.)

**d) Nothing else adds signal.** Variance of speed explained by: day of week 0.01%, month 0.10%, weather 0.00%, roadwork 0.02%. Day-to-day autocorrelation of speed within a location (consecutive days) is -0.06 to 0.06 (mean -0.00): yesterday tells you nothing about today. Location x calendar interactions, corrected for the number of groups, explain location x day-of-week 5.2%, location x month 4.8%, location x weather x roadwork 5.2%, no more than location alone.

**e) The data behave like "location mean + independent noise".** If that were exactly true with sd 10.4, then 37% of test rows would fall within 5 km/h of their location's train mean and 67% within 10. Observed: 38% and 66%.

So the near-zero R2 reflects the **data**, not a flaw in the pipeline: the pipeline correctly finds that there is little to predict, and MAE improves only from 8.49 to 8.34 km/h (1.8%).

---

## 3. Can the available features predict speed reliably?

**No.** Best-case variance explained, measured on the training split:

| Feature group | Evidence | Best-case R2 (in-sample) |
|---|---|---|
| Location | between-location differences only | 5.6% (adjusted 5.4%) |
| Calendar (day, month, weekend, season), weather, roadwork | all about 0 (section 2d) | ~0% |
| Past speed (previous day, running mean) | autocorrelation about 0; the running mean only re-expresses location | adds nothing beyond location |
| Location x calendar/weather interactions | adjusted for group count | about 5.2%, no gain |
| **Same-day sensors** (volume, incidents, pedestrian count) | volume: Spearman -0.38 overall, -0.27 on average *within* a location (-0.41 to -0.08); incidents -0.18; pedestrians 0.15; mutual information (nats): traffic_volume 0.110, incident_reports 0.002, pedestrian_cyclist_count 0.031 | 12.7% (adjusted 12.6%) |
| Location + same-day sensors | | 13.1% (adjusted 12.8%) |
| Public-transport usage, signal compliance, parking usage | uniform random noise | 0% |

What that means in practice:
- **Forecasting** (predicting tomorrow's speed from what is known today): the ceiling is about 6% of variance, so the expected error is essentially the full day-to-day spread of 10.4 km/h. Only about 38% of predictions land within 5 km/h.
- **Nowcasting** (given same-day volume): volume carries almost all of the usable signal; it explains about 13% of variance in-sample, leaving a typical error of about 10.0 km/h. That is a weak signal and the in-sample figure is an upper bound: the same location effect shrank from 5.6% on train to 2.6% on test.
- Roads differ by at most 8 km/h on average (36 to 44), less than one daily standard deviation (10.7). Route-level decisions based on these predictions would be driven by noise.
- **No strong hidden non-linear effect.** Mutual information for volume (0.110 nats) is a little above what a purely linear relation of the same Spearman strength would give (0.079 nats), partly because volume also identifies the location; for incidents it is 0.002 and for pedestrians 0.031. Interactions add nothing once corrected for group count.

**How the ceilings were computed.** They are least-squares R2 values on the training split (`n = 6,251`), computed with linear algebra for the statement "what could these features explain at best". No model object is kept, and nothing is evaluated on validation or test. Being in-sample, they are optimistic; the true out-of-sample performance would be lower.

### What this means for EcoRoute AI
1. **Do not build speed predictions for routing on this dataset.** It supports location-level priors (which roads tend to be slower) and pipeline development, nothing finer.
2. **The live TomTom data is the dataset that can carry real signal** (time of day, day of week, recent history), and it is already being prepared by the same pipeline.
3. **Verify provenance and units first** (`TR-001`: uploader only, licence and the `average_speed` unit unverified). The exact formula column, the uniform-noise columns, the clipped values and the missing temporal structure all suggest synthetic generation; that is an inference from the data, not proof.
4. When reporting any model on this data, give MAE against the per-location baseline (8.34 km/h on test), not R2 against zero, and be suspicious of any R2 well above about 13% on this data: it would point to leakage or overfitting, not to a better model.

## Reproduce
```powershell
python main.py prepare-ml
python scripts/analyze_kaggle_findings.py
```
