# Model results

Generated 2026-11-30 04:22 by `python main.py train`. Every number is computed by that run.

## 1. Live traffic speed (TomTom, collected for this project)

2,995 readings from 15 Bengaluru locations over 19 days (2026-11-12 18:53 to 2026-11-30 01:49 IST). 169 failed requests and 208 road-closure readings are excluded. Hours of day never observed: [5, 6, 9]. Target: `speed_ratio` (current / free-flow speed).

Split by time: train 2263 rows (2026-11-12 to 2026-11-25); val 472 rows (2026-11-25 to 2026-11-28); test 468 rows (2026-11-28 to 2026-11-29).

### Later times on the monitored roads

| Model | Val RMSE | Val R² | Test MAE | Test RMSE | Test R² | Test MAE (km/h) |
|---|---|---|---|---|---|---|
| **hist_gb** | 0.0669 | 0.821 | 0.0323 | 0.0584 | 0.799 | 0.95 |
| xgboost | 0.0675 | 0.818 | 0.0313 | 0.0570 | 0.808 | 0.94 |
| random_forest | 0.0680 | 0.815 | 0.0341 | 0.0644 | 0.755 | 0.97 |
| extra_trees | 0.0705 | 0.801 | 0.0345 | 0.0673 | 0.733 | 0.95 |
| ridge | 0.0746 | 0.777 | 0.0411 | 0.0791 | 0.632 | 1.21 |
| baseline_location_hour | 0.0990 | 0.608 | 0.0680 | 0.0981 | 0.434 | 2.08 |
| baseline_hour_profile | 0.1079 | 0.534 | 0.0694 | 0.1050 | 0.350 | 2.22 |
| baseline_mean | 0.1584 | -0.005 | 0.1227 | 0.1398 | -0.151 | 3.88 |

Chosen on validation: **hist_gb**. Test RMSE against the best simple baseline (baseline_location_hour): 40% lower. This model uses each road's recent readings and is reported for evaluation; the router uses live readings where fresh and the model below elsewhere. The validation and test periods are only a few days each, so expect these figures to move as more data is collected.

### Roads the model has never seen (used by the router)

| Model | Val RMSE (later time) | Test RMSE (later time) | RMSE (location held out) | R² (location held out) | MAE km/h (location held out) |
|---|---|---|---|---|---|
| **hist_gb** | 0.0804 | 0.0588 | 0.0937 | 0.595 | 1.98 |
| random_forest | 0.0845 | 0.0718 | 0.0963 | 0.573 | 2.00 |
| extra_trees | 0.0853 | 0.0697 | 0.0979 | 0.558 | 1.96 |
| xgboost | 0.0807 | 0.0628 | 0.1265 | 0.263 | 2.54 |
| baseline_hour_profile | 0.1079 | 0.1050 | 0.1126 | 0.416 | 2.54 |
| ridge | 0.1114 | 0.1066 | 0.1187 | 0.351 | 2.81 |
| baseline_mean | 0.1584 | 0.1398 | 0.1483 | -0.014 | 4.09 |

Deployed in the router: **hist_gb** (lowest validation + held-out-location error).

Limits: 15 locations on trunk, primary and secondary roads only. Congestion on tertiary roads is taken from the secondary-road estimate, and on residential/service roads from the city-wide average for that time; both are assumptions that this data cannot test.

## 2. Gridded CO2 emissions (CHETNA-Road, Bengaluru 2021)

907,390 cell-days (37.3% of the grid is empty). Features: position, calendar and road length per class from OpenStreetMap. Units: tonnes CO2 per cell per day.

### Later months (train Jan-Sep, validate Oct, test Nov-Dec)

| Model | Val RMSE | Val R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|
| **baseline_cell_mean** | 0.232 | 0.971 | 0.269 | 0.416 | 0.917 |
| random_forest | 0.282 | 0.957 | 0.289 | 0.450 | 0.903 |
| xgboost | 0.305 | 0.950 | 0.302 | 0.443 | 0.906 |
| hist_gb | 0.406 | 0.911 | 0.381 | 0.533 | 0.864 |
| ridge | 0.794 | 0.657 | 0.664 | 0.889 | 0.622 |

Training uses a random sample of 150,000 rows.

The simple per-cell mean is best here: emissions at a place barely change, so no model beats memorising it.

### Unseen areas (blocks of cells held out)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **xgboost** | 0.596 | 0.782 | 0.664 |
| hist_gb | 0.596 | 0.783 | 0.663 |
| random_forest | 0.597 | 0.788 | 0.658 |
| ridge | 0.617 | 0.815 | 0.635 |
| baseline_mean | 1.118 | 1.358 | -0.014 |

**xgboost** fills grid cells that have roads but no data. Routing uses this grid as a relative pollution-exposure layer, not as a measurement of air quality at street level.

## 3. Kaggle Bangalore traffic (daily average speed)

Split by date. Not used for routing: see [KAGGLE_TRAFFIC_FINDINGS.md](KAGGLE_TRAFFIC_FINDINGS.md).

### Forecast features

| Model | Val RMSE | Val R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|
| **baseline_location_mean** | 10.488 | 0.045 | 8.347 | 10.473 | 0.024 |
| ridge | 10.535 | 0.036 | 8.361 | 10.498 | 0.019 |
| xgboost | 10.573 | 0.029 | 8.391 | 10.537 | 0.012 |
| hist_gb | 10.587 | 0.026 | 8.399 | 10.588 | 0.003 |
| random_forest | 10.619 | 0.021 | 8.500 | 10.671 | -0.013 |
| extra_trees | 10.839 | -0.020 | 8.639 | 10.852 | -0.048 |

### Nowcast features

| Model | Val RMSE | Val R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|
| **random_forest** | 9.872 | 0.154 | 7.670 | 9.675 | 0.167 |
| hist_gb | 9.876 | 0.153 | 7.696 | 9.693 | 0.164 |
| xgboost | 9.890 | 0.150 | 7.700 | 9.699 | 0.163 |
| extra_trees | 9.910 | 0.147 | 7.841 | 9.813 | 0.143 |
| ridge | 10.213 | 0.094 | 8.081 | 10.101 | 0.092 |
| baseline_location_mean | 10.488 | 0.045 | 8.347 | 10.473 | 0.024 |

R² close to zero (or to the location baseline) means the dataset carries very little predictable signal. That is a property of the data, not something more tuning can fix.

## 4. Fuel-rate model (VED, Ann Arbor, USA)

Used by the router for fuel and CO2: **hist_gb**, test R² 0.739, MAE 0.98 L/h on vehicles never seen in training (trip-level R² for L/100 km: 0.806). Full report: [VED_FUEL_ENERGY_REPORT.md](VED_FUEL_ENERGY_REPORT.md). It was trained on US driving, so fuel figures for Bengaluru are estimates.
