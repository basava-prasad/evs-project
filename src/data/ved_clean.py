"""Evidence-based cleaning of VED sample-level data.

Rules (all justified by the audit in docs/ml/VED_FUEL_ENERGY_REPORT.md):
* A value outside a *physical* range becomes NaN (never a row deletion) and is counted per column.
* Zeros are NEVER treated as missing or removed. Zero fuel with the engine off (PHEV in EV mode) is a valid
  observation, and so is speed 0 (stopped), MAF 0 (fuel cut / engine off) and current 0.
* Derived targets are computed here: ``fuel_lph_maf`` (proxy, MAF-based) and ``batt_kw`` (EV/PHEV battery power).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# (low, high) inclusive physical plausibility ranges, chosen from the audit rather than from the data's own extremes.
BOUNDS: dict[str, tuple[float, float]] = {
    "speed_kmh": (0, 200),
    "maf_gs": (0, 350),             # largest V8 at wide-open throttle is ~300 g/s
    "rpm": (0, 8000),
    "abs_load_pct": (0, 400),       # 99.99th pct = 144; raw max = 22 464 (impossible)
    "oat_c": (-30, 45),             # raw has -40/-33 in spring and 50 in summer (sensor artefacts)
    "fuel_rate_lph": (0, 20),       # measured PHEVs (1.4-2.0 L engines): 99.99th pct = 12 L/h; raw max = 83.6
    "hv_voltage_v": (100, 450),     # raw has exactly-0 V readings
    "hv_current_a": (-500, 300),
    "hv_soc_pct": (0, 100.5),       # raw max 100.00003 (float noise) is fine
    "ac_kw": (0, 10), "ac_w": (0, 6000), "heater_w": (0, 10000),
}
BATT_KW_LIMIT = 150.0              # |V*I| above this is not credible for these vehicles

# Gasoline stoichiometric air-fuel ratio and density used for the MAF-based fuel proxy (an ASSUMPTION, see report).
AFR_STOICH = 14.7
GASOLINE_G_PER_L = 745.0
MAX_ACCEL_MS2 = 6.0                # |a| above this between 1-second bins is a sampling artefact, not driving


def maf_to_fuel_lph(maf_gs):
    """Fuel volume rate (L/h) implied by mass air flow assuming stoichiometric gasoline combustion."""
    return np.asarray(maf_gs, dtype="float64") * 3600.0 / (AFR_STOICH * GASOLINE_G_PER_L)


def clean_samples(df: pd.DataFrame, vehicles: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (cleaned frame with derived targets, counts of values masked per column). Row count is unchanged."""
    out = df.copy()
    masked: dict[str, int] = {}
    for col, (lo, hi) in BOUNDS.items():
        if col not in out:
            continue
        bad = out[col].notna() & ((out[col] < lo) | (out[col] > hi))
        n = int(bad.sum())
        if n:
            out.loc[bad, col] = np.nan
            masked[col] = n
    pt = out["veh_id"].map(vehicles.set_index("veh_id")["powertrain"])
    out["powertrain"] = pt.astype("category")

    # Fuel proxy only for vehicles with a combustion engine; EVs have no MAF.
    has_engine = pt.isin(["ICE", "HEV", "PHEV"]).to_numpy()
    out["fuel_lph_maf"] = np.where(has_engine, maf_to_fuel_lph(out["maf_gs"]), np.nan).astype("float32")

    # Battery power, positive = energy taken from the battery. VED current is negative when discharging
    # (verified against SOC drop and acceleration in the audit).
    p = -(out["hv_voltage_v"].astype("float64") * out["hv_current_a"].astype("float64")) / 1000.0
    bad_p = p.abs() > BATT_KW_LIMIT
    masked["batt_kw"] = int(bad_p.sum())
    out["batt_kw"] = p.mask(bad_p).astype("float32")
    return out, masked
