"""Route scoring: travel time, estimated fuel, estimated CO2 and Fastest / Eco-Friendly / Balanced ranking.

Pipeline for an ordered list of road segments (the output of ``segment_features.build_segment_features``, which
carries ``length_m``, ``speed_mean_kmh`` and every model feature):

1. fuel rate (L/h)  <- ``ved_inference.predict_rate`` (VED model; an ESTIMATE, MAF-derived, trained on Ann Arbor data)
2. travel_time_s    =  length_m / (effective_speed_kmh / 3.6)
3. fuel_l           =  fuel_rate_lph * travel_time_s / 3600
4. co2_g            =  fuel_l * CO2_G_PER_L_GASOLINE

Assumptions (all estimates, not measurements)
---------------------------------------------
* Speed used for time = the segment's ``speed_mean_kmh`` (live TomTom if available, otherwise a static OSM/default
  speed - see ``speed_source`` in segment_features). Static speeds are free-flow assumptions and understate time
  in congestion.
* Zero / tiny speeds: time would be infinite, so the effective speed is floored at ``MIN_SPEED_KMH`` (2 km/h, a
  crawl) and the row is flagged ``speed_floored``. The fuel-rate model still sees the true (e.g. 0 km/h) features.
* CO2 factor: 2,348 g CO2 per litre of gasoline burned = US EPA 8,887 g CO2/gallon (tailpipe only) / 3.78541 L.
  It is TAILPIPE CO2: no fuel-production/upstream emissions. VED fuel is gasoline for ICE/HEV/PHEV, so diesel or
  electricity use is out of scope; for a PHEV, grid electricity is not counted.
* Preferences are weights on route-level time and fuel (CO2 is proportional to fuel here, so "eco" optimises
  both): fastest = 100 % time, eco = 100 % fuel, balanced = 50 / 50. Routes are compared as ratios to the best
  candidate (time / min time, fuel / min fuel), so units cancel and a single route scores exactly its weight sum.

Invalid input policy
--------------------
Missing columns, a non-DataFrame, or an empty frame always raise ``ScoringInputError``. A row with a missing /
negative / non-finite length or speed, or a non-finite predicted fuel rate, is *invalid*: by default
(``on_invalid="raise"``) the call raises; with ``on_invalid="flag"`` the row gets NaN metrics, ``valid=False`` and
the route totals are NaN with ``complete=False`` - a partial sum is never reported as a route total.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from src.models import ved_inference

CO2_G_PER_L_GASOLINE = 2348.0      # US EPA: 8,887 g CO2 / US gallon, / 3.78541 L (tailpipe only)
MIN_SPEED_KMH = 2.0                # floor for travel-time calculation (avoids infinite time at 0 km/h)
PREFERENCE_WEIGHTS: dict[str, dict[str, float]] = {
    "fastest": {"time": 1.0, "fuel": 0.0},
    "eco": {"time": 0.0, "fuel": 1.0},
    "balanced": {"time": 0.5, "fuel": 0.5},
}
_ALIASES = {"fastest": "fastest", "fast": "fastest", "eco": "eco", "eco-friendly": "eco", "eco_friendly": "eco",
            "ecofriendly": "eco", "balanced": "balanced", "balance": "balanced"}
REQUIRED_COLUMNS = ("length_m", "speed_mean_kmh")


class ScoringInputError(ValueError):
    """The segment table cannot be scored (wrong type, empty, missing columns or invalid rows)."""


@dataclass
class RouteScore:
    segments: pd.DataFrame                       # one row per input segment with the computed metrics
    totals: dict                                 # route-level metrics (NaN when not complete)
    preference: str | None = None
    weights: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers
def normalise_preference(preference: str) -> str:
    key = _ALIASES.get(str(preference).strip().lower())
    if key is None:
        raise ValueError(f"unknown preference {preference!r}; choose one of: Fastest, Eco-Friendly, Balanced")
    return key


def travel_time_s(length_m, speed_kmh, min_speed_kmh: float = MIN_SPEED_KMH):
    """Seconds to traverse ``length_m`` at ``speed_kmh`` (speed floored at ``min_speed_kmh``). Vectorised."""
    v = np.maximum(np.asarray(speed_kmh, dtype="float64"), min_speed_kmh)
    return np.asarray(length_m, dtype="float64") / (v / 3.6)


# ----------------------------------------------------------------------------- segment scoring
def score_segments(segments: pd.DataFrame, predictor: Callable[[pd.DataFrame], np.ndarray] | None = None,
                   model_path=None, on_invalid: str = "raise") -> pd.DataFrame:
    """Add fuel_rate_lph, travel_time_s, fuel_l, co2_g (and flags) to a segment feature table.

    ``predictor`` defaults to ``ved_inference.predict_rate`` (``model_path`` selects the saved model). The input
    frame is not modified.
    """
    if on_invalid not in ("raise", "flag"):
        raise ValueError("on_invalid must be 'raise' or 'flag'")
    if not isinstance(segments, pd.DataFrame):
        raise ScoringInputError(f"segments must be a pandas DataFrame, got {type(segments).__name__}")
    if len(segments) == 0:
        raise ScoringInputError("segments has no rows")
    missing = [c for c in REQUIRED_COLUMNS if c not in segments.columns]
    if missing:
        raise ScoringInputError(f"missing required columns: {missing}")
    out = segments.copy()
    length = pd.to_numeric(out["length_m"], errors="coerce").to_numpy(dtype="float64")
    speed = pd.to_numeric(out["speed_mean_kmh"], errors="coerce").to_numpy(dtype="float64")
    valid = np.isfinite(length) & (length >= 0) & np.isfinite(speed) & (speed >= 0)

    rate = np.full(len(out), np.nan)
    if valid.any():
        if predictor is None:
            def predictor(df):                                        # noqa: E306 - default VED predictor
                return ved_inference.predict_rate(df, model_path)
        pred = np.asarray(predictor(out.loc[valid]), dtype="float64")
        if pred.shape != (int(valid.sum()),):
            raise ScoringInputError(f"predictor returned shape {pred.shape}, expected ({int(valid.sum())},)")
        rate[valid] = pred
    valid &= np.isfinite(rate) & (rate >= 0)

    if not valid.all() and on_invalid == "raise":
        bad = out.index[~valid].tolist()
        raise ScoringInputError(f"{int((~valid).sum())} segment(s) have missing/invalid length, speed or predicted "
                                f"fuel rate (index: {bad[:10]}{'...' if len(bad) > 10 else ''}); use on_invalid='flag' "
                                "to score the rest")
    t = np.where(valid, travel_time_s(np.where(valid, length, 0.0), np.where(valid, speed, 0.0)), np.nan)
    fuel = rate * t / 3600.0
    out["valid"] = valid
    out["speed_floored"] = valid & (speed < MIN_SPEED_KMH)
    out["fuel_rate_lph"] = np.where(valid, rate, np.nan)
    out["travel_time_s"] = t
    out["fuel_l"] = np.where(valid, fuel, np.nan)
    out["co2_g"] = out["fuel_l"] * CO2_G_PER_L_GASOLINE
    return out


# ----------------------------------------------------------------------------- route totals
def summarize_route(scored: pd.DataFrame) -> dict:
    """Route-level totals from ``score_segments`` output. NaN totals (complete=False) if any segment is invalid."""
    n = len(scored)
    complete = bool(scored["valid"].all()) if n else False
    dist_m = float(scored["length_m"].sum()) if complete else np.nan
    time_s = float(scored["travel_time_s"].sum()) if complete else np.nan
    fuel_l = float(scored["fuel_l"].sum()) if complete else np.nan
    co2_g = float(scored["co2_g"].sum()) if complete else np.nan
    km = dist_m / 1000.0 if complete else np.nan
    has_live = scored["live_available"].astype(bool) if "live_available" in scored else None
    return {
        "complete": complete, "n_segments": int(n), "n_invalid_segments": int((~scored["valid"]).sum()),
        "n_speed_floored": int(scored["speed_floored"].sum()),
        "distance_km": km, "travel_time_min": time_s / 60.0 if complete else np.nan,
        "avg_speed_kmh": km / (time_s / 3600.0) if complete and time_s > 0 else np.nan,
        "fuel_l": fuel_l, "fuel_l_per_100km": fuel_l / km * 100.0 if complete and km > 0 else np.nan,
        "co2_kg": co2_g / 1000.0 if complete else np.nan,
        "co2_g_per_km": co2_g / km if complete and km > 0 else np.nan,
        "live_distance_share": (float(scored.loc[has_live, "length_m"].sum() / scored["length_m"].sum())
                                if complete and has_live is not None and scored["length_m"].sum() > 0 else np.nan),
    }


def score_route(segments: pd.DataFrame, preference: str = "balanced", predictor=None, model_path=None,
                on_invalid: str = "raise") -> RouteScore:
    """Score one route (ordered segments). Adds ``cost_share`` per segment: its share of the route's weighted
    time/fuel (shares sum to 1 for a complete route); use ``rank_routes`` to compare alternative routes."""
    pref = normalise_preference(preference)
    w = PREFERENCE_WEIGHTS[pref]
    scored = score_segments(segments, predictor=predictor, model_path=model_path, on_invalid=on_invalid)
    totals = summarize_route(scored)
    if totals["complete"]:
        t_tot, f_tot = scored["travel_time_s"].sum(), scored["fuel_l"].sum()
        share_t = scored["travel_time_s"] / t_tot if t_tot > 0 else 0.0
        share_f = scored["fuel_l"] / f_tot if f_tot > 0 else 0.0
        scored["cost_share"] = w["time"] * share_t + w["fuel"] * share_f
    else:
        scored["cost_share"] = np.nan
    return RouteScore(segments=scored, totals=totals, preference=pref, weights=dict(w))


# ----------------------------------------------------------------------------- comparing alternatives
def rank_routes(routes: Mapping[str, dict | RouteScore], preference: str = "balanced") -> pd.DataFrame:
    """Rank alternative routes (name -> totals dict or RouteScore) for a preference; lower score is better.

    score = w_time * time / min_time + w_fuel * fuel / min_fuel (minima over the complete candidates). Incomplete
    routes are listed last with a NaN score and are never ranked first.
    """
    pref = normalise_preference(preference)
    w = PREFERENCE_WEIGHTS[pref]
    if not routes:
        raise ScoringInputError("no routes to rank")
    rows = []
    for name, r in routes.items():
        t = r.totals if isinstance(r, RouteScore) else r
        rows.append({"route": name, "complete": bool(t.get("complete", False)),
                     "travel_time_min": t["travel_time_min"], "fuel_l": t["fuel_l"], "co2_kg": t["co2_kg"],
                     "distance_km": t["distance_km"]})
    df = pd.DataFrame(rows)
    ok = df["complete"] & np.isfinite(df["travel_time_min"]) & np.isfinite(df["fuel_l"])
    df["score"] = np.nan
    if ok.any():
        t_min = df.loc[ok, "travel_time_min"].min()
        f_min = df.loc[ok, "fuel_l"].min()
        rt = df.loc[ok, "travel_time_min"] / t_min if t_min > 0 else 1.0
        rf = df.loc[ok, "fuel_l"] / f_min if f_min > 0 else 1.0
        df.loc[ok, "score"] = w["time"] * rt + w["fuel"] * rf
    df = df.sort_values(["score", "travel_time_min"], na_position="last", kind="stable").reset_index(drop=True)
    df["rank"] = np.where(df["score"].notna(), np.arange(1, len(df) + 1), np.nan)
    df["preference"] = pref
    return df


__all__ = ["CO2_G_PER_L_GASOLINE", "MIN_SPEED_KMH", "PREFERENCE_WEIGHTS", "RouteScore", "ScoringInputError",
           "normalise_preference", "rank_routes", "score_route", "score_segments", "summarize_route", "travel_time_s"]
