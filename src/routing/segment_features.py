"""Per-road-segment model features for VED fuel-rate inference (no route scoring here).

Inputs
------
* OSM road attributes: ``osm_way_id``, ``highway`` and optionally ``maxspeed``, ``lanes``, ``length_m`` and the raw
  OSM ``tags`` (as stored in data/interim/road_network/osm_highways/*.parquet).
* TomTom live flow rows (data/processed/traffic_history/tomtom_flow_history.parquet schema): ``osm_way_id``,
  ``status``, ``current_speed_kmph``, ``free_flow_speed_kmph``, ``speed_ratio``, ``road_closure``, ``fetched_at_utc``.
* A vehicle profile (``ved_inference.get_vehicle_profile``) and a departure time.

Output: one row per drivable segment with every column ``ved_inference.predict_rate`` needs, plus provenance
columns (``live_available``, ``speed_source``, ``live_age_s``, ``speed_ratio``) so downstream code can see exactly
what was measured and what was assumed.

NEVER INVENTED: live traffic readings
-------------------------------------
A live reading is used only if a TomTom row exists for that way with status 'ok', no road closure, a finite
speed >= 0 and an age <= ``max_live_age_s``. A reading of exactly 0 km/h is a genuine standstill, so it is KEPT
(dropping it would silently replace a jam by free-flow speed); scoring floors the speed for travel time. Otherwise ``live_available`` is False and ``speed_ratio`` stays NaN.
No current speed is ever fabricated. For such segments the *mean speed* falls back to a STATIC value (the OSM
``maxspeed`` tag, else a per-highway-type default) and ``speed_source`` says so. That static value is a
free-flow/typical-speed assumption, NOT a traffic observation, and is likely optimistic in congestion.

ESTIMATED features (assumptions - the router has a speed, not a speed trace)
----------------------------------------------------------------------------
The VED model was trained on 10-second windows with measured acceleration, stops and speed variability. A road
segment only has a mean speed, so these are ESTIMATED, not observed:

* ``speed_std_kmh``, ``speed_max_kmh`` (= mean + median gap), ``accel_mean``, ``accel_pos_mean``, ``accel_neg_mean``,
  ``accel_std``, ``pos_power_proxy`` and ``frac_stopped`` are looked up from VED itself: the median (the mean for
  ``frac_stopped``) of the 1.19 M VED windows in each mean-speed band, linearly interpolated between band centres
  (table ``_SPEED_PROFILE`` below). They describe "typical VED driving at this mean speed" - Ann Arbor, USA, not
  Bengaluru - and carry no information about signals, junction density or local driving style.
* The 0 km/h anchor (all zero, ``frac_stopped`` 1) is an assumption; VED has few windows there.
* Outside the table range the nearest band is used (no extrapolation).
* ``oat_c`` (air temperature) is left NaN: no weather source is wired in; the saved preprocessor median-imputes it.
* ``hour``/``dow``/``month`` come from the departure time (converted to Asia/Kolkata when tz-aware, used as-is
  when naive). One departure time is applied to every segment (no per-segment time-of-arrival shift).
"""
from __future__ import annotations

import ast
import re
from datetime import datetime

import numpy as np
import pandas as pd

from src.features.ved_features import DRIVING_FEATURES, SPEC_CATEGORICAL, SPEC_NUMERIC

LOCAL_TZ = "Asia/Kolkata"
DEFAULT_MAX_LIVE_AGE_S = 15 * 60
MPH_TO_KMH = 1.609344

# Highway classes a car can use. Everything else (footway, path, cycleway, steps, ...) is dropped by default.
DRIVABLE_HIGHWAYS = frozenset({
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
    "tertiary", "tertiary_link", "unclassified", "residential", "living_street", "service", "road",
})
# STATIC fallback mean speeds (km/h) when there is neither live data nor an OSM maxspeed. Assumed typical values,
# not measurements; kept here so they can be tuned.
HIGHWAY_DEFAULT_KMH = {
    "motorway": 80.0, "motorway_link": 50.0, "trunk": 50.0, "trunk_link": 40.0, "primary": 40.0, "primary_link": 30.0,
    "secondary": 35.0, "secondary_link": 30.0, "tertiary": 30.0, "tertiary_link": 25.0, "unclassified": 25.0,
    "residential": 20.0, "living_street": 10.0, "service": 15.0, "road": 25.0,
}
FALLBACK_DEFAULT_KMH = 25.0        # unknown highway value

# Median VED 10 s-window behaviour per mean-speed band (from data/processed/fuel_consumption/ved/
# ved_windows_10s.parquet, 1,194,803 windows; frac_stopped is the band MEAN because its median is 0 above 10 km/h).
# Row 0 is the 0 km/h boundary assumption. Columns follow _SPEED_COLS after the leading speed (km/h) column.
_SPEED_COLS = ["speed_std_kmh", "max_minus_mean", "accel_mean", "accel_pos_mean", "accel_neg_mean", "accel_std",
               "frac_stopped", "pos_power_proxy"]
_SPEED_PROFILE = np.array([
    #  v      std    max-mean  a_mean  a_pos   a_neg   a_std  stopped  pp
    [0.0,   0.000,  0.000,    0.000,  0.000,  0.000,  0.000, 1.000,  0.000],
    [5.1,   3.983,  6.889,   -0.051,  0.090, -0.165,  0.471, 0.331,  0.076],
    [15.3,  8.400, 11.667,   -0.045,  0.239, -0.297,  0.614, 0.069,  0.915],
    [25.2,  7.695,  9.778,    0.015,  0.255, -0.233,  0.560, 0.014,  1.693],
    [35.2,  5.982,  7.800,    0.038,  0.190, -0.139,  0.442, 0.002,  1.809],
    [50.7,  2.650,  5.212,    0.021,  0.100, -0.075,  0.250, 0.000,  1.418],
    [65.7,  1.731,  3.303,    0.008,  0.074, -0.064,  0.179, 0.000,  1.368],
    [103.0, 1.583,  3.037,    0.003,  0.062, -0.057,  0.155, 0.000,  1.755],
])
MAX_SPEED_KMH = 200.0              # guard; the VED model's accepted range is <= 250


# ----------------------------------------------------------------------------- OSM attributes
def parse_maxspeed(value) -> float:
    """OSM maxspeed -> km/h. Accepts '50', '50 km/h', '30 mph'; NaN for 'none', 'signals', 'IN:urban', etc."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(mph|km/h|kmh|kph)?\s*", str(value).lower())
    if not m:
        return np.nan
    v = float(m.group(1)) * (MPH_TO_KMH if m.group(2) == "mph" else 1.0)
    return v if 0 < v <= MAX_SPEED_KMH else np.nan


def _tag(tags, key: str):
    """Look a key up in OSM tags stored as a list of (k, v) pairs, a dict, or their string form."""
    if tags is None or (isinstance(tags, float) and np.isnan(tags)):
        return None
    if isinstance(tags, str):
        try:
            tags = ast.literal_eval(tags)
        except (ValueError, SyntaxError):
            return None
    items = tags.items() if isinstance(tags, dict) else tags
    for kv in items:
        try:
            if kv[0] == key:
                return kv[1]
        except (TypeError, IndexError, KeyError):
            continue
    return None


def osm_attributes(osm: pd.DataFrame) -> pd.DataFrame:
    """Normalise OSM rows to: osm_way_id, highway, maxspeed_kmh, lanes, length_m (NaN where unknown)."""
    if "osm_way_id" not in osm.columns:
        raise ValueError("OSM table needs an 'osm_way_id' column")
    out = pd.DataFrame({"osm_way_id": osm["osm_way_id"].astype("int64")})
    out["highway"] = osm["highway"].astype("object") if "highway" in osm else None
    if "maxspeed" in osm:
        ms = osm["maxspeed"]
    elif "tags" in osm:
        ms = osm["tags"].map(lambda t: _tag(t, "maxspeed"))
    else:
        ms = None
    out["maxspeed_kmh"] = ms.map(parse_maxspeed).astype("float64") if ms is not None else np.nan
    out["lanes"] = pd.to_numeric(osm["lanes"], errors="coerce") if "lanes" in osm else np.nan
    out["length_m"] = pd.to_numeric(osm["length_m"], errors="coerce") if "length_m" in osm else np.nan
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------- live traffic
def usable_live_speeds(live: pd.DataFrame | None, now: datetime | pd.Timestamp | None = None,
                       max_age_s: float = DEFAULT_MAX_LIVE_AGE_S) -> pd.DataFrame:
    """Latest *valid* TomTom reading per ``osm_way_id`` (the index), or an empty frame. Never fills gaps.

    A row is valid when status == 'ok' (if a status column exists), it is not a road closure, the speed is finite
    and >= 0, and (when ``now`` is given) its timestamp is readable, not in the future, and <= ``max_age_s`` old.
    """
    cols = ["current_speed_kmph", "free_flow_speed_kmph", "speed_ratio", "live_age_s"]
    empty = pd.DataFrame(columns=cols, index=pd.Index([], name="osm_way_id", dtype="int64"), dtype="float64")
    if live is None or len(live) == 0:
        return empty
    for c in ("osm_way_id", "current_speed_kmph"):
        if c not in live.columns:
            raise ValueError(f"live traffic table needs a '{c}' column")
    d = live.copy()
    ok = pd.Series(True, index=d.index)
    if "status" in d:
        ok &= d["status"].eq("ok")
    if "road_closure" in d:
        ok &= ~d["road_closure"].fillna(False).astype(bool)
    d["current_speed_kmph"] = pd.to_numeric(d["current_speed_kmph"], errors="coerce")
    ok &= np.isfinite(d["current_speed_kmph"]) & (d["current_speed_kmph"] >= 0)
    tcol = "fetched_at_utc" if "fetched_at_utc" in d else ("collected_at_utc" if "collected_at_utc" in d else None)
    d["live_age_s"] = np.nan
    if tcol is not None:
        t = pd.to_datetime(d[tcol], utc=True, errors="coerce")
        d["_t"] = t
        if now is not None:
            ref = pd.Timestamp(now)
            ref = ref.tz_localize(LOCAL_TZ) if ref.tzinfo is None else ref
            age = (ref.tz_convert("UTC") - t).dt.total_seconds()
            d["live_age_s"] = age
            ok &= age.notna() & (age <= max_age_s) & (age >= -60)
    elif now is not None:
        ok &= False            # freshness cannot be established -> refuse rather than assume the reading is fresh
    d = d[ok]
    if len(d) == 0:
        return empty
    if tcol is not None:
        d = d.sort_values("_t")
    d = d.drop_duplicates("osm_way_id", keep="last")
    for c in ("free_flow_speed_kmph", "speed_ratio"):
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d else np.nan
    out = d.set_index(d["osm_way_id"].astype("int64"))[cols]
    out.index.name = "osm_way_id"
    return out


# ----------------------------------------------------------------------------- feature construction
def _departure_parts(departure: datetime | pd.Timestamp) -> tuple[float, int, int]:
    t = pd.Timestamp(departure)
    if t.tzinfo is not None:
        t = t.tz_convert(LOCAL_TZ)
    return t.hour + t.minute / 60.0, t.dayofweek, t.month


def estimate_window_features(speed_kmh) -> pd.DataFrame:
    """ESTIMATE speed variability / acceleration / stopping features from mean speed alone (see module docstring)."""
    v = np.clip(np.asarray(speed_kmh, dtype="float64"), 0.0, MAX_SPEED_KMH)
    vals = {c: np.interp(v, _SPEED_PROFILE[:, 0], _SPEED_PROFILE[:, i + 1]) for i, c in enumerate(_SPEED_COLS)}
    return pd.DataFrame({
        "speed_mean_kmh": v,
        "speed_max_kmh": v + vals["max_minus_mean"],
        "speed_std_kmh": vals["speed_std_kmh"], "accel_mean": vals["accel_mean"],
        "accel_pos_mean": vals["accel_pos_mean"], "accel_neg_mean": vals["accel_neg_mean"],
        "accel_std": vals["accel_std"], "frac_stopped": np.clip(vals["frac_stopped"], 0, 1),
        "pos_power_proxy": vals["pos_power_proxy"],
    })


def build_segment_features(osm: pd.DataFrame, vehicle_profile: dict, departure: datetime | pd.Timestamp,
                           live: pd.DataFrame | None = None, max_live_age_s: float = DEFAULT_MAX_LIVE_AGE_S,
                           now: datetime | pd.Timestamp | None = None, include_non_drivable: bool = False,
                           live_validated: pd.DataFrame | None = None) -> pd.DataFrame:
    """One feature row per segment, ready for ``ved_inference.predict_rate``.

    ``now`` (default: the departure time) is the reference for live-reading freshness. Pass the real current time
    when planning a future departure so that old readings are still rejected by age.

    ``live_validated`` (advanced): readings already validated by ``usable_live_speeds`` (e.g. attached to a
    RoadGraph); when given, ``live`` is ignored and nothing is re-validated.
    """
    missing_spec = [c for c in [*SPEC_CATEGORICAL, *SPEC_NUMERIC] if c not in vehicle_profile]
    if missing_spec:
        raise ValueError(f"vehicle profile lacks {missing_spec}")
    seg = osm_attributes(osm)
    if not include_non_drivable:
        seg = seg[seg["highway"].isin(DRIVABLE_HIGHWAYS)]
    seg = seg.drop_duplicates("osm_way_id").reset_index(drop=True)

    lv = (live_validated if live_validated is not None
          else usable_live_speeds(live, now=now if now is not None else departure, max_age_s=max_live_age_s))
    joined = lv.reindex(seg["osm_way_id"])
    has_live = joined["current_speed_kmph"].notna().to_numpy()

    static = seg["maxspeed_kmh"].to_numpy()
    default = seg["highway"].map(HIGHWAY_DEFAULT_KMH).fillna(FALLBACK_DEFAULT_KMH).to_numpy()
    speed = np.where(has_live, joined["current_speed_kmph"].to_numpy(), np.where(np.isfinite(static), static, default))
    source = np.where(has_live, "live_tomtom", np.where(np.isfinite(static), "osm_maxspeed", "highway_default"))

    hour, dow, month = _departure_parts(departure)
    out = pd.concat([seg[["osm_way_id", "highway", "lanes", "length_m"]], estimate_window_features(speed)], axis=1)
    out["oat_c"] = np.nan                                  # no weather source: imputed by the saved preprocessor
    out["hour"], out["dow"], out["month"] = np.float64(hour), np.int64(dow), np.int64(month)
    for k in [*SPEC_CATEGORICAL, *SPEC_NUMERIC]:
        out[k] = np.nan if vehicle_profile[k] is None else vehicle_profile[k]
    out["live_available"] = has_live
    out["speed_source"] = source
    out["live_age_s"] = joined["live_age_s"].to_numpy()
    out["speed_ratio"] = np.where(has_live, joined["speed_ratio"].to_numpy(), np.nan)
    missing = [c for c in DRIVING_FEATURES if c not in out.columns]
    assert not missing, f"internal error: driving features not generated: {missing}"
    return out


__all__ = ["DRIVABLE_HIGHWAYS", "build_segment_features", "estimate_window_features", "osm_attributes",
           "parse_maxspeed", "usable_live_speeds"]
