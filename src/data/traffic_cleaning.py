"""Cleaning for the two traffic datasets. Pure functions: input frames are never modified, nothing is written here.

Philosophy: type and normalise, *flag* data-quality problems, and only drop rows that are invalid or duplicated.
Capped / floored values are kept (and flagged) rather than "fixed", because replacing them would invent data.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.data.traffic_schema import KAGGLE_ROAD_AREA

KAGGLE_RENAME = {
    "Date": "date", "Area Name": "area", "Road/Intersection Name": "location", "Traffic Volume": "traffic_volume",
    "Average Speed": "average_speed", "Travel Time Index": "travel_time_index", "Congestion Level": "congestion_level",
    "Road Capacity Utilization": "road_capacity_utilization", "Incident Reports": "incident_reports",
    "Environmental Impact": "environmental_impact", "Public Transport Usage": "public_transport_usage",
    "Traffic Signal Compliance": "traffic_signal_compliance", "Parking Usage": "parking_usage",
    "Pedestrian and Cyclist Count": "pedestrian_cyclist_count", "Weather Conditions": "weather",
    "Roadwork and Construction Activity": "roadwork",
}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def clean_kaggle(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Typed, snake_case, sorted copy of the Kaggle data with quality flags. Returns (clean, actions)."""
    actions: dict = {"rows_in": len(raw)}
    df = raw.rename(columns=KAGGLE_RENAME).copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    for c in ("traffic_volume", "incident_reports", "pedestrian_cyclist_count"):
        df[c] = df[c].astype("int64")
    for c in ("average_speed", "travel_time_index", "congestion_level", "road_capacity_utilization", "environmental_impact",
              "public_transport_usage", "traffic_signal_compliance", "parking_usage"):
        df[c] = df[c].astype("float64")
    df["location_id"] = df["location"].map(slug)
    df["roadwork"] = df["roadwork"].map({"Yes": True, "No": False}).astype(bool)
    for c in ("area", "location", "weather"):
        df[c] = df[c].astype("string").str.strip()
    before = len(df)
    df = df.drop_duplicates(["date", "location_id"], keep="first")
    actions["duplicate_date_location_dropped"] = before - len(df)
    # flags (values are kept)
    df["flag_speed_at_floor"] = df["average_speed"].eq(20.0)
    df["flag_congestion_capped"] = df["congestion_level"].ge(100.0)
    df["flag_capacity_capped"] = df["road_capacity_utilization"].ge(100.0)
    df["flag_tti_capped"] = df["travel_time_index"].ge(1.5)
    # exact-duplicate-of-volume check (documented leakage: environmental_impact == 0.002 * volume + 50)
    fit = np.polyfit(df["traffic_volume"], df["environmental_impact"], 1)
    resid = (df["environmental_impact"] - np.polyval(fit, df["traffic_volume"])).abs().max()
    actions["environmental_impact_vs_volume"] = {"slope": round(float(fit[0]), 6), "intercept": round(float(fit[1]), 4),
                                                 "max_abs_residual": round(float(resid), 6)}
    for c in ("flag_speed_at_floor", "flag_congestion_capped", "flag_capacity_capped", "flag_tti_capped"):
        actions[c] = int(df[c].sum())
    df = df.sort_values(["date", "location_id"]).reset_index(drop=True)
    actions["rows_out"] = len(df)
    return df, actions


def clean_live(readings: pd.DataFrame, valid: pd.Series, reason: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Keep valid, successful readings; de-duplicate; sort by time. Quarantined rows are counted by reason, not deleted anywhere."""
    actions: dict = {"readings_in": len(readings)}
    status_ok = readings["status"].eq("ok")
    keep = valid & status_ok
    actions["failed_readings"] = int((~status_ok).sum())
    actions["quarantined_invalid_ok_readings"] = int((status_ok & ~valid).sum())
    actions["quarantine_reasons"] = reason[status_ok & ~valid].value_counts().to_dict()
    df = readings[keep].copy()
    df["fetched_at_utc"] = pd.to_datetime(df["fetched_at_utc"], utc=True)
    df["collected_at_utc"] = pd.to_datetime(df["collected_at_utc"], utc=True)
    before = len(df)
    df = df.sort_values(["fetched_at_utc", "location_id"]).drop_duplicates(["location_id", "fetched_at_utc"], keep="first")
    actions["duplicates_dropped"] = before - len(df)
    for c in ("current_speed_kmph", "free_flow_speed_kmph", "current_travel_time_s", "free_flow_travel_time_s", "confidence",
              "congestion_index", "speed_ratio", "delay_s", "lat", "lon"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["road_closure"] = df["road_closure"].astype(bool)
    actions["closure_readings"] = int(df["road_closure"].sum())
    actions["low_confidence_readings(<0.8)"] = int((df["confidence"] < 0.8).sum())
    df = df.reset_index(drop=True)
    actions["readings_out"] = len(df)
    return df, actions
