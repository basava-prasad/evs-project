"""Adapter: RoadGraph edges -> valid scoring inputs -> per-edge / per-path time, fuel and CO2. No route search here.

Why an adapter is needed
------------------------
A graph holds MANY edges per OSM way (one per consecutive node pair), but ``segment_features.build_segment_features``
works per way and de-duplicates ``osm_way_id``. Feeding edges straight in would collapse them. This module:

1. builds one feature row per UNIQUE way (``build_segment_features``), using the way's highway / maxspeed / lanes and
   the live TomTom reading already attached to the graph (matched by the ORIGINAL ``osm_way_id``, which every edge
   keeps), then
2. joins those way-level features back onto every requested edge (many edges -> one way), keeping each edge's own
   ``length_m`` and its position in ``RoadGraph.edges`` (``edge_index``), and
3. predicts the fuel rate ONCE per way and broadcasts it to the way's edges, then reuses ``scoring.score_segments``.

Splitting-invariance (why subdividing a road cannot change its totals)
----------------------------------------------------------------------
Every edge of a way gets identical speed and identical model features (they depend on the way, not on the edge's
length) and therefore the same fuel rate r (L/h) and effective speed v. Edge time is length_i / v and edge fuel is
r * length_i / v / 3600, both linear in length_i, so the sum over the edges equals the whole-way value computed from
sum(length_i) - up to floating-point rounding. The speed floor acts on speed, not length, so it preserves this too.

Zero speed
----------
A live reading of 0 km/h is kept as a real standstill. Travel time uses a floored speed (``scoring.MIN_SPEED_KMH``)
so time is finite; edges are flagged ``speed_floored`` and counted in the route totals (``n_speed_floored``), so a
stop-and-go route is visible rather than silently cheap or infinite. The fuel-rate model still sees the 0 km/h
features (fully stopped, idle-like consumption), so a floored edge costs idling fuel over a long finite time - a
deliberate, documented approximation, not a measurement.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.models import ved_inference
from src.routing import scoring as sc
from src.routing import segment_features as sf
from src.routing.road_graph import ConnectedPath, RoadGraph

LIVE_COLUMNS = ["current_speed_kmph", "free_flow_speed_kmph", "speed_ratio", "live_age_s"]


class EdgeScoringError(ValueError):
    """Edges cannot be converted into scoring inputs."""


def _edge_rows(graph: RoadGraph, edges) -> pd.Index:
    """Resolve ``edges`` (None = all, a ConnectedPath, or edge row positions) to validated row positions."""
    if edges is None:
        idx = np.arange(graph.n_edges)
    elif isinstance(edges, ConnectedPath):
        idx = np.asarray(edges.edge_index, dtype="int64")
    else:
        idx = np.asarray(list(edges), dtype="int64")
    if idx.size == 0:
        raise EdgeScoringError("no edges to score")
    if idx.min() < 0 or idx.max() >= graph.n_edges:
        raise EdgeScoringError(f"edge index out of range [0, {graph.n_edges - 1}]")
    return pd.Index(idx)


def _validated_live(edges: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the validated per-way live table from readings attached to the graph (no re-validation)."""
    if "live_available" not in edges.columns:
        return sf.usable_live_speeds(None)
    live = edges.loc[edges["live_available"].astype(bool), ["osm_way_id", *LIVE_COLUMNS]]
    if live.empty:
        return sf.usable_live_speeds(None)
    live = live.drop_duplicates("osm_way_id").set_index(live["osm_way_id"].drop_duplicates().astype("int64"))
    out = live[LIVE_COLUMNS].astype("float64")
    out.index.name = "osm_way_id"
    return out


def edge_feature_table(graph: RoadGraph, vehicle_profile: dict, departure, edges=None) -> pd.DataFrame:
    """One scoring-ready row per requested edge (order and repeats preserved).

    Columns: ``edge_index``, ``u``, ``v``, ``osm_way_id`` (original OSM id), the edge's own ``length_m``, plus all
    model features and the provenance columns of ``build_segment_features`` (``live_available``, ``speed_source``...).
    """
    rows = _edge_rows(graph, edges)
    e = graph.edges.iloc[rows].copy()
    e.insert(0, "edge_index", rows.to_numpy())
    ways = e.drop_duplicates("osm_way_id")[["osm_way_id", "highway", "maxspeed_kmh", "lanes"]].rename(
        columns={"maxspeed_kmh": "maxspeed"})
    wf = sf.build_segment_features(ways, vehicle_profile, departure, include_non_drivable=True,
                                   live_validated=_validated_live(graph.edges))
    if len(wf) != len(ways):                                    # build_segment_features never drops with the flag above
        raise EdgeScoringError("way feature table lost ways")
    wf = wf.drop(columns=["length_m", "highway", "lanes"])
    out = e[["edge_index", "u", "v", "osm_way_id", "highway", "lanes", "length_m"]].merge(
        wf, on="osm_way_id", how="left", validate="many_to_one")
    if out["speed_mean_kmh"].isna().any():
        raise EdgeScoringError("some edges received no way-level features")
    return out.reset_index(drop=True)


def score_edges(graph: RoadGraph, vehicle_profile: dict, departure, edges=None, preference: str = "balanced",
                predictor: Callable[[pd.DataFrame], np.ndarray] | None = None, model_path=None,
                on_invalid: str = "raise") -> sc.RouteScore:
    """Score edges (or a whole path) with the VED fuel model. ``edges``: None (all), ConnectedPath or edge positions.

    The fuel rate is predicted once per unique OSM way and shared by that way's edges; ``predictor`` takes a
    frame of way-level feature rows and returns L/h (default ``ved_inference.predict_rate``).
    """
    feats = edge_feature_table(graph, vehicle_profile, departure, edges)
    way_rows = feats.drop_duplicates("osm_way_id")
    pred = predictor if predictor is not None else (lambda df: ved_inference.predict_rate(df, model_path))
    rates = np.asarray(pred(way_rows), dtype="float64")
    if rates.shape != (len(way_rows),):
        raise EdgeScoringError(f"predictor returned shape {rates.shape}, expected ({len(way_rows)},)")
    rate_by_way = pd.Series(rates, index=way_rows["osm_way_id"].to_numpy())
    return sc.score_route(feats, preference, predictor=lambda df: rate_by_way.reindex(df["osm_way_id"]).to_numpy(),
                          on_invalid=on_invalid)


__all__ = ["EdgeScoringError", "edge_feature_table", "score_edges"]
