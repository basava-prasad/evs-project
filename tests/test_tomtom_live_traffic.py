"""TomTom live-traffic integration tests.

Everything here is offline: HTTP is replaced by a fake transport, time by a fake clock, and no real key is used.
The one live test is opt-in (needs TOMTOM_API_KEY *and* ECOROUTE_RUN_LIVE=1) and is skipped otherwise, so the
normal suite never calls the API or needs a key.
"""
import json
import os
import urllib.error

import pandas as pd
import pytest
from shapely.geometry import LineString

from scripts.tomtom_traffic import run
from src.data.live_traffic.sample_points import select_points
from src.data.live_traffic.tomtom import (FlowSample, TomTomAuthError, TomTomBudgetExceeded, TomTomConfigError,
                                          TomTomFlowClient, TomTomParseError, TomTomRateLimitError, TomTomRequestError,
                                          TomTomServerError, load_api_key, parse_flow_response, redact)

FAKE_KEY = "FAKEKEY-abc123XYZ-not-a-real-key"


def flow_json(cur=30.0, free=60.0, cur_t=120.0, free_t=60.0, closed=False, conf=0.9):
    return json.dumps({"flowSegmentData": {"frc": "FRC2", "currentSpeed": cur, "freeFlowSpeed": free, "currentTravelTime": cur_t,
                                           "freeFlowTravelTime": free_t, "confidence": conf, "roadClosure": closed,
                                           "coordinates": {"coordinate": [{"latitude": 12.9, "longitude": 77.6}] * 3}}}).encode()


class FakeTransport:
    """Plays back a list of (status, headers, body) or exceptions; records every URL requested."""

    def __init__(self, script):
        self.script, self.urls = list(script), []

    def __call__(self, url, timeout):
        self.urls.append(url)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item


def client(script, **kw):
    sleeps = []
    t = FakeTransport(script)
    c = TomTomFlowClient(FAKE_KEY, transport=t, sleep=sleeps.append, clock=lambda: 1000.0 + len(sleeps), **kw)
    return c, t, sleeps


OK = (200, {}, flow_json())


# ---------------------------------------------------------------- parsing and derived metrics
def test_parse_and_congestion_metrics():
    s = parse_flow_response(json.loads(flow_json(cur=30, free=60, cur_t=120, free_t=60)), 12.9, 77.6)
    assert (s.current_speed_kmph, s.free_flow_speed_kmph) == (30.0, 60.0)
    assert (s.current_travel_time_s, s.free_flow_travel_time_s, s.delay_s) == (120.0, 60.0, 60.0)
    assert s.speed_ratio == 0.5 and s.congestion_index == 0.5 and s.congestion_level == "heavy"
    assert s.confidence == 0.9 and s.segment_points == 3 and s.frc == "FRC2"


@pytest.mark.parametrize("cur,free,level", [(60, 60, "free_flow"), (58, 60, "free_flow"), (50, 60, "light"), (35, 60, "moderate"),
                                           (20, 60, "heavy"), (5, 60, "severe"), (70, 60, "free_flow")])
def test_congestion_levels(cur, free, level):
    s = parse_flow_response(json.loads(flow_json(cur=cur, free=free)), 0, 0)
    assert s.congestion_level == level and 0.0 <= s.congestion_index <= 1.0


def test_closure_and_bad_payloads():
    assert parse_flow_response(json.loads(flow_json(closed=True)), 0, 0).congestion_level == "closed"
    for bad in ({}, {"flowSegmentData": {}}, {"flowSegmentData": {"currentSpeed": "x"}}, None, []):
        with pytest.raises(TomTomParseError):
            parse_flow_response(bad, 0, 0)
    c, _, _ = client([(200, {}, b"not json")])
    with pytest.raises(TomTomParseError):
        c.get_flow(12.9, 77.6)


# ---------------------------------------------------------------- request shape, throttle, budget
def test_request_url_and_throttle():
    c, t, sleeps = client([OK], min_interval=0.5)
    c.get_flow(12.9716, 77.5946)
    c.get_flow(12.98, 77.60)
    assert t.urls[0].startswith("https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json?")
    assert "point=12.971600%2C77.594600" in t.urls[0] and "unit=kmph" in t.urls[0] and f"key={FAKE_KEY}" in t.urls[0]
    assert sleeps and sleeps[0] == pytest.approx(0.5)   # second call waited for the minimum interval
    assert c.requests_sent == 2


def test_request_budget_is_a_hard_cap():
    c, t, _ = client([OK], max_requests=2, min_interval=0)
    c.get_flow(1, 1); c.get_flow(1, 1)
    with pytest.raises(TomTomBudgetExceeded):
        c.get_flow(1, 1)
    assert len(t.urls) == 2


# ---------------------------------------------------------------- errors and rate limits
def test_rate_limit_retries_then_succeeds_honouring_retry_after():
    c, t, sleeps = client([(429, {"Retry-After": "3"}, b""), (429, {}, b""), OK], min_interval=0)
    s = c.get_flow(12.9, 77.6)
    assert isinstance(s, FlowSample) and c.requests_sent == 3
    assert 3.0 in sleeps and 2.0 in sleeps          # Retry-After=3, then exponential backoff 1*2^1


def test_rate_limit_persisting_raises_after_retries():
    c, t, _ = client([(429, {}, b"")], max_retries=2, min_interval=0)
    with pytest.raises(TomTomRateLimitError):
        c.get_flow(12.9, 77.6)
    assert c.requests_sent == 3                      # 1 try + 2 retries, then stop


def test_server_and_network_errors_retry_then_raise():
    c, _, _ = client([(503, {}, b"")], max_retries=1, min_interval=0)
    with pytest.raises(TomTomServerError):
        c.get_flow(1, 1)
    c2, _, _ = client([urllib.error.URLError("boom")], max_retries=1, min_interval=0)
    with pytest.raises(TomTomServerError):
        c2.get_flow(1, 1)
    c3, _, _ = client([TimeoutError("slow"), OK], min_interval=0)
    assert isinstance(c3.get_flow(1, 1), FlowSample)  # one timeout, then success


@pytest.mark.parametrize("status", [401, 403])
def test_auth_error_is_immediate_and_not_retried(status):
    c, t, _ = client([(status, {}, b"forbidden")], min_interval=0)
    with pytest.raises(TomTomAuthError):
        c.get_flow(1, 1)
    assert len(t.urls) == 1


def test_bad_point_is_a_request_error_without_retry():
    c, t, _ = client([(400, {}, b"point is invalid")], min_interval=0)
    with pytest.raises(TomTomRequestError):
        c.get_flow(1, 1)
    assert len(t.urls) == 1


# ---------------------------------------------------------------- the key never leaks
def test_key_never_appears_in_errors_repr_or_batch_output(capsys):
    echoing = (400, {}, f"bad request: https://api.tomtom.com/x?key={FAKE_KEY}&point=1,1".encode())
    c, _, _ = client([echoing], min_interval=0)
    with pytest.raises(TomTomRequestError) as e:
        c.get_flow(1, 1)
    assert FAKE_KEY not in str(e.value) and "key=***" in str(e.value)
    assert FAKE_KEY not in repr(c) and FAKE_KEY not in str(vars(e.value).get("args", ""))
    net, _, _ = client([urllib.error.URLError(f"https://api.tomtom.com/x?key={FAKE_KEY}")], max_retries=0, min_interval=0)
    with pytest.raises(TomTomServerError) as e2:
        net.get_flow(1, 1)
    assert FAKE_KEY not in str(e2.value)

    pts = pd.DataFrame({"location": ["A", "B"], "lat": [12.9, 12.95], "lon": [77.6, 77.65]})
    c2, _, _ = client([(403, {}, f"key={FAKE_KEY}".encode())], min_interval=0)
    df, code = run(pts, c2, FAKE_KEY)
    out = capsys.readouterr().out + df.to_csv()
    assert code == 2 and len(df) == 1 and FAKE_KEY not in out      # stopped after the first auth failure


def test_redact_helper():
    assert redact(f"GET /x?a=1&key={FAKE_KEY}&b=2", FAKE_KEY) == "GET /x?a=1&key=***&b=2"
    assert FAKE_KEY not in redact(f"token {FAKE_KEY}", FAKE_KEY)


def test_key_loading_precedence_and_missing(tmp_path):
    envfile = tmp_path / ".env.local"
    envfile.write_text("TOMTOM_API_KEY='from-file'\n", encoding="utf-8")
    assert load_api_key(env={}, env_file=envfile) == "from-file"
    assert load_api_key(env={"TOMTOM_API_KEY": "from-env"}, env_file=envfile) == "from-env"   # environment wins
    assert load_api_key(env={"TOMTOM_API_KEY": "  "}, env_file=tmp_path / "missing") is None
    with pytest.raises(TomTomConfigError):
        TomTomFlowClient(None)


# ---------------------------------------------------------------- batch behaviour on 15 segments
def test_batch_of_15_segments_with_mixed_outcomes():
    pts = pd.DataFrame({"location": [f"road{i}" for i in range(15)], "lat": [12.9 + i / 1000 for i in range(15)], "lon": [77.6] * 15})
    script = [OK] * 5 + [(400, {}, b"no road near point")] + [OK] * 9
    c, t, _ = client(script, min_interval=0)
    df, code = run(pts, c, FAKE_KEY, log=lambda *_: None)
    assert len(df) == 15 and (df.status == "ok").sum() == 14 and code == 1
    assert df.loc[5, "status"] == "TomTomRequestError" and c.requests_sent == 15
    ok = df[df.status == "ok"]
    assert ok.current_speed_kmph.notna().all() and ok.congestion_level.eq("heavy").all()


# ---------------------------------------------------------------- query-point selection (no files)
def test_select_points_roads_junctions_and_skips_locality():
    ways = {1: {"id": 1, "highway": "primary", "name": "Main Rd", "geom": LineString([(77.600, 12.900), (77.603, 12.900)])},
            2: {"id": 2, "highway": "primary", "name": "Short", "geom": LineString([(77.700, 12.900), (77.7001, 12.900)])}}
    near = [{"id": 9, "highway": "secondary", "name": "Cross St", "geom": LineString([(77.5, 12.8), (77.5003, 12.8)])},
            {"id": 8, "highway": "footway", "name": "Path", "geom": LineString([(77.5, 12.8), (77.5003, 12.8)])}]
    nodes = pd.DataFrame([{"id": 100, "kind": "node", "name": "Areaville", "all_names": ["Areaville"], "place": "suburb", "lon": 77.601, "lat": 12.9, "highway": ""},
                          {"id": 101, "kind": "node", "name": "Junc", "all_names": ["Junc"], "place": "", "lon": 77.50015, "lat": 12.8001, "highway": "bus_stop"},
                          {"id": 102, "kind": "node", "name": "Loc", "all_names": ["Loc"], "place": "quarter", "lon": 77.4, "lat": 12.7, "highway": ""}])

    def row(road, typ, ids, basis="exact_name", status="MATCHED"):
        return dict(traffic_road_name=road, traffic_area="Areaville", osm_feature_type=typ, match_basis=basis, osm_ids=ids, match_status=status)
    mp = pd.DataFrame([row("Main Road", "way", "1;2"), row("Some Junction", "node", "101"), row("Some Locality", "node", "102")])
    out = select_points(mp, nodes, ways, near)
    assert list(out.location) == ["Main Road", "Some Junction"]                   # locality skipped
    assert out.loc[0, "osm_way_id"] == 1 and out.loc[0, "lat"] == pytest.approx(12.9) and 77.600 <= out.loc[0, "lon"] <= 77.603
    assert out.loc[1, "osm_way_id"] == 9 and out.loc[1, "highway"] == "secondary"  # footway ignored
    assert len(select_points(mp, nodes, ways, near, max_points=1)) == 1


# ---------------------------------------------------------------- opt-in live test (10-20 real segments)
@pytest.mark.skipif(not (os.getenv("ECOROUTE_RUN_LIVE") == "1" and load_api_key()), reason="live test: set ECOROUTE_RUN_LIVE=1 and provide TOMTOM_API_KEY")
def test_live_15_segments():
    from src.data.live_traffic.sample_points import load_points
    pts = load_points(max_points=15)
    assert 10 <= len(pts) <= 20
    key = load_api_key()
    df, code = run(pts, TomTomFlowClient(key, max_requests=40), key, log=lambda *_: None)
    assert code != 2, "API key rejected"
    ok = df[df.status == "ok"]
    assert len(ok) >= 10
    assert (ok.free_flow_speed_kmph > 0).all() and ok.congestion_index.between(0, 1).all()
    assert key not in df.to_csv()
