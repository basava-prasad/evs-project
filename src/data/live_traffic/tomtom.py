"""TomTom Traffic Flow (Flow Segment Data) client for EcoRoute AI.

Endpoint: https://api.tomtom.com/traffic/services/4/flowSegmentData/{style}/{zoom}/json?key=...&point=lat,lon
Returns, for the road segment nearest to a point: current speed, free-flow speed, current and free-flow
travel time (of that TomTom segment), a confidence value and a closure flag.

Security
- The key is read from the ``TOMTOM_API_KEY`` environment variable or from ``.env.local`` in the project
  root (never from code, never written to disk, never put into ``os.environ`` by this module).
- TomTom requires the key as a query parameter, so every message, exception, log line and report passes
  through :func:`redact` before it leaves this module.

Reliability
- Client-side throttle (``min_interval`` seconds between requests), bounded retries with exponential
  backoff for 429 / 5xx / network errors (``Retry-After`` honoured), a hard request budget, and typed errors:
  an invalid key (401/403) is raised immediately so a whole batch never hammers the API with a bad key.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping

from dotenv import dotenv_values

from src.utils.paths import PROJECT_ROOT

KEY_VAR = "TOMTOM_API_KEY"
ENV_FILE = PROJECT_ROOT / ".env.local"
BASE_URL = "https://api.tomtom.com/traffic/services/4/flowSegmentData"
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRY_AFTER_S = 60.0
LEVELS = ((0.10, "free_flow"), (0.30, "light"), (0.50, "moderate"), (0.75, "heavy"))  # upper bounds of congestion_index


# --------------------------------------------------------------------------- errors
class TomTomError(Exception):
    """Base class. Messages are always redacted."""


class TomTomConfigError(TomTomError):
    """No usable API key / bad configuration."""


class TomTomAuthError(TomTomError):
    """401/403: the key is invalid, expired, or not enabled for this API."""


class TomTomRateLimitError(TomTomError):
    """429 persisted after all retries."""


class TomTomRequestError(TomTomError):
    """400-class error for this one point (e.g. no road near the point); other points may still work."""


class TomTomServerError(TomTomError):
    """5xx / network failure persisted after all retries."""


class TomTomParseError(TomTomError):
    """200 response without the expected fields."""


class TomTomBudgetExceeded(TomTomError):
    """The per-run request cap was reached; nothing more was sent."""


# --------------------------------------------------------------------------- key handling
def load_api_key(env: Mapping[str, str] | None = None, env_file: Path | None = None) -> str | None:
    """Return the key from the environment, else from ``.env.local``; ``None`` when absent/blank."""
    import os

    env = os.environ if env is None else env
    value = (env.get(KEY_VAR) or "").strip()
    if not value:
        path = ENV_FILE if env_file is None else env_file
        if path.exists():
            value = (dotenv_values(path).get(KEY_VAR) or "").strip()
    value = value.strip("'\"")
    return value or None


def redact(text: object, key: str | None = None) -> str:
    """Remove the API key (and any ``key=...`` query value) from ``text``."""
    s = str(text)
    if key:
        s = s.replace(key, "***")
        s = s.replace(urllib.parse.quote(key, safe=""), "***")
    return re.sub(r"(?i)([?&;\s]key=)[^&\s'\"<>)]+", r"\1***", s)


# --------------------------------------------------------------------------- result model
@dataclass
class FlowSample:
    lat: float
    lon: float
    current_speed_kmph: float
    free_flow_speed_kmph: float
    current_travel_time_s: float
    free_flow_travel_time_s: float
    confidence: float | None
    road_closure: bool
    frc: str | None
    segment_points: int
    fetched_at: str
    congestion_index: float | None = field(default=None)   # 1 - current/free, clipped to 0..1 (0 = free flow)
    speed_ratio: float | None = field(default=None)        # current / free-flow speed
    delay_s: float | None = field(default=None)            # current - free-flow travel time of the TomTom segment
    congestion_level: str = "unknown"

    def __post_init__(self) -> None:
        if self.free_flow_speed_kmph and self.free_flow_speed_kmph > 0:
            self.speed_ratio = round(self.current_speed_kmph / self.free_flow_speed_kmph, 4)
            self.congestion_index = round(min(1.0, max(0.0, 1.0 - self.speed_ratio)), 4)
        self.delay_s = round(self.current_travel_time_s - self.free_flow_travel_time_s, 1)
        if self.road_closure:
            self.congestion_level = "closed"
        elif self.congestion_index is not None:
            self.congestion_level = next((name for bound, name in LEVELS if self.congestion_index < bound), "severe")


def parse_flow_response(payload: object, lat: float, lon: float, fetched_at: str | None = None) -> FlowSample:
    """Validate TomTom's JSON and turn it into a :class:`FlowSample`."""
    try:
        d = payload["flowSegmentData"]  # type: ignore[index]
        coords = (d.get("coordinates") or {}).get("coordinate") or []
        return FlowSample(
            lat=lat, lon=lon,
            current_speed_kmph=float(d["currentSpeed"]), free_flow_speed_kmph=float(d["freeFlowSpeed"]),
            current_travel_time_s=float(d["currentTravelTime"]), free_flow_travel_time_s=float(d["freeFlowTravelTime"]),
            confidence=None if d.get("confidence") is None else float(d["confidence"]),
            road_closure=bool(d.get("roadClosure", False)), frc=d.get("frc"), segment_points=len(coords),
            fetched_at=fetched_at or datetime.now(timezone.utc).isoformat(timespec="seconds"))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise TomTomParseError(f"unexpected Flow Segment Data response ({type(exc).__name__}: {exc})") from None


# --------------------------------------------------------------------------- transport
Transport = Callable[[str, float], "tuple[int, Mapping[str, str], bytes]"]


def _urllib_transport(url: str, timeout: float) -> tuple[int, Mapping[str, str], bytes]:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "EcoRoute-AI/0.1 (academic project)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https host
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers or {}), exc.read() or b""


class TomTomFlowClient:
    """Throttled, retrying Flow Segment Data client. ``transport``/``sleep``/``clock`` are injectable for tests."""

    def __init__(self, api_key: str | None, *, zoom: int = 10, style: str = "absolute", thickness: int = 10,
                 min_interval: float = 0.25, max_retries: int = 3, backoff_base: float = 1.0, timeout: float = 10.0,
                 max_requests: int | None = 40, transport: Transport | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        if not api_key:
            raise TomTomConfigError(f"{KEY_VAR} is not set. Add it to .env.local (see .env.example) or the environment.")
        self._key = api_key
        self.zoom, self.style, self.thickness = int(zoom), style, int(thickness)
        self.min_interval, self.max_retries, self.backoff_base, self.timeout = min_interval, max_retries, backoff_base, timeout
        self.max_requests = max_requests
        self.requests_sent = 0
        self._transport, self._sleep, self._clock = transport or _urllib_transport, sleep, clock
        self._last_sent: float | None = None

    def __repr__(self) -> str:  # never show the key
        return f"TomTomFlowClient(zoom={self.zoom}, style={self.style!r}, requests_sent={self.requests_sent})"

    # ------------------------------------------------------------------ internals
    def _url(self, lat: float, lon: float) -> str:
        q = urllib.parse.urlencode({"key": self._key, "point": f"{lat:.6f},{lon:.6f}", "unit": "kmph", "thickness": self.thickness})
        return f"{BASE_URL}/{self.style}/{self.zoom}/json?{q}"

    def _throttle(self) -> None:
        if self._last_sent is not None:
            wait = self.min_interval - (self._clock() - self._last_sent)
            if wait > 0:
                self._sleep(wait)

    def _retry_delay(self, attempt: int, headers: Mapping[str, str]) -> float:
        ra = next((v for k, v in headers.items() if k.lower() == "retry-after"), None)
        try:
            if ra is not None:
                return min(MAX_RETRY_AFTER_S, max(0.0, float(ra)))
        except ValueError:
            pass
        return min(MAX_RETRY_AFTER_S, self.backoff_base * (2 ** attempt))

    # ------------------------------------------------------------------ public
    def get_flow(self, lat: float, lon: float) -> FlowSample:
        """Fetch live flow data for the road segment nearest to (lat, lon). Raises a typed, redacted TomTomError."""
        url = self._url(lat, lon)
        last = "no attempt made"
        for attempt in range(self.max_retries + 1):
            if self.max_requests is not None and self.requests_sent >= self.max_requests:
                raise TomTomBudgetExceeded(f"request cap of {self.max_requests} reached; no further requests sent")
            self._throttle()
            self._last_sent = self._clock()
            self.requests_sent += 1
            try:
                status, headers, body = self._transport(url, self.timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                status, headers, body = 0, {}, b""
                last = f"network error ({type(exc).__name__}: {redact(exc, self._key)})"
            else:
                last = f"HTTP {status}"
            if status == 200:
                try:
                    return parse_flow_response(json.loads(body.decode("utf-8")), lat, lon)
                except json.JSONDecodeError:
                    raise TomTomParseError("HTTP 200 but the body was not valid JSON") from None
            if status in (401, 403):
                raise TomTomAuthError(f"HTTP {status}: the API key was rejected (invalid, expired, or Traffic Flow not enabled for it)")
            if status in (400, 404, 405, 596):
                raise TomTomRequestError(f"HTTP {status} for this point: {redact(body[:200].decode('utf-8', 'replace'), self._key)}")
            if status == 0 or status in RETRY_STATUS:
                if attempt < self.max_retries:
                    self._sleep(self._retry_delay(attempt, headers))
                    continue
                if status == 429:
                    raise TomTomRateLimitError(f"HTTP 429 persisted after {self.max_retries} retries; wait before running again or lower the request rate")
                raise TomTomServerError(f"{last} persisted after {self.max_retries} retries")
            raise TomTomRequestError(f"unexpected HTTP {status}")
        raise TomTomServerError(last)  # pragma: no cover
