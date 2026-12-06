"""Turn-by-turn directions from a route's geometry and the road network around it.

A *step* starts with a manoeuvre (turn, keep, roundabout, ...) at a point of the route and covers the road up to the
next manoeuvre. A manoeuvre is only announced where the driver has something to decide: a junction with another way
to go, or a change of road name. Bends in a road are not turns.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LOOK_M = 22.0                 # distance used to measure the heading before / after a junction
STRAIGHT_DEG = 28.0
SLIGHT_DEG = 50.0
SHARP_DEG = 135.0
UTURN_DEG = 165.0
MINOR = {"service", "living_street"}
CARDINALS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]


@dataclass(frozen=True)
class Road:
    name: str = ""
    ref: str = ""
    highway: str = "residential"
    roundabout: bool = False

    @property
    def label(self) -> str:
        return self.name or self.ref


@dataclass(frozen=True)
class Branch:
    """A road that can be taken out of a junction: the next point along it, and what it is."""
    lon: float
    lat: float
    node: int
    road: Road


def name_key(name: str) -> str:
    """Spelling-insensitive road name: 'Dr. M H Road' and 'Doctor MH Road' are the same road."""
    words = name.lower().replace(".", " ").split()
    short = {"doctor": "dr", "road": "rd", "saint": "st", "street": "st", "mahatma": "m", "main": "mn"}
    return "".join(short.get(w, w) for w in words)


def bearing(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Compass bearing in degrees (0 = north, clockwise) for short distances."""
    dx = (lon2 - lon1) * math.cos(math.radians((lat1 + lat2) / 2))
    return math.degrees(math.atan2(dx, lat2 - lat1)) % 360


def turn_angle(before: float, after: float) -> float:
    """Signed change of heading in (-180, 180]; positive = to the right."""
    d = (after - before + 180) % 360 - 180
    return 180.0 if d == -180 else d


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _point_along(lon, lat, cum, i: int, offset_m: float) -> tuple[float, float]:
    """Position ``offset_m`` from vertex ``i`` along the route (negative = backwards), clamped to the ends."""
    s = min(max(cum[i] + offset_m, 0.0), cum[-1])
    return float(np.interp(s, cum, lon)), float(np.interp(s, cum, lat))


def _onto(road: Road, word: str = "onto") -> str:
    if road.label:
        return f" {word} {road.label}"
    if road.highway in MINOR:
        return f" {word} the service road"
    return ""


def _side(angle: float) -> str:
    return "right" if angle > 0 else "left"


def _modifier(angle: float) -> str:
    a = abs(angle)
    if a < STRAIGHT_DEG:
        return "straight"
    if a < SLIGHT_DEG:
        return f"slight-{_side(angle)}"
    if a < SHARP_DEG:
        return _side(angle)
    if a < UTURN_DEG:
        return f"sharp-{_side(angle)}"
    return "uturn"


def _turn_text(mod: str, road: Road, stay: bool) -> str:
    if mod == "uturn":
        return "Make a U-turn" + _onto(road, "to stay on" if stay else "onto")
    words = {"left": "Turn left", "right": "Turn right", "slight-left": "Turn slightly left",
             "slight-right": "Turn slightly right", "sharp-left": "Turn sharp left", "sharp-right": "Turn sharp right"}
    return words[mod] + _onto(road, "to stay on" if stay and road.label else "onto")


def classify(prev: Road, nxt: Road, angle: float, others: list[tuple[float, Road]]) -> tuple[str, str, str] | None:
    """(type, modifier, text) for passing a point, or None when nothing needs to be said.

    ``angle`` is the heading change along the route; ``others`` are (angle, road) for the other exits of the junction.
    """
    same = bool(prev.label) and name_key(prev.label) == name_key(nxt.label)
    renamed = bool(nxt.label) and not same
    mod = _modifier(angle)
    if not others:                                      # no choice: only name changes and real corners matter
        if abs(angle) >= 75 and not same:
            return "turn", mod, _turn_text(mod, nxt, False)
        return ("continue", "straight", f"Continue{_onto(nxt)}") if renamed else None

    rivals = [(a, r) for a, r in others if not (r.highway in MINOR and nxt.highway not in MINOR)]
    entering_ramp = nxt.highway.endswith("_link") and not prev.highway.endswith("_link")
    if abs(angle) < SLIGHT_DEG:
        fork = [a for a, _ in rivals if abs(turn_angle(angle, a)) < 50 and abs(a) < 60]
        if entering_ramp and fork:
            side = "left" if angle < min(fork, key=abs) else "right"
            return "ramp", f"slight-{side}", f"Take the ramp on the {side}{_onto(nxt, 'to')}"
        straighter = any(abs(a) + 10 < abs(angle) for a, _ in rivals)
        if fork and (straighter or not same):
            side = "left" if angle < min(fork, key=abs) else "right"
            return "keep", f"slight-{side}", f"Keep {side}{_onto(nxt, 'to stay on' if same else 'onto')}"
        if abs(angle) >= STRAIGHT_DEG and straighter:
            return "turn", mod, _turn_text(mod, nxt, same)
        return ("continue", "straight", f"Continue straight{_onto(nxt)}") if renamed else None
    if same and not any(abs(a) < abs(angle) for a, _ in rivals):
        return None                                     # the road itself bends past a side street
    return "turn", mod, _turn_text(mod, nxt, same)


def build_steps(lon, lat, roads: list[Road], nodes: list[int], branches, destination: tuple[float, float] | None = None,
                seg_time_s=None) -> list[dict]:
    """Directions for a route of ``len(roads)`` segments between ``len(roads) + 1`` points.

    ``branches(node)`` lists the roads leaving a junction. ``nodes`` are the junction ids of the route points.
    """
    lon, lat = np.asarray(lon, "float64"), np.asarray(lat, "float64")
    n = len(roads)
    if n == 0 or len(lon) != n + 1 or len(nodes) != n + 1:
        raise ValueError("a route needs n >= 1 roads and n + 1 points")
    dx = np.diff(lon) * 111_320 * np.cos(np.radians(lat[:-1]))
    dy = np.diff(lat) * 111_320
    seg = np.hypot(dx, dy)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    secs = np.asarray(seg_time_s, "float64") if seg_time_s is not None else seg / 8.0
    tcum = np.concatenate([[0.0], np.cumsum(secs)])

    heading = bearing(lon[0], lat[0], *_point_along(lon, lat, cum, 0, 40))
    cardinal = CARDINALS[int((heading + 22.5) // 45) % 8]
    steps = [{"i": 0, "type": "depart", "modifier": "straight", "angle": 0.0, "road": roads[0].label,
              "text": f"Head {cardinal}{_onto(roads[0], 'on')}"}]

    i = 1
    while i < n:
        prev, nxt = roads[i - 1], roads[i]
        if nxt.roundabout and not prev.roundabout:                       # ---- roundabout: one instruction
            j, exits = i, 0
            while j < n and roads[j].roundabout:
                j += 1
                if j < n and any(not b.road.roundabout for b in branches(nodes[j])):
                    exits += 1
            out = roads[j] if j < n else nxt
            if j < n:
                num = max(exits, 1)
                text = f"At the roundabout, take the {ordinal(num)} exit{_onto(out)}"
            else:
                num, text = 0, "Enter the roundabout"
            before = bearing(*_point_along(lon, lat, cum, i, -LOOK_M), lon[i], lat[i])
            after = bearing(lon[min(j, n)], lat[min(j, n)], *_point_along(lon, lat, cum, min(j, n), LOOK_M))
            steps.append({"i": i, "type": "roundabout", "modifier": _modifier(turn_angle(before, after)), "exit": num,
                          "angle": turn_angle(before, after), "road": out.label, "text": text})
            i = j + 1
            continue
        back = _point_along(lon, lat, cum, i, -LOOK_M)
        ahead = _point_along(lon, lat, cum, i, LOOK_M)
        before = bearing(back[0], back[1], lon[i], lat[i])
        angle = turn_angle(before, bearing(lon[i], lat[i], ahead[0], ahead[1]))
        others = [(turn_angle(before, bearing(lon[i], lat[i], b.lon, b.lat)), b.road)
                  for b in branches(nodes[i]) if b.node not in (nodes[i - 1], nodes[i + 1])]
        if others:                                      # judge the fork on the immediate geometry as the rivals are
            local = turn_angle(before, bearing(lon[i], lat[i], lon[i + 1], lat[i + 1]))
            angle = angle if abs(angle) > SLIGHT_DEG else (angle + local) / 2
        got = classify(prev, nxt, angle, others)
        if got:
            steps.append({"i": i, "type": got[0], "modifier": got[1], "angle": angle, "road": nxt.label, "text": got[2],
                          "before": before, "after": bearing(lon[i], lat[i], ahead[0], ahead[1])})
        i += 1

    steps = _simplify(steps, cum, roads)

    side = ""
    if destination is not None:
        gap = math.hypot((destination[0] - lon[-1]) * 111_320 * math.cos(math.radians(lat[-1])),
                         (destination[1] - lat[-1]) * 111_320)
        if gap > 12:
            last = bearing(*_point_along(lon, lat, cum, n, -LOOK_M), lon[-1], lat[-1])
            a = turn_angle(last, bearing(lon[-1], lat[-1], *destination))
            if 30 < abs(a) < 150:
                side = _side(a)
    steps.append({"i": n, "type": "arrive", "modifier": side or "straight", "angle": 0.0, "road": "",
                  "text": f"Your destination is on the {side}" if side else "You have arrived at your destination"})

    for k, s in enumerate(steps):
        end = steps[k + 1]["i"] if k + 1 < len(steps) else s["i"]
        s["distance_m"] = round(float(cum[end] - cum[s["i"]]), 1)
        s["duration_s"] = round(float(tcum[end] - tcum[s["i"]]), 1)
        s["start_m"] = round(float(cum[s["i"]]), 1)
        s["lon"], s["lat"] = round(float(lon[s["i"]]), 6), round(float(lat[s["i"]]), 6)
        for key in ("angle", "before", "after"):
            s.pop(key, None)
    return steps


def _simplify(steps: list[dict], cum: np.ndarray, roads: list[Road]) -> list[dict]:
    """Merge manoeuvres that a driver experiences as one, and drop noise."""
    out: list[dict] = []
    for s in steps:
        if out:
            p = out[-1]
            gap = cum[s["i"]] - cum[p["i"]]
            same_side = p["type"] == s["type"] == "turn" and p["modifier"] == s["modifier"] and p["modifier"] in ("left", "right")
            # two turns across a median that leave the driver heading back the way they came (not just a long curve)
            if same_side and gap < 45 and abs(turn_angle(p["before"], s["after"])) > 150:
                p.update(modifier="uturn", angle=180.0, road=s["road"],
                         text="Make a U-turn" + (f" onto {s['road']}" if s["road"] else ""))
                continue
            if s["type"] == "continue" and (name_key(s["road"]) == name_key(p["road"]) or gap < 30):
                continue
            if p["type"] == "continue" and gap < 60:
                out[-1] = s
                continue
            if s["type"] == "keep" and p["type"] == "keep" and s["text"] == p["text"] and gap < 150:
                continue
            if gap < 25 and p["type"] in ("keep", "ramp") and s["type"] in ("turn", "roundabout"):
                out[-1] = s                                          # the turn right after it is what matters
                continue
            if gap < 25 and p["type"] in ("turn", "roundabout") and s["type"] == "keep":
                p["road"] = s["road"]
                continue
        out.append(s)
    return out
