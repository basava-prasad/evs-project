"""Sustainability score (0-100) of a route, with a breakdown the app shows to the user.

The score adds five parts. Each part turns one route estimate into points with a straight line between a
"best" benchmark (all points) and a "worst" benchmark (no points):

=====================  ======  ===========================================  ==========  ===========
Part                   Points  Measured as                                  All points  No points
=====================  ======  ===========================================  ==========  ===========
Carbon intensity          40   tailpipe CO2 per km (g/km)                   <= 120      >= 500
Fuel vs best route        20   extra fuel over the thriftiest route shown   0 %         >= 20 %
Clean-air exposure        15   CHETNA-Road CO2 emission density (0-100)     0           100
Traffic flow              15   length-weighted speed / free-flow speed      >= 100 %    <= 30 %
Stop-and-go               10   traffic signals per km                       0           >= 3 / km
=====================  ======  ===========================================  ==========  ===========

Benchmarks are this project's assumptions, not an official standard. 120 g/km is close to India's corporate
average fuel-efficiency target for new cars (about 113 g/km); 500 g/km is a large petrol SUV in heavy city traffic.
The score compares routes and vehicles; it is not a measured emission figure.
"""
from __future__ import annotations

from dataclasses import dataclass

GRADES = ((80, "A", "Excellent"), (65, "B", "Good"), (50, "C", "Fair"), (35, "D", "Poor"), (0, "E", "Very poor"))


@dataclass(frozen=True)
class Part:
    key: str
    label: str
    points: float          # maximum points
    best: float            # value earning all points
    worst: float           # value earning none
    unit: str
    how: str


PARTS = (
    Part("carbon", "Carbon intensity", 40, 120.0, 500.0, "g CO₂/km",
         "Tailpipe CO₂ per kilometre: fuel (VED model) × 2,348 g CO₂ per litre of petrol ÷ distance. "
         "All points at 120 g/km or less, none at 500 g/km or more."),
    Part("fuel", "Fuel vs best route", 20, 0.0, 20.0, "% extra fuel",
         "Extra fuel compared with the thriftiest of the routes shown for this trip. "
         "All points for the thriftiest route, none at 20 % more."),
    Part("exposure", "Clean-air exposure", 15, 0.0, 100.0, "/100",
         "Time-weighted CO₂ emission density of the areas passed (CHETNA-Road 2021 grid for that month and "
         "weekday; 0 = no emissions, 100 = the busiest 5 % of Bengaluru's cells). Lower is better."),
    Part("flow", "Traffic flow", 15, 100.0, 30.0, "% of free-flow speed",
         "Average speed as a share of free-flow speed, weighted by road length (traffic model / live TomTom). "
         "Congested, slow driving burns more fuel per km. All points at free flow, none at 30 % or below."),
    Part("signals", "Stop-and-go", 10, 0.0, 3.0, "signals/km",
         "Traffic signals per kilometre: every stop means idling and re-accelerating. "
         "All points with no signals, none at 3 or more per km."),
)


def _points(part: Part, value: float) -> float:
    share = (part.worst - value) / (part.worst - part.best)
    return part.points * min(1.0, max(0.0, share))


def grade(score: float) -> tuple[str, str]:
    return next((g, word) for limit, g, word in GRADES if score >= limit)


def route_values(route: dict, best_fuel_l: float) -> dict[str, float]:
    """The five measured values from a route summary (as returned by CityRouter.plan)."""
    km = max(route["distance_m"] / 1000.0, 1e-6)
    return {
        "carbon": route["co2_kg"] * 1000.0 / km,
        "fuel": (route["fuel_l"] / best_fuel_l - 1.0) * 100.0 if best_fuel_l > 0 else 0.0,
        "exposure": float(route["exposure"]),
        "flow": float(route.get("speed_ratio", 1.0)) * 100.0,
        "signals": route["signals"] / km,
    }


def score_route(route: dict, best_fuel_l: float) -> dict:
    """Score and breakdown for one route. ``best_fuel_l``: lowest fuel among the routes shown."""
    values = route_values(route, best_fuel_l)
    parts = []
    for p in PARTS:
        v = values[p.key]
        pts = _points(p, v)
        parts.append({"key": p.key, "label": p.label, "value": round(v, 1), "unit": p.unit,
                      "points": round(pts, 1), "max": p.points, "best": p.best, "worst": p.worst, "how": p.how})
    total = round(sum(x["points"] for x in parts))
    g, word = grade(total)
    return {"score": int(total), "grade": g, "label": word, "parts": parts}


def score_routes(routes: list[dict]) -> None:
    """Adds ``sustainability`` to every route in place."""
    if not routes:
        return
    best = min(r["fuel_l"] for r in routes)
    for r in routes:
        r["sustainability"] = score_route(r, best)


METHOD = {
    "summary": "A 0-100 score from five parts. Each part gives points on a straight line between a best and a worst "
               "benchmark; the parts are added up. Grades: A 80+, B 65+, C 50+, D 35+, E below 35.",
    "parts": [{"key": p.key, "label": p.label, "max": p.points, "best": p.best, "worst": p.worst, "unit": p.unit,
               "how": p.how} for p in PARTS],
    "caveat": "Benchmarks are project assumptions, not an official standard. Fuel and CO₂ are model estimates.",
}
