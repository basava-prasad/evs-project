"""Check on the real map that every trip gets three different routes with usable turn-by-turn directions.

    python main.py verify-routes                  # named trips + 40 random trips -> docs/ml/ROUTE_TEST_RESULTS.md
    python main.py verify-routes --random 200     # a longer stress test

A trip FAILS if it returns fewer than three routes, if any two routes share more than 97 % of their length, if a
route is not continuous from start to destination, if directions do not add up to the route length, or if
"Fastest" is not the quickest. Exit code 1 when any trip fails.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from src.routing.city_router import VEHICLES, CityRouter, RouteError  # noqa: E402
from src.routing.road_graph import haversine_m  # noqa: E402
from src.utils.paths import DOCS_DIR  # noqa: E402

REPORT = DOCS_DIR / "ml" / "ROUTE_TEST_RESULTS.md"
PLACES = {  # lat, lon
    "Majestic": (12.9766, 77.5713), "Electronic City": (12.8452, 77.6602), "Indiranagar": (12.9755, 77.6410),
    "Whitefield": (12.9698, 77.7500), "Koramangala": (12.9352, 77.6245), "Hebbal": (13.0358, 77.5970),
    "Jayanagar": (12.9308, 77.5838), "MG Road": (12.9756, 77.6067), "Yeshwanthpur": (13.0231, 77.5500),
    "Banashankari": (12.9255, 77.5468), "Marathahalli": (12.9569, 77.7011), "Yelahanka": (13.1007, 77.5963),
}
TRIPS = [("Majestic", "Electronic City"), ("Indiranagar", "Whitefield"), ("Koramangala", "Hebbal"),
         ("Jayanagar", "MG Road"), ("MG Road", "Indiranagar"), ("Yeshwanthpur", "Marathahalli"),
         ("Banashankari", "Koramangala"), ("Yelahanka", "Majestic"), ("Electronic City", "Whitefield"),
         ("Hebbal", "Jayanagar")]


def check(res: dict) -> tuple[list[str], float]:
    """(problems, largest share of length two shown routes have in common)."""
    routes, problems = res["routes"], []
    if len(routes) < 3:
        problems.append(f"only {len(routes)} route(s)")

    def segments(r):
        c = r["coords"]
        return {(tuple(a), tuple(b)): float(haversine_m(a[0], a[1], b[0], b[1])) for a, b in zip(c, c[1:])}

    segs = [segments(r) for r in routes]
    worst = 0.0
    for i, j in combinations(range(len(routes)), 2):
        common = segs[i].keys() & segs[j].keys()
        share = sum(segs[i][k] for k in common) / max(sum(segs[i].values()), 1)
        worst = max(worst, share)
        if share > 0.97 or routes[i]["coords"] == routes[j]["coords"]:
            problems.append(f"{routes[i]['id']} and {routes[j]['id']} are the same path")
    for r in routes:
        c, steps = r["coords"], r["steps"]
        jumps = [float(haversine_m(a[0], a[1], b[0], b[1])) for a, b in zip(c, c[1:])]
        if abs(sum(jumps) - r["distance_m"]) > 0.01 * r["distance_m"] + 20:
            problems.append(f"{r['id']}: geometry does not match distance")
        if steps[0]["type"] != "depart" or steps[-1]["type"] != "arrive":
            problems.append(f"{r['id']}: directions incomplete")
        if abs(sum(s["distance_m"] for s in steps) - r["distance_m"]) > 0.01 * r["distance_m"] + 20:
            problems.append(f"{r['id']}: step distances do not add up")
        if r["duration_s"] < routes[0]["duration_s"] - 0.5:
            problems.append(f"{r['id']} is quicker than 'Fastest'")
    return problems, worst


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="main.py verify-routes", description=__doc__.split("\n\n")[0])
    ap.add_argument("--random", type=int, default=40, help="number of random trips (default 40)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--departure", default="2026-11-30 18:00")
    a = ap.parse_args(argv)
    try:
        router = CityRouter()
    except RouteError as e:
        print(f"error: {e}")
        return 2
    rng = np.random.default_rng(a.seed)
    trips = [(f"{x} → {y}", PLACES[x], PLACES[y], VEHICLES[k % 3].key) for k, (x, y) in enumerate(TRIPS)]
    names = list(PLACES)
    while len(trips) < len(TRIPS) + a.random:
        # random points scattered up to ~2.5 km around two different areas
        x, y = rng.choice(len(names), 2, replace=False)
        p = tuple(np.array(PLACES[names[x]]) + rng.uniform(-0.022, 0.022, 2))
        q = tuple(np.array(PLACES[names[y]]) + rng.uniform(-0.022, 0.022, 2))
        try:                                       # redraw points that fall away from any road (lakes, campuses)
            router.snap(p[1], p[0]), router.snap(q[1], q[0])
        except RouteError:
            continue
        trips.append((f"random {len(trips) - len(TRIPS) + 1} ({names[x]} → {names[y]})", p, q,
                      VEHICLES[len(trips) % 3].key))

    rows, failed, times, overlaps, detail, eco_savings = [], [], [], [], [], []
    for n, (name, p, q, vehicle) in enumerate(trips):
        t = time.time()
        try:
            res = router.plan((p[1], p[0]), (q[1], q[0]), vehicle, a.departure)
        except RouteError as e:
            failed.append((name, str(e)))
            print(f"FAIL {name}: {e}")
            continue
        times.append(time.time() - t)
        problems, worst = check(res)
        by_id = {r["id"]: r for r in res["routes"]}
        if "eco" in by_id:
            eco_savings.append((by_id["eco"]["fuel_l"] / by_id["fastest"]["fuel_l"] - 1) * 100)
        overlaps.append(worst)
        if problems:
            failed.append((name, "; ".join(problems)))
        print(f"{'FAIL' if problems else 'ok  '} {name:<52} {times[-1]:4.1f} s  max overlap {worst:5.1%}"
              + (f"  {'; '.join(problems)}" if problems else ""), flush=True)
        if n < len(TRIPS):
            for r in res["routes"]:
                rows.append(f"| {name} ({vehicle}) | {r['id']} | {r['distance_m'] / 1000:.2f} | "
                            f"{r['duration_s'] / 60:.1f} | {r['fuel_l']:.3f} | {r['co2_kg']:.3f} | {r['signals']} | "
                            f"{r['shared_with_fastest']:.0%} | {r['via']} |")
            if n == 0:
                detail = [f"{k + 1}. {s['text']} ({s['distance_m']:.0f} m)" for k, s in enumerate(res["routes"][0]["steps"])]

    ok = len(trips) - len(failed)
    saving = sum(1 for s in eco_savings if s < -0.05)
    summary = [f"**{ok} of {len(trips)} trips passed** ({len(TRIPS)} named, {a.random} random; departure {a.departure}).",
               "", f"- Planning time: median {np.median(times):.1f} s, slowest {np.max(times):.1f} s",
               f"- Largest overlap between two routes of a trip: median {np.median(overlaps):.0%}, "
               f"90th percentile {np.percentile(overlaps, 90):.0%}, maximum {np.max(overlaps):.0%}",
               f"- Eco route burns less fuel than Fastest on {saving} of {len(eco_savings)} trips (best saving "
               f"{-min(eco_savings):.1f}%). On the others no clearly different route found by the "
               "planner saves fuel over the fastest, and the app says so."] if times else [
               "No trip could be planned."]
    L = ["# Route test results", "", f"Generated {datetime.now():%Y-%m-%d %H:%M} by `python main.py verify-routes`.", "",
         *summary, "", "## Named trips", "",
         "| Trip | Route | km | min | fuel L | CO2 kg | signals | shared with fastest | via |", "|" + "---|" * 9, *rows, ""]
    if failed:
        L += ["## Failed trips", "", *[f"- {n}: {why}" for n, why in failed], ""]
    if detail:
        L += [f"## Sample directions: {trips[0][0]}, fastest route", "", *detail, ""]
    L += ["Times, fuel and CO2 are estimates from the project's models, not measurements.", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(summary) + f"\nReport: {REPORT}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
