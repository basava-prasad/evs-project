"""The same trip by other means of transport, and what an amount of CO2 means in everyday terms.

The car's CO2 comes from the route planner (VED fuel model on the predicted traffic). Every other mode uses an
average emission factor per passenger-km and an average door-to-door speed. These are rough, published-average
assumptions, listed here with their sources so they can be checked and changed in one place. Tailpipe (and, for
the metro, power-station) CO2 only: vehicle manufacture and fuel production are not counted.
"""
from __future__ import annotations

import math

INDIA_GRID_KG_PER_KWH = 0.716    # CEA CO2 Baseline Database for the Indian power sector, v19 (FY 2022-23), approx.
METRO_REACH_M = 1500.0           # a metro station must be this close to both ends to offer the metro
WALK_KMH = 4.5

# kg_per_km is per passenger-km. speed_kmh is the average moving speed; fixed_min is waiting / walking to the stop.
MODES = [
    {"key": "metro", "label": "Namma Metro", "kg_per_km": 0.035 * INDIA_GRID_KG_PER_KWH, "speed_kmh": 34.0,
     "fixed_min": 6.0, "detour": 1.2,
     "source": "0.035 kWh per passenger-km (assumed typical for Indian metros) × 0.716 kg CO₂/kWh (CEA grid factor)"},
    {"key": "bus", "label": "BMTC bus", "kg_per_km": 0.78 / 40, "speed_kmh": 15.0, "fixed_min": 12.0, "detour": 1.1,
     "source": "≈0.78 kg CO₂ per bus-km for a diesel city bus (India GHG Program, 2015) shared by ~40 passengers; "
               "average BMTC speed ≈15 km/h plus waiting"},
    {"key": "two_wheeler", "label": "Two-wheeler (petrol)", "kg_per_km": 0.035, "speed_kmh": None, "fixed_min": 0.0,
     "detour": 1.0, "speed_factor": 1.1,
     "source": "≈0.03–0.04 kg CO₂/km for 100–150 cc motorcycles and scooters (India GHG Program, 2015); "
               "assumed 10 % quicker than a car in traffic"},
    {"key": "auto", "label": "Auto-rickshaw (CNG)", "kg_per_km": 0.107, "speed_kmh": None, "fixed_min": 3.0,
     "detour": 1.0, "speed_factor": 1.0,
     "source": "≈0.107 kg CO₂/km for a CNG three-wheeler (India GHG Program, 2015), one passenger"},
    {"key": "cycle", "label": "Bicycle", "kg_per_km": 0.0, "speed_kmh": 13.0, "fixed_min": 0.0, "detour": 1.0,
     "source": "No tailpipe emissions; average city cycling speed ≈13 km/h"},
    {"key": "walk", "label": "Walking", "kg_per_km": 0.0, "speed_kmh": WALK_KMH, "fixed_min": 0.0, "detour": 1.0,
     "source": "No emissions; walking speed ≈4.5 km/h"},
]
COMFORT_KM = {"walk": 3.0, "cycle": 12.0}        # longer than this is marked as a long trip for that mode

# everyday equivalents
TREE_KG_PER_YEAR = 21.0          # CO2 a mature tree absorbs in a year (commonly cited average, ≈21 kg)
PHONE_CHARGE_KWH = 0.0124        # one smartphone charge (US EPA greenhouse-gas equivalencies)
LED_BULB_KW = 0.009              # a 9 W LED bulb
WORK_DAYS = 250                  # commuting days in a year
EQUIVALENT_SOURCES = [
    "Tree: a mature tree absorbs about 21 kg CO₂ a year (commonly cited average; real trees vary widely).",
    "Phone charge: 0.0124 kWh (US EPA equivalencies) × 0.716 kg CO₂/kWh (Indian grid, CEA).",
    "LED bulb: a 9 W bulb on the Indian grid (0.716 kg CO₂/kWh).",
    "Yearly commute: the trip there and back on 250 working days.",
]


def compare_modes(distance_m: float, car_duration_s: float, car_co2_kg: float, car_label: str,
                  metro: dict | None = None) -> dict:
    """CO2 and rough door-to-door time of the trip by each mode, car first."""
    km = distance_m / 1000.0
    rows = [{"key": "car", "label": car_label, "co2_kg": round(car_co2_kg, 3), "minutes": round(car_duration_s / 60),
             "per": "per car (divide by the people in it)", "note": "", "available": True,
             "source": "This app's route estimate (VED fuel model on predicted traffic)"}]
    for m in MODES:
        trip_km = km * m["detour"]
        note, available = "", True
        if m["key"] == "metro":
            if not metro or not metro.get("available"):
                near = metro and metro.get("from") and metro.get("to")
                note = (f"No metro station within {METRO_REACH_M / 1000:.1f} km of both ends"
                        + (f" (nearest: {metro['from']['name']}, {metro['from']['distance_m'] / 1000:.1f} km; "
                           f"{metro['to']['name']}, {metro['to']['distance_m'] / 1000:.1f} km)" if near else ""))
                available = False
            walk_km = ((metro or {}).get("from") or {}).get("distance_m", 0) / 1000 + \
                ((metro or {}).get("to") or {}).get("distance_m", 0) / 1000
            if metro and metro.get("ride_straight_m"):
                trip_km = metro["ride_straight_m"] / 1000 * m["detour"]
            minutes = trip_km / m["speed_kmh"] * 60 + m["fixed_min"] + walk_km / WALK_KMH * 60
            if available:
                note = f"Walk to {metro['from']['name']}, ride to {metro['to']['name']}"
        elif m["speed_kmh"] is None:
            minutes = car_duration_s / 60 / m["speed_factor"] + m["fixed_min"]
        else:
            minutes = trip_km / m["speed_kmh"] * 60 + m["fixed_min"]
        if m["key"] in COMFORT_KM and km > COMFORT_KM[m["key"]]:
            note = f"Long for {m['label'].lower()} ({km:.1f} km)"
        rows.append({"key": m["key"], "label": m["label"], "co2_kg": round(m["kg_per_km"] * trip_km, 3),
                     "minutes": round(minutes), "per": "per person", "note": note, "available": available,
                     "source": m["source"]})
    return {"distance_km": round(km, 2), "modes": rows,
            "caveat": "Car CO₂ is this app's estimate; the other modes use published averages and rough "
                      "door-to-door speeds. Tailpipe and power-station CO₂ only."}


def equivalents(co2_kg: float) -> dict:
    """Everyday comparisons for ``co2_kg`` of CO2 from one one-way trip."""
    per_day_tree = TREE_KG_PER_YEAR / 365.0
    year_kg = co2_kg * 2 * WORK_DAYS
    return {
        "tree_days": round(co2_kg / per_day_tree, 1),
        "phone_charges": int(round(co2_kg / (PHONE_CHARGE_KWH * INDIA_GRID_KG_PER_KWH))),
        "led_hours": int(round(co2_kg / (LED_BULB_KW * INDIA_GRID_KG_PER_KWH))),
        "commute_year_kg": round(year_kg, 1),
        "commute_year_trees": int(math.ceil(year_kg / TREE_KG_PER_YEAR)) if year_kg > 0 else 0,
    }


METHOD = {"modes": [{k: m[k] for k in ("key", "label", "source")} | {"kg_per_km": round(m["kg_per_km"], 4)}
                    for m in MODES],
          "equivalents": EQUIVALENT_SOURCES, "grid_kg_per_kwh": INDIA_GRID_KG_PER_KWH}
