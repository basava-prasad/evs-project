# EcoRoute AI: AI-Based Sustainable Route Recommendation for Bengaluru

> Project summary for presentation and assignment submission.
> Each numbered section below is written to become **one slide**. The technical manual is in [README.md](README.md).

---

## 1. Title

**EcoRoute AI**: an AI-based sustainable route recommendation system for Bengaluru, Karnataka.

- Subject: Environmental Studies (EVS)
- Theme: reducing fuel use and CO₂ emissions from everyday road travel with machine learning and route optimisation
- Tools: Python, scikit-learn, XGBoost, OpenStreetMap, Flask, MapLibre

---

## 2. The problem

- Road transport is one of the largest sources of CO₂ and urban air pollution in Indian cities.
- Bengaluru is among the most congested cities in the world. Stop-and-go traffic and long idling at signals burn extra fuel.
- Common navigation apps optimise **only for time**. They don't show how much fuel a route burns, how much CO₂ it emits, or whether it passes through polluted areas.
- Drivers have no easy way to make a greener choice, because they can't see the environmental cost of each option.

---

## 3. Objectives

1. Predict **congestion-dependent travel time** on Bengaluru roads with machine learning.
2. Estimate **fuel consumption and CO₂ emissions** for each road segment and vehicle type.
3. Recommend three different routes for every trip: **Fastest**, **Eco-friendly** and **Balanced**, labelled honestly from each trip's real numbers.
4. Give every route a **sustainability score (0–100, grade A–E)** so the environmental cost is easy to understand.
5. Present it all in an easy-to-use **web map app** with turn-by-turn navigation.
6. Be **honest**: the app never claims a saving that the numbers don't show.

---

## 4. Datasets used (all real, none synthetic)

| Dataset | What it gives | Used for |
|---|---|---|
| **OpenStreetMap** (India extract) | Roads, one-ways, speed limits, traffic signals, turn restrictions, place names | Road network and search |
| **TomTom live traffic** (collected for this project) | 2,995 speed readings at 15 Bengaluru locations over 19 days | Training the congestion model |
| **VED: Vehicle Energy Dataset** (Ann Arbor, USA) | Second-by-second fuel use of real vehicles | Fuel-rate model (litres per hour at a given speed) |
| **CHETNA-Road** gridded CO₂ emissions (Bengaluru, 2021) | Daily road-transport CO₂ per grid cell | Pollution-exposure layer for the Eco route |
| **Kaggle Bangalore traffic** | Daily average speeds | Trained and evaluated; **not used** for routing (too little predictable signal) |

Project rule: raw data is never modified. Every cleaned dataset is regenerated from code.

---

## 5. System architecture

```
 OpenStreetMap ─► Road graph (segments, signals, turns)
                                   │
 TomTom readings ─► ML traffic model ─► speed on every road at the departure time
                                   │
 VED fuel data ──► ML fuel model ────► litres & CO₂ per road segment
                                   │
 CHETNA CO₂ grid ─► ML gap-filling ──► pollution exposure per segment
                                   │
                                   ▼
               Multi-objective route search (Dijkstra / A*)
                                   │
          ┌────────────────────────┼────────────────────────┐
       Fastest                    Eco                    Balanced
                                   │
                 Sustainability score + insights
                                   │
                Flask API ─► MapLibre web app (map, cards, navigation)
```

---

## 6. Machine-learning models

Several algorithms were trained per task and compared against simple baselines. Data was split **by time**, so models are always tested on later days than they were trained on.

| Task | Best model | Result (test data) |
|---|---|---|
| Traffic speed on monitored roads | Histogram Gradient Boosting | R² **0.80**, error ≈ **0.95 km/h**; **40 % lower error** than the best baseline |
| Traffic speed on roads never seen in training (used by the router) | Histogram Gradient Boosting | R² **0.60**, error ≈ **2 km/h** |
| Fuel rate (VED) | Histogram Gradient Boosting | R² **0.74** on vehicles never seen in training; trip-level R² **0.81** |
| CO₂ grid, unseen areas | XGBoost | R² **0.66** |
| Kaggle daily speed | Random Forest | R² **0.17**: the dataset has very little signal, so it was rejected |

Algorithms compared: Random Forest, Extra Trees, Gradient Boosting, XGBoost, Ridge regression and simple baselines.

---

## 7. How a route is computed

For each road segment, at the chosen departure time and for the chosen vehicle:

- **Speed** = free-flow speed × congestion ratio predicted by the ML model (a live reading replaces it when one is under 45 min old)
- **Time** = length ÷ speed + signal waiting + turn delay (right turns wait longer, because traffic drives on the left)
- **Fuel** = fuel rate at that speed × driving time + idle fuel at signals
- **CO₂** = fuel × 2.348 kg per litre of petrol
- **Exposure** = how polluted the area the road passes through is

The search runs over road segments, so every turn has its own cost. It then finds three **genuinely different** paths (they share at most 80 % of their length):

| Route | Minimises |
|---|---|
| **Fastest** | Travel time |
| **Eco** | Fuel + CO₂ + time spent in high-emission areas |
| **Balanced** | A weighted mix of time and environmental cost (50 % / 50 %) |

When the fastest route also burns the least fuel, the labels become **Fastest · Eco**, **Second Best** and **Cleaner Air** (see section 10).

Vehicles supported: small petrol car, hybrid car, large SUV.

---

## 8. Sustainability score (0–100, grade A–E)

| Part | Points | Best → worst benchmark |
|---|---|---|
| Carbon intensity | 40 | 120 → 500 g CO₂ per km |
| Fuel compared with the thriftiest route | 20 | 0 % → 20 % extra |
| Clean-air exposure | 15 | low → high emission areas |
| Traffic flow | 15 | 100 % → 30 % of free-flow speed |
| Signals per km | 10 | 0 → 3 |

Click the score on any route card to see the breakdown.

---

## 9. Web application features

- **Search or click** two places on the map, choose vehicle and departure time.
- **Three route cards** (Fastest / Eco / Balanced, or Fastest · Eco / Second Best / Cleaner Air) with time, arrival, fuel, CO₂, signals, traffic delay and emission exposure.
- **Congestion strip** on each card showing slow sections along the route.
- **Turn-by-turn navigation** with voice, as a simulated drive or following real GPS.
- **Traffic view**: roads coloured by congestion, or a heatmap.
- **Trip insights**:
  - *Best time to leave*: CO₂ and travel time for every hour of the day
  - *Other ways to travel*: Metro, BMTC bus, two-wheeler, CNG auto, bicycle, walking (CO₂ per person)
  - *What the CO₂ means*: tree-days needed to absorb it, and the yearly total for a daily commute
- **Printable trip report** (save as PDF).
- **Dark / light theme**.

---

## 10. Honest eco labelling

On many short city trips **the fastest route is also the most fuel-efficient**. Smooth traffic and fewer stops mean less idling.

The app always shows three different routes, so in that case the runner-up would otherwise be labelled "Eco" even though it burns *more* fuel. To avoid misleading users:

| Situation | Route labels and colours |
|---|---|
| An alternative really saves fuel | 🔵 **Fastest** · 🟢 **Eco** · 🟣 **Balanced** |
| The fastest route is also the thriftiest | 🟢 **Fastest · Eco** · 🔵 **Second Best** · 🟣 **Cleaner Air** (or **Balanced**) |

**Green always marks the route that truly burns the least fuel.**

**Why the third route changes name:** Balanced normally scores routes on 50 % time and 50 % eco cost and lands between Fastest and Eco. When the fastest route already wins on both time and fuel, it *is* the best balance, and it is already shown. The third route must be a different path, so it is slower and uses more fuel. Its real benefit is usually **cleaner air** (lowest emission exposure, often fewer signals), so it is labelled **Cleaner Air** when that is true. The card's note also explains it, for example: "None of the other routes found saves fuel here: the fastest is also the most efficient."

---

## 11. Results

Automatic test of **150 trips** across Bengaluru (10 named trips and 140 random ones, evening peak, 6 pm):

- **150 / 150** trips planned successfully
- Planning time: median **1.4 s**, slowest 7.2 s
- The Eco route used **less fuel than the Fastest on 73 of 150 trips (49 %)**, saving up to **23 %**
- On the other trips the fastest route was already the most efficient, and the app says so

Example trips (from the route test):

| Trip | Fastest | Eco | Saving |
|---|---|---|---|
| Yeshwanthpur → Marathahalli (SUV) | 75 min, 4.74 L, 11.13 kg CO₂ | 83 min, 4.46 L, 10.47 kg CO₂ | **0.66 kg CO₂ (6 %)** for 7.5 extra min |
| Koramangala → Hebbal (SUV) | 67 min, 3.46 L, 8.12 kg CO₂ | 69 min, 3.37 L, 7.92 kg CO₂ | 0.20 kg CO₂ for 2.4 extra min |
| Majestic → Electronic City (small car) | 61 min, 1.84 L, 4.32 kg CO₂ | 64 min, 1.82 L, 4.28 kg CO₂ | 0.04 kg CO₂ |

---

## 12. Environmental impact

- A small daily saving adds up. **0.66 kg CO₂ per trip** on a daily commute is about **240 kg CO₂ per year**, roughly what **11 trees** absorb in a year.
- The *Best time to leave* view shows that shifting the departure time can cut CO₂ more than changing the route.
- The *Other ways to travel* view shows that taking the Metro, a bus or a bicycle cuts emissions far more than any car route. The app encourages a mode shift, not just a route change.
- Avoiding high-emission areas also reduces the driver's **own exposure** to polluted air.

---

## 13. Limitations

- Travel time, fuel and CO₂ are **estimates**. They have not been checked against real drives in Bengaluru.
- The fuel model was trained on US vehicles (VED), so Indian vehicles may differ.
- Live traffic is measured at **15 locations** on major roads; congestion everywhere else is predicted.
- Signal waits (up to 15 s) and turn delays are assumed constants.
- Road closures and diversions that are missing from OpenStreetMap are unknown to the app.

---

## 14. Future scope

- Collect traffic at more locations and over more months to improve the model.
- Add **electric vehicles** (energy in kWh, grid-electricity CO₂).
- Use Indian vehicle fuel data and real air-quality (AQI) sensors.
- Include road gradient (elevation), weather and public-transport routing.
- Build a mobile app with live rerouting.

---

## 15. Conclusion

- EcoRoute AI shows that **machine learning plus route optimisation** can make the environmental cost of a trip visible and help drivers choose greener routes.
- It can cut fuel and CO₂ by up to **23 %** on some trips. Just as importantly, it tells the user honestly when the fastest route is already the greenest.
- Small choices made every day, such as route, departure time and travel mode, add up to a real reduction in urban emissions.

---

## Appendix: How to run the demo

```powershell
cd "C:\Users\basu1\OneDrive\Desktop\final evs\EcoRoute-AI"
.\.venv\Scripts\python.exe app.py --open          # opens http://127.0.0.1:5000
```

Search two places → compare the three route cards → click the score for its breakdown → **Trip insights** → **Start** for navigation.

Detailed model results: `docs/ml/MODEL_RESULTS.md` · Route test: `docs/ml/ROUTE_TEST_RESULTS.md`
