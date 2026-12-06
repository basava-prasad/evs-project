# EcoRoute AI — Dataset Requirements

This document states **what information the project needs** from each category, and why. It describes *requirements*, not the columns of any particular dataset. Real datasets will name and structure their fields in their own way. Map them to these requirements after inspecting the actual files.

Priority: **P1** = needed for the first working prototype · **P2** = needed for the full multi-objective engine · **P3** = enhancement / evaluation.

---

## 1. Requirements by category

### A. Road network (`data/raw/road_network/`)

| Requirement | Priority | Used for |
|---|---|---|
| Road graph with geometry and connectivity covering Bengaluru | P1 | Building the routable graph (Dijkstra / A*) |
| Segment length | P1 | Distance objective, fuel/emission scaling |
| Road classification | P1 | Speed defaults, emission context, congestion modelling |
| Speed limits (where tagged) | P2 | Free-flow travel time |
| Number of lanes | P2 | Capacity / congestion features |
| Surface type | P3 | Energy consumption adjustment |
| Elevation per node / gradient per segment | P2 | Fuel & EV energy models (gradient effect) |

**Minimum spatial coverage:** the study-area box in `configs/settings.yaml`. **Required:** a defined CRS.

### B. Traffic (`data/raw/traffic/`)

| Requirement | Priority | Used for |
|---|---|---|
| Speed or travel-time observations with timestamps | P1 | Congestion-aware travel-time prediction |
| Location reference (coordinates or road-segment IDs that can be matched to the road graph) | P1 | Linking traffic to graph edges |
| Volume / counts / density / flow | P2 | Congestion features, ML targets |
| Congestion level indicators | P2 | Labels / features |
| Coverage of peak and off-peak hours, weekdays and weekends | P2 | Time-dependent modelling |
| Camera images with annotations | P3 | Optional vehicle-mix estimation |

**Must document:** time zone, aggregation interval, location referencing method.

### C. Vehicle (`data/raw/vehicle/`)

| Requirement | Priority | Used for |
|---|---|---|
| Vehicle category and fuel type | P1 | Selecting fuel/emission models |
| Mass / weight | P2 | Physics-based energy estimation |
| Engine capacity / power | P2 | Fuel consumption features |
| EV battery capacity and energy consumption | P2 | EV energy objective |
| Dimensions (frontal area if available) | P3 | Aerodynamic drag term |

**Must document:** the vehicle classification scheme used by the source.

### D. Fuel consumption (`data/raw/fuel_consumption/`)

| Requirement | Priority | Used for |
|---|---|---|
| Consumption values with clear units, per vehicle type / fuel | P1 | Fuel objective |
| Urban vs highway (driving cycle) values | P1 | Condition-dependent consumption |
| Speed-dependent consumption (curves or data points) | P2 | Speed → consumption model (ML target candidate) |
| Idle consumption | P2 | Congestion penalty |
| Acceleration-dependent consumption | P3 | Stop-and-go modelling |

**Must document:** test cycle / measurement method (lab cycle vs real-world).

### E. Emissions (`data/raw/emissions/`)

| Requirement | Priority | Used for |
|---|---|---|
| CO2 emission factors per vehicle type / fuel (with units) | P1 | Eco-route objective |
| CO, NOx, PM2.5, PM10 emission factors | P2 | Pollutant objectives |
| Speed-dependent emission factors | P2 | Congestion-aware emissions |
| Grid electricity CO2 factor (India) | P2 | EV well-to-wheel emissions |
| Gridded road-transport inventories | P3 | Validation / context |

**Must document:** emission standard (BS-III/IV/VI etc.), base year, measurement basis.

### F. Air quality (`data/raw/air_quality/`)

| Requirement | Priority | Used for |
|---|---|---|
| PM2.5 / PM10 / NO2 concentrations with timestamps | P2 | Pollution-exposure objective |
| Station coordinates (or a station metadata file) | P2 | Spatial interpolation to road segments |
| SO2, CO, O3, AQI | P3 | Extended exposure index |
| Gridded / satellite products | P3 | Spatial coverage between stations |

**Must document:** units, averaging period, time zone.

### G. Weather (`data/raw/weather/`)

| Requirement | Priority | Used for |
|---|---|---|
| Rainfall with timestamps | P2 | Travel-time / congestion features |
| Temperature, humidity, wind | P3 | Pollution dispersion, EV energy (HVAC) |
| Road-condition records | P3 | Travel-time adjustment |

**Must document:** station location or grid resolution, time zone.

### H. Elevation (`data/raw/elevation/`)

| Requirement | Priority | Used for |
|---|---|---|
| DEM covering the full study area | P2 | Node elevation → segment gradient |
| Known vertical units and nodata value | P2 | Correct gradient computation |

Resolution of about 30 m or finer is preferable for road-level gradients.

### I. External (`data/raw/external/`)

Benchmark or research datasets used for comparison and evaluation (P3). They must have a clear licence and citation.

---

## 2. Cross-dataset integration requirements

Data from different sources **cannot be merged directly**. Before integration, each of the following must be harmonised explicitly in code, writing outputs to `data/interim/` or `data/processed/`:

| Dimension | Requirement |
|---|---|
| Geographic coverage | Clip every dataset to the study area. Record the coverage % shown in the validation report. |
| Coordinate reference system | Reproject to one CRS. Use EPSG:4326 for storage and a metric CRS (e.g. UTM 43N, EPSG:32643) for distances and gradients. |
| Spatial resolution | Resample rasters/grids to a common resolution. Map point data to road segments with a documented method. |
| Time intervals | Resample to a common interval (e.g. 15 min / 1 h) with a documented aggregation (mean, sum, max). |
| Time zones | Convert everything to one time zone (IST recommended for routing; keep UTC originals in interim). |
| Measurement units | Convert to SI-consistent project units (see below) using a documented conversion table. |
| Vehicle classifications | Map each source's classes to one project scheme via `data/reference/` mapping tables. |

### Recommended project units (for processed data)

| Quantity | Unit |
|---|---|
| Distance | m (segment length), km (route totals) |
| Speed | km/h |
| Time | s |
| Fuel consumption | L/100 km (rates), L (totals) |
| EV energy | kWh/100 km (rates), kWh (totals) |
| Emissions | g/km (factors), g (totals) |
| Pollutant concentration | µg/m³ |
| Elevation | m |
| Gradient | % (rise / run × 100) |

---

## 3. Acceptance checklist (per dataset)

- [ ] Placed in the correct `data/raw/<category>/` folder, unmodified
- [ ] Licence permits academic use; recorded in the catalog
- [ ] Source, URL and download date recorded in the catalog
- [ ] `python main.py inspect` reads it without errors
- [ ] `python main.py validate` reviewed; findings copied to `data_quality_notes`
- [ ] Units confirmed **from documentation** (not guessed)
- [ ] CRS known (spatial data) / time zone known (temporal data)
- [ ] Coverage of the Bengaluru study area confirmed
