# Dual-layer airspace assessment

Figure 6 compares flight costs at two altitudes and evaluates the dual-layer planner against Free 3D. The two experiments share the same **280 directed flight legs**. The three task-allocation baselines are evaluated separately.

## Run the experiments

Follow the [installation instructions](../README.md#quick-start) and [extract the seven study areas](../docs/reproduction.md#where-to-put-the-figshare-files) under `data/`. From the repository root, run

```bash
python scripts/prepare_data.py
bash scripts/run_airspace.sh
```

The [driver](../scripts/run_airspace.sh) creates intermediate graphs and per-area records under `output/airspace/`. Each experiment writes a separate `results/` directory. Rerunning the driver replaces these local results. The downloaded files remain unchanged.

To inspect the measurements in the dataset without running new searches, extract `Cross_city_validation.zip` as well and run `python scripts/validate_maps.py`. This command reads the archived data and writes tables to `output/analysis/`.

## Sampling and flight costs

[Sampling](layer_comparison/design.py) selects two endpoints independently along eligible corridor centerlines, with probability proportional to length. Each area contributes ten medium-range and ten long-range pairs. The distance ranges are 45–55% and 85–100% of the study-area diagonal. Both directions are evaluated because wind and terrain can affect the cost of a return flight. The seed for each area is 20261224 plus its zero-based index in the study-area list.

**Figure 6a** measures the area covered by building footprints at each sampled altitude from 0 to 120 m in 5 m steps. It applies no horizontal or vertical clearance margins.

All panels exclude buildings clipped by the study boundary. For routing in **Figures 6b–d**, a building is an obstacle if its vertical extent intersects the flight altitude band of ±2 m, including either limit. Annotated lower-layer corridors have no horizontal buffer. Open space and the vertical paths at both endpoints require 1 m of horizontal clearance.

**Figure 6b** minimizes flight time, flight energy consumption and ground risk separately for each leg at 20 m and 70 m. The [fixed-layer search](layer_comparison/measure.py) retains the incoming edge at each vertex to enforce turn constraints. At 20 m, flights follow annotated corridors. At 70 m, the graph includes an eight-neighbor grid with 10 m spacing. Both layers use a 10 m minimum turning radius. The upper layer also limits heading changes to 45°.

The percentage change for each leg is `100 × (cost at 70 m / cost at 20 m − 1)`. The evaluator checks all 1,680 routes. The upper-layer search is repeated with a zero heuristic to verify its minimum cost.

| File under `layer_comparison/results/` | Contents |
|---|---|
| `occupancy.tsv` | Footprint area and occupancy fraction by altitude and study area |
| `pairs.csv` | Coordinates and corridor positions of the 140 endpoint pairs |
| `queries.csv` | 840 comparisons, one per directed leg and objective |
| `validated_paths.csv` and `routes/` | Independently evaluated costs and route coordinates |
| `summary.csv` | Median changes by area, distance range and objective |

## Planner comparison

**Figures 6c–d** use seven sets of weights for each leg. The objective order is flight time, flight energy consumption and ground risk. [Preparation](planner_comparison/prepare.py) defines the normalization scales and weight vectors. W1–W3 select one objective each. W4–W6 give equal weight to time and energy, time and risk, and energy and risk, respectively. W7 weights all three equally.

The [dual-layer planner](planner_comparison/routing.py) searches each layer with A* and selects the feasible route with the lower weighted cost. Free 3D uses bidirectional Dijkstra search on an 18-neighbor grid of 10 m voxels. The upper-layer and Free 3D routes undergo [quadratic rational B-spline refinement](planner_comparison/refine.py). The [verification step](planner_comparison/verify.py) checks clearance and curvature and evaluates the reconstructed trajectories.

The [timing experiment](planner_comparison/benchmark.py) uses Python and Numba with one thread. Both planners are warmed up before measurement. Each repetition shuffles the queries and alternates which planner runs first. Query time includes search, applicable path refinement, feasibility checks, scoring and layer selection. It excludes graph preparation, warm-up, file output and subsequent verification.

Panel c uses the median of five timings per planner and query. The reported time ratio is the median of the individual Free 3D to dual-layer time ratios. Panel d uses `100 × (dual-layer cost / Free 3D cost − 1)`. The pooled median for each preference uses all valid pairs across the seven areas. The reference experiment yielded 1,958 valid pairs from 1,960 queries. Unsuccessful attempts remain in the records.

| File under `planner_comparison/results/` | Contents |
|---|---|
| `queries.csv` | Status, path costs and median times in milliseconds for each query |
| `timings.csv` | 9,800 paired repetitions with times in nanoseconds |
| `summary.csv` and `by_area_weight.csv` | Pooled and area-specific statistics |
| `paths/`, `verified.csv` and `failures.csv` | Routes, validation results and unsuccessful attempts |
| `protocol.json` and `geometry.json` | Software versions, experimental settings and graph sizes |

To reproduce the plotted comparisons from a new run, select rows with `paired` true in `queries.csv`. Use `dual_ms` and `free3d_ms` for panel c. For panel d, group `change_pct` by study area and preference, then take the median. Wall-clock measurements depend on hardware and system load.
