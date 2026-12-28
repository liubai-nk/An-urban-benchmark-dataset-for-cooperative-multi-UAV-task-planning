# Reproduce the benchmark

[Installation](../README.md#quick-start) · [Manhattan example](#test-one-instance) · [Figure index](#experiments-by-figure) · [New runs](#run-new-experiments)

Run all commands from the repository root with the Python environment activated. Recomputing the metrics uses the archived runs. Launching the full baseline search is optional.

## Where to put the Figshare files

The scripts read from `data/` in the repository root by default. Select the [Figshare release](https://doi.org/10.6084/m9.figshare.35289340) with **2–10 minute tasks**, generation seed **100** and **2,824 reference plans**.

1. Save the dataset's `README.md`, `study_areas.csv` and `source_records.csv` in `data/`. The repository README stays at the project root.
2. Save the seven study-area ZIPs and `Cross_city_validation.zip` in the same directory. If you downloaded a single bundle, unpack its contents first so the individual ZIPs sit directly under `data/`.
3. Extract each archive once. Each already contains its own top-level directory.

```bash
for archive in data/*.zip; do
  python -m zipfile -e "$archive" data/
done
```

After extraction the repository should have this layout. The ZIP files are omitted for clarity.

```text
.
├── README.md
├── pyproject.toml
├── scripts/
├── src/
└── data/
    ├── README.md
    ├── study_areas.csv
    ├── source_records.csv
    ├── New_York_Manhattan/
    │   ├── baseline/
    │   ├── data/
    │   ├── metadata/
    │   └── validation/
    ├── Barcelona_Eixample/
    ├── Paris/
    ├── Tokyo_Shibuya/
    ├── Singapore/
    ├── Shenzhen/
    ├── San_Francisco/
    └── Cross_city_validation/
```

If you keep the dataset elsewhere, pass the directory containing `study_areas.csv` as the first argument to the Python scripts, for example `python scripts/analyze.py /path/to/dataset`. The directory name is arbitrary. Keep the paths inside each archive intact.

### Test one instance

Only `New_York_Manhattan.zip` is needed for this example. The first command regenerates the mission, checks the source run for each reference plan and evaluates the first plan. The second runs a small search.

```bash
python scripts/check_plans.py data/New_York_Manhattan
uav-city baseline --algorithm nsga2 --seed 0 --max-evaluations 100 \
  --instance data/New_York_Manhattan/data/processed/muta/benchmark/B01_Manhattan_m20_n4_l2.json \
  --output output/manhattan.json
```

The common starting point and task coordinates use metres in a local system. Resolve the mission's `environment_ref` relative to the mission file. The evaluator minimizes makespan (s), total energy consumption (J) and modeled ground risk, in that order. Every participating UAV returns to the start. Returns contribute to energy and risk. Makespan ends when the last task finishes.

### Evaluate a submitted plan

Use the original environment and mission for the selected study area. The evaluator accepts the same `task_alliances` and `uav_paths` fields as a stored `solution`. To try it with the first Manhattan plan, run the following from the repository root.

```python
import json
from pathlib import Path
from uav_city_data.baselines import load_instance
from uav_city_data.core.muta_core import (
    build_from_dataset_instance, evaluate_solution, prepare_city_map,
)

area = Path("data/New_York_Manhattan")
mission_path, = (area / "data/processed/muta/benchmark").glob("B01*.json")
mission, city, _ = load_instance(mission_path)
tasks, fleet, start = build_from_dataset_instance(mission)
env = prepare_city_map(city)
with (area / "baseline/reference_plans.jsonl").open() as stream:
    solution = json.loads(next(stream))["solution"]
result = evaluate_solution(solution, tasks, fleet, env, start)
if not result["_feasible"]:
    raise ValueError(result["_spatial_error"] or "Invalid input or schedule")
print(result["F1_makespan"], result["F2_total_energy"], result["F3_total_risk"])
```

Replace `solution` with the submitted plan. Only compare objectives when `_feasible` is true. Both `_spatial_feasible` and `_schedule_feasible` must pass. A check skipped after an earlier failure has value `None`. A spatial rejection gives the reason in `_spatial_error` and identifies the UAV and zero-based leg index when available. For repeated evaluations, reuse the prepared map and the task dictionary returned by the builder. The dictionary retains the corridor attachments of the start and tasks. Prepare a new map after changing the environment.

Every leg, including a return, must lie within the study bounds. The evaluator tests the complete polyline against the building mask for that layer and checks the vertical path at each endpoint. Contact with a modeled obstacle fails the check. Lower-layer paths must follow connected corridor centerlines in order. A crossing permits a transfer only when the graph connects the corridors. Adding or removing collinear sample points preserves the path. The coordinate tolerance is 0.000001 m. Upper-layer paths can use arbitrary waypoints. The grid, heading limit and discrete turn-radius check are specific to the baseline planner.

For v2, the mask excludes water and potentially clipped boundary buildings. An exterior vertex within 0.02 m of a study boundary triggers exclusion for these seven maps. Building height intervals must overlap the closed band within 2 m of cruise altitude to obstruct horizontal flight. The lower layer uses the footprint itself. The upper layer uses its nominal 1 m polygonal buffer, with 16 line segments per quadrant at rounded corners. These discretized corners can differ slightly from an exact 1 m offset. The evaluator checks modeled spatial feasibility here. It does not test separation between UAVs.

To replay the [earlier 2–30 minute release](https://doi.org/10.6084/m9.figshare.35289340.v1), pass `--v1` to `scripts/check_plans.py` or use `prepare_city_map(city, v1=True)`. The earlier routing rules retain boundary buildings and apply a nominal 1 m buffer to both layers. Use the corresponding release's mission and environment together.

## Reproduce the published results

For the complete analysis, extract all seven study-area ZIP files and `Cross_city_validation.zip`. These checks use the stored runs. They do not launch new optimization searches.

```bash
python scripts/check_plans.py --all
python scripts/validate_maps.py
python scripts/analyze.py
```

### Experiments by figure

The scripts export figure data to `output/analysis/` using the measurements in the selected dataset release. The final page layouts were assembled separately.

| Figure or table | Experiment and output |
|---|---|
| Fig. 1 | [analyze.py](../scripts/analyze.py) exports the San Francisco (B07) reference front, plan selection details and the four routes in the [right column](#san-francisco-example-in-fig-1). |
| Fig. 2 | [check_matches.py](../scripts/check_matches.py) repeats footprint matching with the original external sources and exports the eight illustrated pairs to `figure2.csv`. See the optional step below. |
| Fig. 3 | [OSM Corridor Studio](../apps/osm_corridor_studio/README.md) supports manual annotation. [validate_maps.py](../scripts/validate_maps.py) checks the annotated networks for connectivity and clearance, counts boundary exclusions and writes `figure3.csv`. |
| Fig. 4 | Directory diagram of the distributed files. No experiment is involved. |
| Fig. 5 | [validate_maps.py](../scripts/validate_maps.py) verifies projection errors, calculates IoU distributions and height-source shares from the accepted matches, and reconstructs road coverage. Outputs include `figure5a.csv`, `figure5b.csv`, the covered and uncovered road geometries in `figure5c_*.csv` and `figure5d.csv`. |
| Fig. 6 | [validate_maps.py](../scripts/validate_maps.py) checks occupancy and directed leg costs, recomputes weighted costs and verifies five timings per query. It exports `figure6a.csv`, `figure6b.csv`, `figure6c_ms.csv` and `figure6d.csv`. [run_airspace.sh](../scripts/run_airspace.sh) reruns the planners. |
| Fig. 7 | [analyze.py](../scripts/analyze.py) pools final archives, normalizes each objective and rounds to ten decimal places for duplicate and dominance tests. It writes loss rates, δ-errors and Spearman correlations to `figure7.csv`. |
| Fig. 8 | [analyze.py](../scripts/analyze.py) selects the lowest decile for each objective, including return flights. It writes the layer shares, selected plans and segment counts to `figure8.csv`, `figure8_plans.csv` and `figure8_segments.csv`. Each leg counts once per distinct undirected segment in its layer. Endpoints are rounded to six decimal places in metres. |
| Fig. 9 | [analyze.py](../scripts/analyze.py) selects the Manhattan plan nearest the normalized componentwise minima. It exports the schedule, task assignments and routes to `figure9.csv`, `figure9_tasks.csv` and `figure9_routes.json`. |
| Table 5 | [analyze.py](../scripts/analyze.py) recomputes hypervolume (HV) and inverted generalized distance (IGD) for all 420 runs. It reports means and sample standard deviations of both metrics and recorded search time in `table5.csv`. |

The scripts check Fig. 7 and Table 5 against the distributed CSV files. The seven unrounded reference fronts contain 2,824 records. Figures 1, 8 and 9 draw on those records and Table 5 uses the unrounded reference vectors. For Fig. 7, the code scales the pooled final objective vectors to each instance's observed range. Rounding the normalized values to ten decimal places merges three pairs in B01 and makes three more vectors dominated, one each in B01, B02 and B03. This leaves 2,818 distinct non-dominated vectors for the trade-off analysis. The rounding applies only to comparisons. No reference plan is removed from the data release.

In Fig. 6, `3D-10m` is the data identifier for Free 3D. The 1 m horizontal clearance applies to open space and endpoint columns. Annotated lower-layer corridors use 0 m. Both routing methods omit clipped boundary buildings.

### San Francisco example in Fig. 1

The right column uses the B07 results from [Figshare v2](https://doi.org/10.6084/m9.figshare.35289340.v2). The lower panel shows all 352 non-dominated objective vectors on the empirical B07 reference front. Each objective is scaled to [0, 1] using its minimum and maximum on that unrounded front. Height and colour both indicate total ground risk.

The upper panel shows four routes from the plan closest to the origin in this scaled space. The script minimizes Euclidean distance and breaks ties by the lowest reference index. It selects zero-based `reference_index` 78 (MOEA/D-ACO, seed 7, `point_index` 21) and evaluates the complete 20-UAV plan before extracting the routes. Green, purple, teal and red identify UAVs 3, 4, 7 and 15, respectively. Their 52 legs include four returns. The aircraft symbols illustrate different stages of the plan.

Running `python scripts/analyze.py` writes three files to `output/analysis/`.

| File | Contents |
|---|---|
| `figure1_front.csv` | Raw and scaled objectives, source run identifiers, distance to the ideal point and an `illustrated` flag for the selected plan. |
| `figure1_selection.json` | Selection rule, objective ranges, selected vector, source identifiers and route counts. |
| `figure1_routes.json` | Common start point, the four archived `uav_paths` and the corresponding `vertices_xyz_m` in leg order. Each vertex gives local x, local y and elevation in metres. The sampled paths include takeoff, terrain-following flight and landing. |

To trace a point to the released data, use its `reference_index` in `San_Francisco/baseline/reference_plans.jsonl`. Match `algorithm`, `seed` and `point_index` to the same area's `run_fronts.csv`.

### Optional source check for Fig. 2

The Figshare reports suffice to analyze the accepted matches in Fig. 5. To repeat the original matching and recover the rejected outlines in Fig. 2, obtain the corresponding editions from the providers listed in `source_records.csv`. Pass one or more sources in the same invocation. Replace the example paths below with the local file or directory names. The script restores the pre-supplementation heights in memory and verifies the accepted IDs, heights and overlap scores against the distributed reports.

```bash
python scripts/check_matches.py \
  --paris /path/to/BD_TOPO.gpkg \
  --japan /path/to/udx/bldg \
  --shenzhen /path/to/CMAB_shapefiles \
  --san-francisco /path/to/buildings.csv
```

## Run new experiments

Run `prepare_data.py` before launching a new search or routing experiment. It copies OSM extracts to `data/raw/` and maps and missions to `data/processed/`. The script leaves the downloaded study-area folders unchanged and refuses to overwrite conflicting inputs. You can skip this step when analyzing the archived runs. Run the tests after staging the data so the San Francisco tests can use B07.

```bash
python scripts/prepare_data.py
python -m unittest discover -s tests
```

### Baselines

The batch command reads [benchmark.json](../configs/baselines/benchmark.json). For a single MOEA/D-ACO run use `uav-city baseline --algorithm moead_aco` with `--config configs/baselines/moead_aco.json`, an instance, an evaluation budget and an output path. In both files, `epsilon: null` selects 1/(2m) for a mission with m tasks.

```bash
bash scripts/run_baselines.sh
```

The script runs NSGA-II, MOEA/D-ACO and MPMO-ACS on every staged instance, with seeds 0–19 and 10,000 candidate evaluations per run. One returned assessment counts as one evaluation, including an infeasible assessment. The search timer excludes shared graph construction and final route materialization. The complete experiment is computationally expensive and writes large route archives under `output/baselines/`. Use the [Manhattan example](#test-one-instance) to test one solver first. Move any previous output before rerunning the same experiment.

The lower layer follows annotated corridors at 20 m with a horizontal buffer of 0 m. The upper layer uses a 10 m grid at 70 m with a 1 m buffer. Both layers exclude clipped boundary buildings and use a closed ±2 m vertical band. The 1 m placement buffer in the mission generator applies to start and task locations. The published parameter files set the generation seed to 100. For a new mission, specify `--seed 100` to use that same seed. Solver seeds are independent.

To evaluate another algorithm, use the [solution evaluator](../src/uav_city_data/core/muta_core.py), [solver interface](../src/uav_city_data/baselines/types.py) and [metrics](../src/uav_city_data/baselines/metrics.py). For direct comparisons, use the reference and normalization arrays distributed in each area's `baseline/reference_front.json`. The [analysis script](../scripts/analyze.py) shows the calculation.

### Airspace experiments

Use the Python environment from the [quick start](../README.md#quick-start). The `validation` extra includes Numba, SciPy and the other dependencies for the airspace experiments. After staging all seven study areas, run

```bash
bash scripts/run_airspace.sh
```

The driver samples 140 endpoint pairs, evaluates each direction at both flight layers and compares the two planners on those same legs. It writes the occupancy profile and fixed-layer costs to `airspace/layer_comparison/results/` and the planner comparisons to `airspace/planner_comparison/results/`.

See the [experiment protocol](../airspace/README.md) for the sampling ranges, weight vectors, timing procedure and output columns. To analyze the original measurements from a specific dataset release, use `python scripts/validate_maps.py`. This reads the extracted archives independently of any local runs.
