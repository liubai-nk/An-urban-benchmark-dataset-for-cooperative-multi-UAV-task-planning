# An urban benchmark dataset for cooperative multi-UAV task planning

[Dataset](https://doi.org/10.6084/m9.figshare.35289340) · [Reproduction guide](docs/reproduction.md) · [Experiments by figure](docs/reproduction.md#experiments-by-figure) · [OSM Corridor Studio](apps/osm_corridor_studio/README.md)

Assign tasks to teams of unmanned aerial vehicles, schedule tasks with dependencies and choose a flight layer for each leg. The benchmark measures how plans trade off **makespan**, **total energy consumption** and **total ground risk** across seven urban study areas.

The lower layer follows annotated corridors at 20 m above ground. The upper layer allows grid-based routing at 70 m. The three baseline solvers share the same flight model and evaluation rules.

> **Dataset compatibility**
>
> The reproduction scripts use the 2–10 minute missions generated with seed 100 and 2,824 reference plans. Figshare v1 contains the earlier 2–30 minute missions. Check the dataset README before downloading. The example below runs without Figshare.

## Quick start

Use Python 3.12 and Bash. Run the commands from the repository root after cloning.

```bash
git clone https://github.com/liubai-nk/An-urban-benchmark-dataset-for-cooperative-multi-UAV-task-planning.git GitHub
cd GitHub
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e '.[baselines,plots,validation,geo]'
python examples/solve_mission.py
```

The [example](examples/solve_mission.py) runs NSGA-II on a synthetic mission. Two UAVs can complete their first tasks concurrently. Both must then arrive at the third task before it can start. The example prints the non-dominated plans after 100 evaluations. With the pinned dependencies the first two rows are

```text
100 evaluations, 7 non-dominated plans
Makespan (s)   Energy (J)   Ground risk
       463.3     216650.0        184.57
       463.3     253900.0        152.00
```

Both plans finish the last task at the same time. The second reduces modeled ground risk at the cost of higher energy consumption. Every active UAV returns to the common start. Return flights contribute to energy and risk, while makespan ends when the last task finishes.

## Run the benchmark

Place the extracted study-area folders and the two collection CSV files in `Figshare2/` alongside the cloned repository. See the [directory layout and extraction commands](docs/reproduction.md#where-to-put-the-figshare-files). For a first check, only the matching Manhattan archive is required.

```bash
DATASET=../Figshare2
python scripts/check_plans.py "$DATASET/New_York_Manhattan"
```

This command regenerates the mission, links all 454 reference plans to their source runs and evaluates one plan. Use `--all` to evaluate every plan.

| Goal | Entry point |
|---|---|
| Run NSGA-II, MOEA/D-ACO or MPMO-ACS on one mission | [Manhattan example](docs/reproduction.md#test-one-instance) |
| Recompute the figure data and Table 5 from 420 archived runs | [Reproduction commands](docs/reproduction.md#reproduce-the-published-results) |
| Compare another solver with the reference fronts | [Solver interface](src/uav_city_data/baselines/types.py) and [metrics](src/uav_city_data/baselines/metrics.py) |
| Rerun the routing and baseline experiments | [Experiment settings](docs/reproduction.md#run-new-experiments) |
| Draw corridors or create a new mission | [Study-area workflow](docs/study-areas.md) and [editor](apps/osm_corridor_studio/README.md) |

## Study areas

| Instance | Study area | Tasks | UAVs | Capability types | Reference plans |
|---|---|---:|---:|---:|---:|
| B01 | Manhattan | 20 | 4 | 2 | 454 |
| B02 | Eixample | 20 | 4 | 2 | 674 |
| B03 | Paris | 40 | 8 | 3 | 477 |
| B04 | Shibuya | 40 | 8 | 3 | 397 |
| B05 | Singapore | 80 | 16 | 4 | 235 |
| B06 | Shenzhen | 80 | 16 | 4 | 235 |
| B07 | San Francisco | 100 | 20 | 4 | 352 |

## Development

Run `uav-city --help` to list the commands and `uav-city baseline --help` to inspect the solver options. The [Python package](src/uav_city_data/) contains the evaluator, solvers and data processing code. The [airspace experiments](airspace/) require a C++17 compiler. The [editor](apps/osm_corridor_studio/README.md#run-locally) runs independently with Node.js and npm.

```bash
python -m unittest discover -s tests
```

Two integration tests require the San Francisco instance. They run after [staging the data](docs/reproduction.md#run-new-experiments) and are skipped in a code-only checkout.

## Citation and data credits

Li, H. (2026). *An urban benchmark dataset for cooperative multi-UAV task planning*. Figshare. [doi:10.6084/m9.figshare.35289340](https://doi.org/10.6084/m9.figshare.35289340). Cite the dataset version used in your experiments.

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). The collection's `source_records.csv` lists the upstream datasets and their terms. The synthetic missions and annotated corridors are research examples and do not establish flight permissions.
