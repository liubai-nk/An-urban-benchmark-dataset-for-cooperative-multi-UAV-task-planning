# Reproduce the benchmark

[Installation](../README.md#quick-start) · [Manhattan example](#test-one-instance) · [Figure index](#experiments-by-figure) · [New runs](#run-new-experiments)

Run all commands from the repository root with the Python environment activated. Recomputing the metrics uses the archived runs. Launching the full baseline search is optional.

## Where to put the Figshare files

Use the **2–10 minute, seed 100** release with 2,824 reference plans. Create a folder named `Figshare2` beside the cloned repository. Download the [Figshare collection](https://doi.org/10.6084/m9.figshare.35289340) files `study_areas.csv`, `source_records.csv`, `README.md` and eight ZIP files there. Check that the README describes **2–10 minutes**. The v1 archives use 2–30 minutes. Each ZIP already contains its top-level folder. Extract each once, without adding another folder with the same name. The following commands assume a fresh download and a Bash shell in the repository root.

```bash
DATASET=../Figshare2
for archive in "$DATASET"/*.zip; do
  python -m zipfile -e "$archive" "$DATASET"
done
```

After extraction the working directory and its sibling should look like this. The ZIP files are omitted from the tree.

```text
workspace/
├── GitHub/                     # cloned repository, run commands here
│   ├── pyproject.toml
│   ├── scripts/
│   └── src/
└── Figshare2/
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

You can set `DATASET` to any absolute path containing the same folders. Set it again when opening a new shell. Reading the archived results requires no copy into the repository.

### Test one instance

Only `New_York_Manhattan.zip` is needed for this example. The first command regenerates the mission, checks the source run for each reference plan and evaluates the first plan. The second runs a small search.

```bash
python scripts/check_plans.py "$DATASET/New_York_Manhattan"
uav-city baseline --algorithm nsga2 --seed 0 --max-evaluations 100 \
  --instance "$DATASET/New_York_Manhattan/data/processed/muta/benchmark/B01_Manhattan_m20_n4_l2.json" \
  --output output/manhattan.json
```

The common starting point and task coordinates use metres in a local system. Resolve the mission's `environment_ref` relative to the mission file. The evaluator minimizes makespan (s), total energy consumption (J) and modeled ground risk, in that order. Every participating UAV returns to the start. Returns contribute to energy and risk. Makespan ends when the last task finishes.

## Reproduce the published results

For the complete analysis, extract all seven study-area ZIP files and `Cross_city_validation.zip`. These checks use the stored runs. They do not launch new optimization searches.

```bash
python scripts/check_plans.py "$DATASET" --all
python scripts/validate_maps.py "$DATASET"
python scripts/analyze.py "$DATASET"
```

### Experiments by figure

The scripts reproduce the calculations and export figure data to `output/analysis/`. The final page layouts were assembled separately.

| Figure or table | Experiment and output |
|---|---|
| Fig. 1 | Workflow overview. The map, instance and planning stages are described below. The illustrative plan is separate from the seven benchmark results. |
| Fig. 2 | [check_matches.py](../scripts/check_matches.py) repeats footprint matching with the original external sources and exports the eight illustrated pairs to `figure2.csv`. See the optional step below. |
| Fig. 3 | [OSM Corridor Studio](../apps/osm_corridor_studio/README.md) supports manual annotation. [validate_maps.py](../scripts/validate_maps.py) checks the annotated networks for connectivity and clearance, counts boundary exclusions and writes `figure3.csv`. |
| Fig. 4 | Directory diagram of the distributed files. No experiment is involved. |
| Fig. 5 | [validate_maps.py](../scripts/validate_maps.py) verifies projection errors, calculates IoU distributions and height-source shares from the accepted matches, and reconstructs road coverage. Outputs include `figure5a.csv`, `figure5b.csv`, the covered and uncovered road geometries in `figure5c_*.csv` and `figure5d.csv`. |
| Fig. 6 | [validate_maps.py](../scripts/validate_maps.py) checks occupancy and directed leg costs, recomputes weighted costs and verifies five timings per query. It exports `figure6a.csv`, `figure6b.csv`, `figure6c_ms.csv` and `figure6d.csv`. [run_airspace.sh](../scripts/run_airspace.sh) reruns the planners. |
| Fig. 7 | [analyze.py](../scripts/analyze.py) pools final archives, normalizes each objective and rounds to ten decimal places for duplicate and dominance tests. It writes loss rates, δ-errors and Spearman correlations to `figure7.csv`. |
| Fig. 8 | [analyze.py](../scripts/analyze.py) selects the lowest decile for each objective, including return flights. It writes the layer shares, selected plans and segment counts to `figure8.csv`, `figure8_plans.csv` and `figure8_segments.csv`. Each leg counts once per distinct undirected segment in its layer. Endpoints are rounded to six decimal places in metres. |
| Fig. 9 | [analyze.py](../scripts/analyze.py) selects the Manhattan plan nearest the normalized componentwise minima. It exports the schedule, task assignments and routes to `figure9.csv`, `figure9_tasks.csv` and `figure9_routes.json`. |
| Table 5 | [analyze.py](../scripts/analyze.py) recomputes hypervolume (HV) and inverted generalized distance (IGD) for all 420 runs. It reports means and sample standard deviations of both metrics and recorded search time in `table5.csv`. |

The scripts check Fig. 7 and Table 5 against the distributed CSV files. The rounded comparison in Fig. 7 yields 2,818 points. Figures 8 and 9 use the 2,824 plans on the unrounded reference fronts. In Fig. 6, `3D-10m` is the data identifier for Free 3D. The 1 m horizontal clearance applies to open space and endpoint columns. Annotated lower-layer corridors use 0 m. Both routing methods omit clipped boundary buildings.

### Optional source check for Fig. 2

The Figshare reports suffice to analyze the accepted matches in Fig. 5. To repeat the original matching and recover the rejected outlines in Fig. 2, obtain the corresponding editions from the providers listed in `source_records.csv`. Pass one or more sources in the same invocation. Replace the example paths below with the local file or directory names. The script restores the pre-supplementation heights in memory and verifies the accepted IDs, heights and overlap scores against the distributed reports.

```bash
python scripts/check_matches.py "$DATASET" \
  --paris /path/to/BD_TOPO.gpkg \
  --japan /path/to/udx/bldg \
  --shenzhen /path/to/CMAB_shapefiles \
  --san-francisco /path/to/buildings.csv
```

## Run new experiments

Stage the required map and mission files from the extracted archives. This step copies inputs into `data/` and leaves the downloaded records unchanged. It refuses to replace different inputs. Run the tests after staging the data so the San Francisco tests can use B07.

```bash
python scripts/prepare_data.py "$DATASET"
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

With all seven environments staged, install a C++17 compiler accessible as `c++` or set `CXX` to the compiler executable. Run on a Unix-like system with Bash.

```bash
bash scripts/run_airspace.sh
```

The [sampling and layer experiment](../airspace/layer_comparison/) computes the unbuffered height profile for Fig. 6a and minimizes time, energy and risk separately for Fig. 6b. The [weighted planner comparison](../airspace/planner_comparison/) evaluates seven preferences for each of 280 directed legs. Both methods run five times. The scripts verify the paths and summarize the paired results. Outputs are in each experiment's `results/` folder. Working graphs and intermediate files are under `output/airspace/`. Timing depends on hardware and system load. The original timings are stored in the matching dataset archives.
