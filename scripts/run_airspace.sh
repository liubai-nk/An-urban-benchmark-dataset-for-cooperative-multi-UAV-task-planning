#!/usr/bin/env bash
# Run the experiments in Fig. 6 after staging the seven study areas.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
py="${PYTHON:-python}"
layers=airspace.layer_comparison
planners=airspace.planner_comparison
cache=output/airspace
"$py" -m "$layers.design"
"$py" -m "$layers.network" --cache "$cache/layer_graphs"
"$py" -m "$layers.measure" --cache "$cache/layer_graphs"
"$py" -m "$planners.prepare" --cache "$cache/graphs"
"$py" -m "$planners.benchmark" --cache "$cache/graphs" --out "$cache/runs" --reps 5
"$py" -m "$planners.verify" --cache "$cache/graphs" --out "$cache/runs"
"$py" -m "$planners.summarize" --runs "$cache/runs" --cache "$cache/graphs"
