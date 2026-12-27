#!/usr/bin/env bash
# Run from a fresh checkout after staging the seven environments.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD/airspace/layer_comparison:$PWD/airspace/planner_comparison"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
py="${PYTHON:-python}"
l=airspace/layer_comparison
w=airspace/planner_comparison
cache=output/airspace
"$py" "$l/design.py"
"$py" "$l/network.py" --cache "$cache/layer_graphs"
"$py" "$l/measure.py" --cache "$cache/layer_graphs" --repeats 5
"$py" "$l/verify.py"
"$py" "$w/prepare.py" --cache "$cache/graphs"
"$py" "$w/benchmark.py" --cache "$cache/graphs" --out "$cache/runs" --reps 5
"$py" "$w/verify.py" --cache "$cache/graphs" --out "$cache/runs"
"$py" "$w/summarize.py" --runs "$cache/runs" --cache "$cache/graphs" --out "$w/results"
