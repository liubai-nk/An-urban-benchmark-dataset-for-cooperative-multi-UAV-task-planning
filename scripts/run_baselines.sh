#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
files=(data/processed/muta/benchmark/B*.json)
[[ -f "${files[0]}" ]] || { echo 'Run scripts/prepare_data.py first.' >&2; exit 1; }
"${PYTHON:-python}" -m uav_city_data benchmark-baselines --instances "${files[@]}" \
  --algorithms nsga2 moead_aco mpmo_acs --seeds {0..19} --modes evaluations \
  --max-evaluations 10000 --configs configs/baselines/benchmark.json \
  --low-building-buffer-m 0 --building-buffer-m 1 --height-margin-m 2 \
  --exclude-boundary-buildings --grid-step 10 --max-turn-deg 45 --min-turn-radius-m 10 \
  --no-plots --output-dir output/baselines
